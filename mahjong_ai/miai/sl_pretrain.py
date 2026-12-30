"""Warm-start SL du FTT MIAI sur les logs mjai (la « base solide »).

MIAI est entraîné from scratch en self-play ; avec un petit échantillon de
parties humaines, le warm-start supervisé donne au RL une policy proche du
naturel dès l'itération 0 (mêmes arguments qu'en RL2/RL3 : KL anchor,
replay, petit budget). Ce module entraîne l'agent FTT (pas le critiqueur,
appris par VRPO) par cross-entropie sur les grilles de tokens :

  * parcours par POV des logs mjai (sl.mjai_parser.GameState = exact :
    mains, rivières, melds, dora, riichi_turn, scores, honba, kyoutaku) ;
  * MÊMES points de décision que events_to_samples : défausse (34),
    riichi (+ négatif tenpai fermé), chow/pon/kan (+ skips), ron ignoré
    (toujours oui dans le pipeline) ;
  * grilles via SeatRecorder (fields.py) — mêmes conventions que le
    rollout, donc zéro mismatch SL->RL.

Usage (PowerShell, depuis D:\\MahjongF) :

    python -m mahjong_ai.miai.sl_pretrain --data-dir data\\tenhou_tonpusen ^
        --output checkpoints\\miai_sl\\agent.pt --epochs 3 --batch-games 16

Reprise sans refaire les epochs précédents ([fix initfrom v1]) :

    python -m mahjong_ai.miai.sl_pretrain --init-from checkpoints\\miai_sl\\agent_e3.pt ^
        --output checkpoints\\miai_sl\\agent.pt --epochs 3 --batch-games 16

Les fragments parsés sont mis en cache shardé (cache\\miai_sl_fragments par
défaut, ~13 Go) : un second lancement (epochs supplémentaires, autre lr...)
saute le parse de ~70 min. --no-cache pour désactiver.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import random
import time
from collections import defaultdict

import numpy as np
import torch

from mahjong_ai.envs.multi_agent import (CHOW_PASS, CHOW_LOWER, CHOW_MID,
                                         CHOW_UPPER)
from mahjong_ai.miai.fields import SeatRecorder
from mahjong_ai.miai.model import (A_MAX, HEAD_DISCARD, HEAD_RIICHI,
                                   HEAD_CHOW, HEAD_PONG, HEAD_KONG,
                                   MIAIAgent, MIAIConfig, configure_optimizer,
                                   load_agent_checkpoint, save_checkpoint)

_BAKAZE = {'E': 0, 'S': 1, 'W': 2, 'N': 3}
_HORIZON = 48


# ------------------------------------------------------------------ walker -- #
def _round_idx(state) -> int:
    return _BAKAZE.get(str(state.bakaze)[:1], 0) * 4 + int(state.kyoku) - 1


def _call_row(state, rec: SeatRecorder, head_id: int, action: int,
              mask4: np.ndarray) -> dict:
    """Émet un pas de grille + une ligne de décision d'appel."""
    st = read_state(state, rec.seat)
    rec.observe_and_record(**st)
    tokens, mask = rec.last_step()
    return _row(tokens, mask, head_id, action, mask4)


def _discard_row(state, rec: SeatRecorder, tile: int) -> dict:
    st = read_state(state, rec.seat)
    rec.observe_and_record(**st)
    tokens, mask = rec.last_step()
    mask34 = np.zeros(A_MAX, np.float32)
    mask34[:34] = (state.hands[rec.seat] > 0).astype(np.float32)
    if mask34[tile] == 0:
        mask34[tile] = 1.0
    return _row(tokens, mask, HEAD_DISCARD, tile, mask34)


def _row(tokens, mask, head_id: int, action: int, mask_a: np.ndarray) -> dict:
    probs = np.zeros(A_MAX, np.float32)     # SL : pas de probs de collecte
    n = mask_a.shape[0]
    probs[:n] = mask_a[:n] / max(float(mask_a[:n].sum()), 1.0)
    return {'tokens': tokens, 'slot_mask': mask, 'head_id': head_id,
            'avail_weights': mask_a.astype(np.float32),
            'avail_probs': probs, 'action': int(action)}


def read_state(state, pov: int) -> dict:
    """GameState (mjai) -> dict observe_and_record (espace absolu=mjai)."""
    rivers = [list(state.discard_history[s]) for s in range(4)]
    melds = [list(state.melds[s]) for s in range(4)]
    return {'hand': state.hands[pov], 'rivers': rivers, 'melds': melds,
            'dora_indicators': list(state.dora_indicators),
            'riichi_turns': list(state.riichi_turn),
            'scores': [float(x) for x in state.scores],
            'round_idx': _round_idx(state), 'honba': int(state.honba),
            'kyoutaku': int(state.kyoutaku)}


def _bin_mask4(indices: list[int]) -> np.ndarray:
    m = np.zeros(A_MAX, np.float32)
    m[:4] = 0.0
    m[:1] = 1.0                          # pass toujours légal
    for i in indices:
        m[i] = 1.0
    m[4:] = 0.0
    return m


def game_to_fragments(events: list[dict]) -> list[dict]:
    """Log mjai -> fragments SL (un par kyoku x POV), mêmes conventions
    de tokens que le rollout. Réutilise la logique de points de décision
    de sl.mjai_parser.events_to_samples (skips inclus, ron ignoré)."""
    from mahjong_ai.sl.mjai_parser import (GameState, _compute_pending_calls,
                                           mjai_tile_to_34,
                                           mjai_tiles_to_counts)

    fragments = []
    for pov in range(4):
        state = GameState()
        rec = None
        rows: list[dict] = []
        pending_calls: dict = {}
        pending_riichi_check = False
        kyoku_no = -1

        def close_kyoku():
            nonlocal rows, rec
            if rec is not None and rows:
                # downcast sans perte : vocab < 1628 (int16), masques 0/1
                # (fp16) -> ~2x moins de RAM et de cache ; batch_pad et
                # pad_trajectories recastent vers les dtypes du modèle.
                fragments.append({
                    'tokens': np.stack([r['tokens'] for r in rows])
                    .astype(np.int16),
                    'slot_mask': np.stack([r['slot_mask'] for r in rows])
                    .astype(np.float16),
                    'head_ids': np.asarray([r['head_id'] for r in rows],
                                           np.int8),
                    'avail_weights': np.stack(
                        [r['avail_weights'] for r in rows])
                    .astype(np.float16),
                    'avail_probs': np.stack([r['avail_probs'] for r in rows])
                    .astype(np.float16),
                    'action_taken': np.asarray([r['action'] for r in rows],
                                               np.int16),
                    'num_steps': len(rows), 'pov': pov,
                })
            rows, rec = [], None

        for ev in events:
            et = ev.get('type')

            if et in ('start_game', 'end_game'):
                continue
            if et in ('end_kyoku', 'ryukyoku'):
                if pending_calls:
                    pending_calls = {}
                state.pending_tile = None
                if et == 'end_kyoku':
                    close_kyoku()
                continue
            if et == 'start_kyoku':
                close_kyoku()
                kyoku_no += 1
                saved_kyoutaku = state.kyoutaku
                state.reset_kyoku()
                state.kyoutaku = saved_kyoutaku
                state.oya = ev.get('oya', 0)
                state.bakaze = ev.get('bakaze', 'E')
                state.kyoku = ev.get('kyoku', 1)
                state.honba = ev.get('honba', 0)
                state.scores = ev.get('scores', [25000] * 4)
                tehais = ev.get('tehais', [])
                for s in range(4):
                    if s < len(tehais):
                        state.hands[s] = mjai_tiles_to_counts(tehais[s])
                dora = ev.get('dora_marker')
                if dora:
                    state.dora_indicators = [mjai_tile_to_34(dora)]
                rec = SeatRecorder(pov)
                continue

            if et == 'tsumo':
                actor = ev.get('actor')
                tile = mjai_tile_to_34(ev.get('pai'))
                if pending_calls:
                    pending_calls = {}
                    state.pending_tile = None
                if actor is not None and tile >= 0:
                    state.hands[actor][tile] += 1
                    state.last_draw[actor] = tile
                    state.wall_remaining = max(0, state.wall_remaining - 1)
                    if actor == pov and not state.riichi[pov]:
                        try:
                            sh = _shanten_of_or(state, pov)
                        except Exception:
                            sh = None
                        hand_closed = all(
                            m.get('type') == 'kan_closed'
                            for m in state.melds[pov])
                        if sh == 0 and hand_closed:
                            pending_riichi_check = True
                continue

            if et == 'dahai':
                actor = ev.get('actor')
                tile = mjai_tile_to_34(ev.get('pai'))
                if actor == pov and rec is not None and tile >= 0:
                    if pending_riichi_check and not state.riichi[pov]:
                        rows.append(_call_row(state, rec, HEAD_RIICHI, 0,
                                              _bin_mask4([1])))
                        pending_riichi_check = False
                    rows.append(_discard_row(state, rec, tile))
                if actor is not None and tile >= 0:
                    state.hands[actor][tile] -= 1
                    state.river_all[actor][tile] += 1
                    state.discard_history[actor].append(
                        (tile, bool(ev.get('tsumogiri', False))))
                    state.last_discarder = actor
                    state.pending_tile = tile
                    pending_calls = _compute_pending_calls(state, actor, tile)
                continue

            if et in ('chi', 'pon', 'daiminkan', 'kakan', 'ankan'):
                actor = ev.get('actor')
                if actor == pov and rec is not None:
                    if et == 'chi':
                        consumed = [mjai_tile_to_34(t)
                                    for t in ev.get('consumed', [])]
                        called = mjai_tile_to_34(ev.get('pai'))
                        all_t = sorted(consumed + [called])
                        variant = CHOW_MID
                        if all_t == [called - 2, called - 1, called]:
                            variant = CHOW_LOWER
                        elif all_t == [called, called + 1, called + 2]:
                            variant = CHOW_UPPER
                        mask = _bin_mask4([CHOW_LOWER, CHOW_MID, CHOW_UPPER])
                        rows.append(_call_row(state, rec, HEAD_CHOW, variant,
                                              mask))
                    else:
                        head = HEAD_PONG if et == 'pon' else HEAD_KONG
                        rows.append(_call_row(state, rec, head, 1,
                                              _bin_mask4([1])))
                elif pov in pending_calls and rec is not None:
                    r = _skip_row(state, rec, pending_calls[pov])
                    if r is not None:
                        rows.append(r)
                pending_calls = {}
                state.pending_tile = None
                called = mjai_tile_to_34(ev.get('pai'))
                if called >= 0 and state.last_discarder is not None \
                        and state.last_discarder != actor:
                    state.discards[state.last_discarder][called] -= 1
                    if state.discards[state.last_discarder][called] < 0:
                        state.discards[state.last_discarder][called] = 0
                if actor is not None:
                    consumed = [mjai_tile_to_34(t)
                                for t in ev.get('consumed', [])]
                    if et == 'kakan':
                        if called >= 0:
                            state.hands[actor][called] -= 1
                        for m in state.melds[actor]:
                            if m.get('type') == 'pon' \
                                    and m['tiles'][0] == called:
                                m['type'] = 'shouminkan'
                                m['tiles'].append(called)
                                break
                    elif et == 'ankan':
                        for t in consumed:
                            if t >= 0:
                                state.hands[actor][t] -= 1
                        state.melds[actor].append(
                            {'type': 'kan_closed',
                             'tiles': [consumed[0]] * 4, 'reds': (),
                             'src': actor})
                    else:
                        for t in consumed:
                            if t >= 0:
                                state.hands[actor][t] -= 1
                        if called >= 0:
                            mtype = ('chi' if et == 'chi' else
                                     'kan_open' if et == 'daiminkan'
                                     else 'pon')
                            tiles_out = (sorted(consumed + [called])
                                         if et == 'chi'
                                         else [called] * (3 if et == 'pon'
                                                          else 4))
                            state.melds[actor].append(
                                {'type': mtype, 'tiles': tiles_out,
                                 'reds': (),
                                 'src': state.last_discarder or actor})
                continue

            if et == 'reach':
                actor = ev.get('actor')
                if actor == pov and rec is not None:
                    rows.append(_call_row(state, rec, HEAD_RIICHI, 1,
                                          _bin_mask4([1])))
                if actor is not None:
                    state.riichi[actor] = True
                    state.riichi_turn[actor] = len(
                        state.discard_history[actor])
                    pending_riichi_check = False
                continue

            if et == 'reach_accepted':
                state.kyoutaku += 1
                continue

            if et == 'dora':
                dora = ev.get('dora_marker')
                if dora:
                    idx = mjai_tile_to_34(dora)
                    if idx >= 0:
                        state.dora_indicators.append(idx)
                continue

            if et == 'hora':
                pending_calls = {}
                state.pending_tile = None
                state.kyoutaku = 0
                continue

        close_kyoku()
    return fragments


def _skip_row(state, rec: SeatRecorder, calls: dict) -> dict:
    """Skip d'appel (pon/kan/chi offerts mais refusés) — priorité mjai."""
    if calls.get('ron'):
        return None                          # ron toujours oui
    st = read_state(state, rec.seat)
    rec.observe_and_record(**st)
    tokens, mask = rec.last_step()
    if calls.get('kan'):
        return _row(tokens, mask, HEAD_KONG, 0, _bin_mask4([1]))
    if calls.get('pon'):
        return _row(tokens, mask, HEAD_PONG, 0, _bin_mask4([1]))
    if calls.get('chi'):
        variants = [int(v) for v in calls.get('chi_variants', [])]
        return _row(tokens, mask, HEAD_CHOW, CHOW_PASS, _bin_mask4(variants))
    return None


def _shanten_of_or(state, pov):
    from mahjong_ai.sl.mjai_parser import shanten_of
    return shanten_of(state.get_shanten_counts(pov).astype(np.int32)
                      .tolist())


# ---------------------------------------------------------- cache fragments -- #
_CACHE_VERSION = 'miai_frag_v2'      # bump si le walker change
_SHARD_FILES = 2000                  # fichiers de logs par shard du cache


def _files_md5(files: list[str]) -> str:
    h = hashlib.md5()
    for fp in files:
        h.update(fp.encode('utf-8', 'ignore'))
        h.update(b'\x00')
    return h.hexdigest()


def _cache_read_meta(cache_dir: str) -> dict | None:
    try:
        with open(os.path.join(cache_dir, 'meta.json'),
                  encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def _cache_write_meta(cache_dir: str, meta: dict) -> None:
    tmp = os.path.join(cache_dir, 'meta.json.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(meta, f)
    os.replace(tmp, os.path.join(cache_dir, 'meta.json'))


def _cache_write_shard(cache_dir: str, idx: int, frags: list) -> None:
    path = os.path.join(cache_dir, f'frag_{idx:05d}.pkl')
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(frags, f, protocol=4)
    os.replace(tmp, path)


def load_fragments(data_dir: str, max_files: int | None = None,
                   verbose: bool = True,
                   cache_dir: str | None = None) -> list[dict]:
    """Parcourt les logs mjai (.zst/.json[l]) -> fragments SL.

    Cache shardé + meta.json quand cache_dir est fourni et max_files est
    None : hits complets (parse sauté), reprise après interruption
    (n_files du meta), wipe si la version/le dossier change. Une erreur
    disque pendant l'écriture dégrade en « sans cache » sans tuer le parse."""
    from mahjong_ai.sl.mjai_parser import parse_mjai_zst_file
    exts = ('.zst', '.json.zst', '.jsonl', '.json')
    files = []
    for root, _dirs, names in os.walk(data_dir):
        for n in names:
            if any(n.endswith(e) for e in exts):
                files.append(os.path.join(root, n))
    files.sort()
    if max_files:
        files = files[:max_files]
    if verbose:
        print(f"[sl_pretrain] {len(files)} fichiers de logs", flush=True)

    write_cache = cache_dir is not None and max_files is None
    fragments: list[dict] = []
    start_file, next_shard = 0, 0
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        meta = _cache_read_meta(cache_dir)
        valid = (meta is not None
                 and meta.get('version') == _CACHE_VERSION
                 and meta.get('data_dir') == os.path.abspath(data_dir)
                 and meta.get('files_md5') == _files_md5(files))
        if valid and max_files is None:
            for i in range(int(meta.get('n_shards', 0))):
                with open(os.path.join(cache_dir, f'frag_{i:05d}.pkl'),
                          'rb') as f:
                    fragments.extend(pickle.load(f))
            start_file = int(meta.get('n_files', 0))
            next_shard = int(meta.get('n_shards', 0))
            if verbose and start_file >= len(files):
                print(f"[sl_pretrain] cache complet : {len(fragments)} "
                      f"fragments, parse ignoré", flush=True)
                return fragments
            if verbose:
                print(f"[sl_pretrain] reprise du cache après "
                      f"{start_file}/{len(files)} fichiers "
                      f"({len(fragments)} fragments)", flush=True)
        elif write_cache:
            for n in os.listdir(cache_dir):
                if n.startswith('frag_') or n == 'meta.json':
                    try:
                        os.remove(os.path.join(cache_dir, n))
                    except OSError:
                        pass

    t0 = time.time()
    buf: list[dict] = []
    cache_broken = not write_cache
    for i in range(start_file + 1, len(files) + 1):
        fp = files[i - 1]
        try:
            events = parse_mjai_zst_file(fp)
        except Exception as e:
            events = None
            if verbose:
                print(f"[sl_pretrain] {os.path.basename(fp)}: parse KO {e}")
        if events:
            try:
                frs = game_to_fragments(events)
            except Exception as e:
                frs = None
                if verbose:
                    print(f"[sl_pretrain] {os.path.basename(fp)}: "
                          f"walker KO {e}")
            if frs:
                fragments.extend(frs)
                buf.extend(frs)
                if verbose and (i % 200 == 0 or i == len(files)):
                    n_steps = sum(f['num_steps'] for f in fragments)
                    print(f"[sl_pretrain] {i}/{len(files)} fichiers, "
                          f"{len(fragments)} fragments, {n_steps} lignes "
                          f"({time.time() - t0:.0f}s)", flush=True)
        # flush périodique même si le fichier courant a échoué (sinon le
        # meta ne serait jamais « complete » si le DERNIER fichier KO)
        if not cache_broken and (i % _SHARD_FILES == 0
                                 or i == len(files)):
            try:
                if buf:
                    _cache_write_shard(cache_dir, next_shard, buf)
                    next_shard += 1
                    buf = []
                _cache_write_meta(cache_dir, {
                    'version': _CACHE_VERSION,
                    'data_dir': os.path.abspath(data_dir),
                    'files_md5': _files_md5(files),
                    'n_files': i,
                    'n_fragments': len(fragments),
                    'n_shards': next_shard,
                    'complete': i >= len(files)})
            except OSError as e:
                print(f"[sl_pretrain] cache KO ({e}) — suite sans cache",
                      flush=True)
                cache_broken = True
    return fragments


# ------------------------------------------------------------------ train -- #
def batch_pad(fragments: list[dict], device) -> dict:
    from mahjong_ai.v2.ftt import K_FIELDS
    from mahjong_ai.miai.buffer import SLOTS
    B = len(fragments)
    T = max(int(f['num_steps']) for f in fragments)
    out = {'num_steps': torch.zeros(B, dtype=torch.int32)}
    out['tokens'] = torch.zeros(B, T, K_FIELDS, SLOTS, dtype=torch.int64)
    out['slot_mask'] = torch.zeros(B, T, K_FIELDS, SLOTS,
                                   dtype=torch.float32)
    out['head_ids'] = torch.zeros(B, T, dtype=torch.int64)
    out['avail_weights'] = torch.zeros(B, T, A_MAX, dtype=torch.float32)
    out['action_taken'] = torch.zeros(B, T, dtype=torch.int64)
    for b, fr in enumerate(fragments):
        n = int(fr['num_steps'])
        out['num_steps'][b] = n
        out['tokens'][b, :n] = torch.as_tensor(fr['tokens'],
                                               dtype=torch.int64)
        out['slot_mask'][b, :n] = torch.as_tensor(fr['slot_mask'],
                                                  dtype=torch.float32)
        out['head_ids'][b, :n] = torch.as_tensor(fr['head_ids'],
                                                 dtype=torch.int64)
        out['avail_weights'][b, :n] = torch.as_tensor(fr['avail_weights'],
                                                      dtype=torch.float32)
        out['action_taken'][b, :n] = torch.as_tensor(fr['action_taken'],
                                                     dtype=torch.int64)
    return {k: v.to(device) for k, v in out.items()}


def ce_loss(agent: MIAIAgent, batch: dict, temperature: float = 1.0):
    """Cross-entropie par ligne : discard 34, appels candidats du type."""
    logits_d, logits_c = agent.forward_grid(batch['tokens'],
                                            batch['slot_mask'])
    B, T = batch['head_ids'].shape
    dev = batch['head_ids'].device          # MÊME device que le batch
    rows = torch.arange(B, device=dev).view(B, 1).expand(B, T)
    t_idx = torch.arange(T, device=dev).view(1, T).expand(B, T)
    valid = t_idx < batch['num_steps'].view(B, 1).to(dev)
    is_disc = (batch['head_ids'] == HEAD_DISCARD) & valid

    # logits par ligne : discard -> 34 ; appels -> 4 candidats du type
    n_cand = torch.full((B, T), 2.0, device=logits_d.device)
    n_cand[batch['head_ids'] == HEAD_CHOW] = 4.0
    ar = torch.arange(A_MAX, device=logits_d.device).view(1, 1, -1)
    logits_call_pad = torch.full((B, T, A_MAX), -1e4,
                                 device=logits_c.device)
    logits_call_pad[:, :, :4] = logits_c
    logits_call_pad = logits_call_pad.masked_fill(ar >= n_cand.unsqueeze(-1),
                                                  -1e4)
    logits = torch.where(is_disc.unsqueeze(-1), logits_d,
                         logits_call_pad)
    logits = logits.masked_fill(batch['avail_weights'] <= 0, -1e4)
    logp = torch.log_softmax(logits, dim=-1)
    ll = logp[rows, t_idx, batch['action_taken']]
    ll = ll * valid.float()

    # moyenne par type (discard et appels comptent autant)
    disc_ll = ll[is_disc]
    call_ll = ll[(~is_disc) & valid]
    terms = []
    if disc_ll.numel():
        terms.append(-disc_ll.mean())
    if call_ll.numel():
        terms.append(-call_ll.mean())
    loss = torch.stack(terms).mean()
    with torch.no_grad():
        acc_d = (logits.argmax(-1)[is_disc]
                 == batch['action_taken'][is_disc]).float().mean() \
            if is_disc.any() else torch.tensor(0.0)
        acc_c = (logits.argmax(-1)[(~is_disc) & valid]
                 == batch['action_taken'][(~is_disc) & valid]).float().mean() \
            if ((~is_disc) & valid).any() else torch.tensor(0.0)
    return loss, float(acc_d), float(acc_c)


def train(args) -> None:
    device = torch.device(args.device if args.device != 'auto'
                          else ('cuda' if torch.cuda.is_available()
                                else 'cpu'))
    print(f"[sl_pretrain] device = {device}", flush=True)
    cfg = MIAIConfig(d=args.d, layers=args.layers, heads=args.heads,
                     window=args.window, dff=args.dff)
    base_epoch = 0
    best_val = -1.0
    if args.init_from:
        # [fix initfrom v1] reprise warm-start : poids + config du checkpoint
        # font foi. L'état Muon/Adam repart de zéro (transitoire bref au
        # premier epoch, normal). best_val part de la valeur du checkpoint :
        # agent.pt n'est écrasé que par un epoch MEILLEUR.
        cfg_ck, agent, ck_extra = load_agent_checkpoint(args.init_from,
                                                        device=str(device))
        diff = [k for k in ('d', 'layers', 'heads', 'window', 'dff')
                if getattr(cfg_ck, k, None) != getattr(cfg, k, None)]
        if diff:
            print(f"[sl_pretrain] init-from: config du checkpoint fait foi "
                  f"({', '.join(f'{k}={getattr(cfg_ck, k)}' for k in diff)} "
                  f"≠ CLI)", flush=True)
        cfg = cfg_ck
        b = ck_extra.get('val_acc_discard')
        best_val = float(b) if b is not None else -1.0
        base_epoch = int(ck_extra.get('epoch', 0) or 0)
        print(f"[sl_pretrain] init depuis {args.init_from} (epoch "
              f"{base_epoch}, val_acc_discard={b})", flush=True)
    else:
        agent = MIAIAgent(cfg).to(device)
    opt = configure_optimizer(agent, lr=args.lr, cfg=cfg)

    print(f"[sl_pretrain] chargement des logs {args.data_dir}", flush=True)
    fragments = load_fragments(args.data_dir, args.max_files,
                               verbose=True,
                               cache_dir=(None if args.no_cache
                                          else args.cache_dir))
    if not fragments:
        raise SystemExit("aucun fragment — vérifier --data-dir")
    order = list(range(len(fragments)))
    random.Random(args.seed).shuffle(order)
    n_val = max(1, int(len(order) * args.val_frac))
    val_ids = order[:n_val]
    train_ids = order[n_val:]
    print(f"[sl_pretrain] {len(train_ids)} fragments train / {n_val} val",
          flush=True)

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    saved = False
    rng = random.Random(args.seed + 1)
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train_ids)
        t0 = time.time()
        ep_loss = ep_ad = ep_ac = nb = 0.0
        for start in range(0, len(train_ids), args.batch_games):
            ids = train_ids[start:start + args.batch_games]
            batch = batch_pad([fragments[i] for i in ids], device)
            loss, acc_d, acc_c = ce_loss(agent, batch)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.detach())
            ep_ad += acc_d
            ep_ac += acc_c
            nb += 1
        msg = (f"[sl_pretrain] epoch {base_epoch + epoch}/"
               f"{base_epoch + args.epochs} "
               f"loss={ep_loss / max(nb, 1):.4f} "
               f"acc_discard={ep_ad / max(nb, 1):.4f} "
               f"acc_calls={ep_ac / max(nb, 1):.4f} "
               f"({time.time() - t0:.0f}s)")
        if args.eval_every and epoch % args.eval_every == 0:
            agent.eval()
            v_loss = v_ad = v_ac = vn = 0.0
            with torch.no_grad():
                for start in range(0, len(val_ids), args.batch_games):
                    ids = val_ids[start:start + args.batch_games]
                    batch = batch_pad([fragments[i] for i in ids], device)
                    loss, acc_d, acc_c = ce_loss(agent, batch)
                    v_loss += float(loss.detach())
                    v_ad += acc_d
                    v_ac += acc_c
                    vn += 1
            agent.train()
            val_score = v_ad / max(vn, 1)
            msg += (f" | val loss={v_loss / max(vn, 1):.4f} "
                    f"acc_discard={val_score:.4f} "
                    f"acc_calls={v_ac / max(vn, 1):.4f}")
            if val_score >= best_val:
                best_val = val_score
                save_checkpoint(args.output, cfg=cfg, agent=agent,
                                extra={'val_acc_discard': float(val_score),
                                       'epoch': base_epoch + epoch})
                saved = True
                msg += " [sauvé]"
        print(msg, flush=True)
    if not saved:
        if args.init_from:
            # reprise : aucun epoch n'a fait mieux que le checkpoint de
            # départ -> ne PAS écraser agent.pt avec un modèle moins bon
            print(f"[sl_pretrain] aucun epoch > val_acc_discard="
                  f"{best_val:.4f} -> {args.output} inchangé", flush=True)
        else:
            # aucune éval sauvegardée (eval_every=0) -> dernier epoch
            save_checkpoint(args.output, cfg=cfg, agent=agent,
                            extra={'epoch': args.epochs})
            print(f"[sl_pretrain] checkpoint final -> {args.output}",
                  flush=True)
    else:
        print(f"[sl_pretrain] meilleur checkpoint conservé -> {args.output} "
              f"(val_acc_discard={best_val:.4f})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(
        description='Warm-start SL du FTT MIAI sur logs mjai tonpusen.')
    p.add_argument('--data-dir', default='data\\tenhou_tonpusen')
    p.add_argument('--output', default='checkpoints\\miai_sl\\agent.pt')
    p.add_argument('--cache-dir', default='cache\\miai_sl_fragments')
    p.add_argument('--no-cache', action='store_true')
    p.add_argument('--init-from', dest='init_from', default=None,
                   help='checkpoint miai_v1 de départ (reprise SL sans '
                        'refaire les epochs précédents)')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--batch-games', type=int, default=16)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--val-frac', dest='val_frac', type=float, default=0.05)
    p.add_argument('--eval-every', dest='eval_every', type=int, default=1)
    p.add_argument('--max-files', dest='max_files', type=int, default=None)
    p.add_argument('--d', type=int, default=256)
    p.add_argument('--layers', type=int, default=8)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--window', type=int, default=48)
    p.add_argument('--dff', type=int, default=512)
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    train(args)


if __name__ == '__main__':
    main()
