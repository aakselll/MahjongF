"""Collecte self-play MIAI : rollout multiprocess + serveur d'inférence
batché GPU (cache anneau KV par siège, cf. ftt.step_ring).

Deux modes :

* LOCAL (repli, CPU) : chaque worker charge UNE copie de la politique FTT
  et fait ses forwards un pas à la pas sur CPU — comportement historique,
  utilisé si workers<=1 ou si aucun GPU n'est disponible pour l'inférence ;
* SERVEUR (défaut sur CUDA) : les workers ne font que le moteur de jeu et
  la construction des tokens (~2 ms/décision) ; les décisions sont envoyées
  au processus principal qui les traite en BATCH sur GPU via un cache
  anneau partagé (une ligne par siège de chaque partie active). Le forward
  CPU 23 ms/décision devient ~0.2-0.5 ms/décision effectif côté GPU.

Le Pool de workers est PERSISTANT (créé une fois, réutilisé entre les
itérations d'entraînement : plus de respawn/rechargement à chaque itération).
Le serveur recharge la politique dès que le fichier change (mtime).

Décisions :
  * DISCARD -> 34 candidats (head MAIN) ; RIICHI/CHOW/PONG/KONG -> head
    GLOBAL (2 ou 4 candidats) ; RON -> toujours oui, jamais de ligne ;
  * la ligne de transition stocke head_id, action, avail_weights paddé
    A=34, avail_probs (collecte), tokens/masque du pas ;
  * récompense terminale par fragment : paiements de manche (4 joueurs) +
    uma de placement à la fin de partie (profil mikiri_b par défaut),
    gamma=1.0 (récompense terminale non escomptée, papier FTT).

Le mapping sièges du moteur (interne vs réel, dealer en rotation) est
géré explicitement : tout l'espace de tokens est INTERNE (cohérent),
les paiements/scores sont convertis.

ÉVALUATION VS RÉFÉRENCE (opponent_path) : si un chemin d'opposant est
fourni à rollout_games, chaque partie oppose la politique principale aux
sièges RÉELS (0,1) pour game_id pair, (2,3) pour game_id impair —
l'identité de politique suit le joueur RÉEL (le mapping interne->réel
tourne à chaque manche, un seat interne ne désigne pas le même joueur
d'une manche à l'autre). L'équilibre dealer/rebuts est assuré par
l'alternance paire/impaire. En mode serveur, deux agents batchés cohabitent
(ROUTAGE par seat_real transmis dans la requête). Sans opponent_path,
comportement self-play historique STRICTEMENT inchangé.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import queue as _queue
import time

import numpy as np
import torch

from mahjong_ai.envs.multi_agent import (DISCARD, PONG, CHOW, KONG, RIICHI,
                                         RON)
from mahjong_ai.miai.fields import SeatRecorder, read_engine_state
from mahjong_ai.miai.model import (A_MAX, N_PLAYERS, HEAD_DISCARD,
                                   HEAD_RIICHI, HEAD_CHOW, HEAD_PONG,
                                   HEAD_KONG, MIAIConfig, load_agent_checkpoint)

_HORIZON = 48        # décisions max d'un siège dans une manche


# ------------------------------------------------------------------ worker -- #
_W = {'agent': None, 'cfg': None, 'opp': None}


def _worker_init(policy_path: str, device: str = 'cpu',
                 opponent_path: str | None = None) -> None:
    torch.set_num_threads(1)
    cfg, agent, _ = load_agent_checkpoint(policy_path, device=device)
    agent.eval()
    _W['agent'], _W['cfg'], _W['opp'] = agent, cfg, None
    if opponent_path:
        _c, ag, _x = load_agent_checkpoint(opponent_path, device=device)
        ag.eval()
        _W['opp'] = ag


def _masked_sample(logits: np.ndarray, mask: np.ndarray,
                   temperature: float, rng: np.random.Generator
                   ) -> tuple[int, np.ndarray, np.ndarray]:
    """softmax masqué -> (action, probs complètes, masque paddé)."""
    logits = np.asarray(logits, dtype=np.float64)
    mask = (np.asarray(mask, dtype=np.float32) > 0.5).astype(np.float64)
    z = logits / max(temperature, 1e-6)
    z = np.where(mask > 0, z, -1e10)
    z = z - z[mask > 0].max() if (mask > 0).any() else z
    e = np.exp(z) * mask
    probs = e / e.sum()
    a = int(rng.choice(len(probs), p=probs))
    return a, probs.astype(np.float32), mask.astype(np.float32)


def _action_space(at: int, logits_d: np.ndarray, logits_c: np.ndarray):
    """(logits candidats, head_id, n_candidats) pour un type de requête."""
    if at == DISCARD:
        return logits_d, HEAD_DISCARD, 34
    if at == CHOW:
        return logits_c[:4], HEAD_CHOW, 4
    if at == RIICHI:
        return logits_c[:2], HEAD_RIICHI, 2
    if at == PONG:
        return logits_c[:2], HEAD_PONG, 2
    if at == KONG:
        return logits_c[:2], HEAD_KONG, 2
    raise ValueError(f"type de requête sans décision: {at}")


# ------------------------------------------------- adaptateurs de politique -- #
class _LocalPolicy:
    """Forwards un pas à la pas sur les copies CPU du worker (mode local).
    Avec un opposant chargé (_W['opp']), route par siège RÉEL selon la
    partition a_seats de la partie en cours."""

    def __init__(self) -> None:
        self.a_seats = (0, 1)

    def new_game(self, a_seats=None) -> None:
        self.a_seats = tuple(a_seats) if a_seats is not None else (0, 1)
        _W['agent'].init_rollout(n_seats=4, device='cpu')
        if _W.get('opp') is not None:
            _W['opp'].init_rollout(n_seats=4, device='cpu')

    def reset_round(self) -> None:
        _W['agent'].reset_rollout()
        if _W.get('opp') is not None:
            _W['opp'].reset_rollout()

    def step(self, seat: int, tokens: np.ndarray, mask: np.ndarray,
             seat_real: int | None = None):
        opp = _W.get('opp')
        if opp is not None and seat_real is not None \
                and int(seat_real) not in self.a_seats:
            return opp.step_seat(seat, tokens, mask)
        return _W['agent'].step_seat(seat, tokens, mask)


class _RpcPolicy:
    """Décision déléguée au serveur d'inférence du processus principal."""

    def __init__(self, wi: int, req_q, rep_q):
        self.wi, self.req_q, self.rep_q = wi, req_q, rep_q
        self.a_seats = (0, 1)

    def new_game(self, a_seats=None) -> None:
        self.a_seats = tuple(a_seats) if a_seats is not None else (0, 1)
        self.req_q.put({'cmd': 'new_game', 'wi': self.wi,
                        'rows': [4 * self.wi + s for s in range(4)],
                        'a_seats': self.a_seats})

    def reset_round(self) -> None:
        self.req_q.put({'cmd': 'reset', 'wi': self.wi})

    def step(self, seat: int, tokens: np.ndarray, mask: np.ndarray,
             seat_real: int | None = None):
        self.req_q.put({'wi': self.wi, 'seat': int(seat),
                        'seat_real': (None if seat_real is None
                                      else int(seat_real)),
                        'tokens': tokens, 'mask': mask})
        return self.rep_q.get()


def play_games(n_games: int, *, seed: int = 0, temperature: float = 1.0,
               horizon: int = _HORIZON, reward_mode: str = 'round',
               payment_scale: float = 1.0, uma=(0.045, 0.015, -0.015,
                                                -0.045),
               uma_scale: float = 1.0,
               first_game_id: int = 0) -> tuple[list[dict], list[dict]]:
    """Joue des parties self-play en local (copie CPU de la politique)
    -> (fragments, résumés de partie). first_game_id : décalage global
    des game_id (alterne la partition EMA/opposant entre workers en mode
    2v2)."""
    return _play_games(n_games, seed=seed, temperature=temperature,
                       horizon=horizon, reward_mode=reward_mode,
                       payment_scale=payment_scale, uma=uma,
                       uma_scale=uma_scale, first_game_id=first_game_id,
                       policy=_LocalPolicy())


def _play_games(n_games: int, *, seed: int, temperature: float,
                horizon: int, reward_mode: str, payment_scale: float,
                uma, uma_scale: float, policy, first_game_id: int = 0
                ) -> tuple[list[dict], list[dict]]:
    """Boucle de jeu commune (identique local/serveur) -> (fragments,
    résumés). Un fragment = {tokens, slot_mask, head_ids, avail_weights,
    avail_probs, action_taken, rewards, player_ids, num_steps, game_id,
    round_no, seat}. game_id est GLOBAL (first_game_id + gi) : en mode
    2v2, la politique principale occupe les sièges réels (0,1) des
    parties paires et (2,3) des impaires."""
    rng = np.random.default_rng(seed)
    uma = np.asarray(uma, dtype=np.float32)

    fragments: list[dict] = []
    summaries: list[dict] = []

    for gi in range(n_games):
        g_global = first_game_id + gi
        a_seats = (0, 1) if g_global % 2 == 0 else (2, 3)
        from mahjong_ai.training.game_env import GameEnv, PredictorHolder
        g = GameEnv(seed=int(rng.integers(0, 2 ** 31 - 1)),
                    predictor_holder=PredictorHolder(), game_log_buffer=None,
                    n_rounds=4, game_format='tonpuu', compute_lookahead=False)
        policy.new_game(a_seats=a_seats)
        game_frags: list[dict] = []
        round_no = 0
        game_done = False

        while not game_done:
            round_no += 1
            mapping = g._seat_mapping()          # interne -> réel
            policy.reset_round()
            recorders = [SeatRecorder(s) for s in range(4)]
            frags = {s: [] for s in range(4)}
            req = g.reset_round()

            while req is not None:
                seat_real = int(req['seat'])
                seat = mapping.index(seat_real)  # espace interne
                at = int(req['action_type'])

                if at == RON:
                    res = g.step(1)              # toujours ron
                    if res.get('round_done'):
                        break
                    req = res['next_request']
                    continue

                st = read_engine_state(g.round_env, seat)
                # scores internes depuis game_scores (référence fiable)
                st['scores'] = [float(g.game_scores[mapping[i]])
                                for i in range(4)]
                st['round_idx'] = max(0, int(g.round_num) - 1)
                st['honba'] = int(g.honba)
                st['kyoutaku'] = int(g.kyoutaku)
                rec = recorders[seat]
                rec.observe_and_record(**st)
                tokens_step, mask_step = rec.last_step()

                logits_d, logits_c = policy.step(seat, tokens_step,
                                                 mask_step,
                                                 seat_real=seat_real)
                cand_logits, head_id, n_cand = _action_space(
                    at, logits_d, logits_c)
                req_mask = np.asarray(req['mask'], dtype=np.float32).reshape(-1)
                if req_mask.shape[0] != n_cand:
                    req_mask = np.zeros(n_cand, np.float32)
                    req_mask[:len(req['mask'])] = np.asarray(req['mask'],
                                                             np.float32)
                action, probs, legal = _masked_sample(
                    cand_logits[:n_cand], req_mask, temperature, rng)

                weights_pad = np.zeros(A_MAX, np.float32)
                weights_pad[:n_cand] = legal[:n_cand]
                probs_pad = np.zeros(A_MAX, np.float32)
                probs_pad[:n_cand] = probs[:n_cand]
                frags[seat].append({
                    'tokens': tokens_step.astype(np.int32),
                    'slot_mask': mask_step.astype(np.float32),
                    'head_id': head_id,
                    'avail_weights': weights_pad,
                    'avail_probs': probs_pad,
                    'action': action,
                })

                res = g.step(action)
                if res.get('round_done'):
                    break
                req = res['next_request']

            # ---- fin de manche : paiements -> récompense terminale ----
            if res is None or not res.get('round_done', False):
                break                       # garde anti-boucle
            pay = np.zeros(N_PLAYERS, np.float32)
            raw = res.get('raw_round_rewards', {}) or {}
            # [FIX SEAT MAP] raw_round_rewards est indexé par joueur RÉEL
            # (game_env traduit final_rewards — internes — via mapping).
            # L'espace joueur des fragments et du GAE est INTERNE : le
            # siège interne i est occupé ce round par le joueur réel
            # mapping[i]. Sans conversion, 3 manches sur 4 (dealer_seat
            # ≠ 0) attribuent à chaque décideur le paiement d'un AUTRE
            # joueur (décalage cyclique = dealer_seat).
            for i in range(4):
                pay[i] = float(raw.get(mapping[i], 0.0)) * payment_scale
            if reward_mode == 'place':
                pay[:] = 0.0
            for s in range(4):
                if frags[s]:
                    n = len(frags[s])
                    rows = frags[s]
                    rewards = np.zeros((n, N_PLAYERS), np.float32)
                    rewards[-1] = pay
                    game_frags.append({
                        'tokens': np.stack([r['tokens'] for r in rows]),
                        'slot_mask': np.stack([r['slot_mask'] for r in rows]),
                        'head_ids': np.asarray([r['head_id'] for r in rows],
                                               np.int8),
                        'avail_weights': np.stack(
                            [r['avail_weights'] for r in rows]),
                        'avail_probs': np.stack([r['avail_probs'] for r in rows]),
                        'action_taken': np.asarray([r['action'] for r in rows],
                                                   np.int16),
                        'rewards': rewards,
                        'player_ids': np.full(n, s, np.int8),
                        'num_steps': n,
                        'game_id': g_global, 'round_no': round_no, 'seat': s,
                    })
            game_done = bool(res.get('game_done', False))
            if not game_done:
                req = g.reset_round()
            res = None

        # ---- fin de partie : uma de placement sur la DERNIÈRE manche ----
        ranks = g._current_ranks()
        if game_frags:
            # [FIX SEAT MAP] uma converti réel -> interne avec le mapping
            # de la DERNIÈRE manche (celui de la boucle while ci-dessus :
            # l'uma est ajouté aux fragments de cette dernière manche).
            uma_vec = np.zeros(N_PLAYERS, np.float32)
            for i in range(4):
                uma_vec[i] = uma[ranks[mapping[i]] - 1] * uma_scale
            last_by_seat = {}
            for fr in game_frags:
                if reward_mode == 'place':
                    fr['rewards'][:] = 0.0
                last_by_seat[fr['seat']] = fr
            for s, fr in last_by_seat.items():
                fr['rewards'][-1] += uma_vec
        fragments.extend(game_frags)

        scores = [float(x) for x in g.game_scores]
        summaries.append({'game_id': g_global,
                          'ranks': [int(r) for r in ranks],
                          'scores': scores,
                          'end_reason': g.end_reason,
                          'rounds': round_no,
                          'mean_rank': float(np.mean(ranks))})

    for fr in fragments:
        if fr['num_steps'] > horizon:
            raise RuntimeError(f"fragment {fr['num_steps']} pas > horizon "
                               f"{horizon} — augmenter --horizon")
    return fragments, summaries


def _worker_engine(wid: int, n_games: int, *, seed: int, temperature: float,
                   horizon: int, reward_mode: str, payment_scale: float,
                   uma, uma_scale: float, first_game_id: int = 0
                   ) -> tuple[list[dict], list[dict]]:
    """Point d'entrée du worker en mode serveur : moteur + tokens UNIQUEMENT
    (aucun modèle chargé) ; décisions via requêtes/réponses. Les queues
    sont héritées à la création du pool (initializer)."""
    return _play_games(n_games, seed=seed, temperature=temperature,
                       horizon=horizon, reward_mode=reward_mode,
                       payment_scale=payment_scale, uma=uma,
                       uma_scale=uma_scale, first_game_id=first_game_id,
                       policy=_RpcPolicy(wid, _WQ['req_q'],
                                         _WQ['rep_qs'][wid]))


_WQ: dict = {'req_q': None, 'rep_qs': None}


def _pool_init(req_q, rep_qs) -> None:
    """Héritage des queues à la création du pool (spawn-safe)."""
    _WQ['req_q'], _WQ['rep_qs'] = req_q, rep_qs


# ------------------------------------------------------- pool persistant ---- #
_POOL: dict = {'pool': None, 'workers': 0, 'req_q': None, 'rep_qs': None}


def _get_pool(n: int):
    """Pool spawn persistant + queues requête/réponse (créés une fois)."""
    if _POOL['pool'] is not None and _POOL['workers'] == n:
        return _POOL['pool'], _POOL['req_q'], _POOL['rep_qs']
    shutdown_pool()
    ctx = mp.get_context('spawn')
    req_q = ctx.Queue()
    rep_qs = [ctx.Queue() for _ in range(n)]
    pool = ctx.Pool(processes=n, initializer=_pool_init,
                    initargs=(req_q, rep_qs))
    _POOL.update(pool=pool, workers=n, req_q=req_q, rep_qs=rep_qs)
    return pool, req_q, rep_qs


def shutdown_pool() -> None:
    """Termine le pool persistant (appelé à la fin de l'entraînement)."""
    if _POOL['pool'] is not None:
        try:
            _POOL['pool'].terminate()
            _POOL['pool'].join()
        except Exception:
            pass
    _POOL.update(pool=None, workers=0, req_q=None, rep_qs=None)


# ---------------------------------------------------------- serveur batché -- #
_SERVERS: dict = {}       # policy_path -> {'agent', 'mtime', 'device'}


def _get_server_agent(policy_path: str, device, n_seats: int):
    """Agent batché du serveur, mis en cache PAR CHEMIN (rechargé si le
    fichier change) ; cache anneau réinitialisé à chaque rollout. Le
    registre permet à deux politiques (principale + opposant d'éval)
    de cohabiter sur le GPU."""
    dev = str(device)
    mtime = os.path.getmtime(policy_path)
    ent = _SERVERS.get(policy_path)
    if ent is None or ent['mtime'] != mtime or ent['device'] != dev:
        cfg, agent, _ = load_agent_checkpoint(policy_path, device=dev)
        agent.eval()
        ent = {'agent': agent, 'mtime': mtime, 'device': dev}
        _SERVERS[policy_path] = ent
    agent = ent['agent']
    agent.init_rollout_batch(n_seats, device=dev)
    return agent


def _rollout_server(policy_path: str, n_games: int, *, workers: int,
                    seed: int, temperature: float, horizon: int,
                    reward_mode: str, payment_scale: float, uma,
                    uma_scale: float, infer_device,
                    opponent_path: str | None = None
                    ) -> tuple[list[dict], list[dict]]:
    """Collecte en mode serveur : workers moteur-seul + forwards batchés
    GPU dans le processus principal (cache anneau, cf. ftt.step_ring).
    Avec opponent_path : évaluation 2v2 — la politique principale joue les
    sièges réels (0,1) des parties paires, (2,3) des impaires ; l'opposant
    joue les autres. Le routage se fait par seat_real (l'identité joueur
    réel est stable d'une manche à l'autre, contrairement au seat interne)."""
    workers = max(1, min(int(workers), n_games))
    per = max(1, n_games // workers)
    counts = [per] * workers
    counts[0] += n_games - per * workers
    pool, req_q, rep_qs = _get_pool(workers)
    agent = _get_server_agent(policy_path, infer_device, 4 * workers)
    opp = (_get_server_agent(opponent_path, infer_device, 4 * workers)
           if opponent_path else None)

    tasks = [pool.apply_async(
        _worker_engine,
        args=(w, counts[w]),
        kwds=dict(seed=seed + 1000 * w, temperature=temperature,
                  horizon=horizon, reward_mode=reward_mode,
                  payment_scale=payment_scale, uma=tuple(uma),
                  uma_scale=uma_scale,
                  first_game_id=sum(counts[:w])))
        for w in range(workers)]

    assign: dict = {}        # wi -> sièges réels de la politique principale
    stats = {'dec': 0, 'steps': 0, 'fwd': 0.0}
    while not all(t.ready() for t in tasks):
        try:
            item = req_q.get(timeout=0.05)
        except _queue.Empty:
            continue
        items = [item]
        t_drain = time.perf_counter()
        while len(items) < 4 * workers:
            if time.perf_counter() - t_drain > 0.005:
                break
            try:
                items.append(req_q.get_nowait())
            except _queue.Empty:
                time.sleep(0.0005)    # sonder pendant la fenêtre de lot
        # commandes d'abord (FIFO par producteur garanti)
        for it in items:
            cmd = it.get('cmd')
            if cmd == 'new_game':
                assign[it['wi']] = tuple(it.get('a_seats') or (0, 1))
                agent.reset_rollout_batch(seats=it['rows'])
                if opp is not None:
                    opp.reset_rollout_batch(seats=it['rows'])
            elif cmd == 'reset':
                seats = [4 * it['wi'] + s for s in range(4)]
                agent.reset_rollout_batch(seats=seats)
                if opp is not None:
                    opp.reset_rollout_batch(seats=seats)
        decs = [it for it in items if not it.get('cmd')]
        if not decs:
            continue
        t0 = time.perf_counter()
        if opp is None:
            reqs = [(4 * d['wi'] + int(d['seat']), d['tokens'], d['mask'])
                    for d in decs]
            outs = agent.step_batch(reqs)
        else:
            # routage 2v2 par siège réel ; un seat_real manquant (impossible
            # avec des workers à jour) repasse sur la politique principale
            outs: list = [None] * len(decs)
            for use_main, ag in ((True, agent), (False, opp)):
                grp, pos = [], []
                for i, d in enumerate(decs):
                    sr = d.get('seat_real')
                    main = (sr is None or int(sr)
                            in assign.get(d['wi'], (0, 1)))
                    if main == use_main:
                        grp.append((4 * d['wi'] + int(d['seat']),
                                    d['tokens'], d['mask']))
                        pos.append(i)
                if grp:
                    for i, out in zip(pos, ag.step_batch(grp)):
                        outs[i] = out
        stats['fwd'] += time.perf_counter() - t0
        stats['steps'] += 1
        stats['dec'] += len(decs)
        for d, out in zip(decs, outs):
            rep_qs[d['wi']].put(out)

    fragments: list[dict] = []
    summaries: list[dict] = []
    for t in tasks:
        fr, sm = t.get()
        fragments.extend(fr)
        summaries.extend(sm)
    if stats['steps']:
        print(f"[miai] serveur: {stats['dec']} décisions / "
              f"{stats['steps']} pas batchés "
              f"(moy {stats['dec'] / stats['steps']:.1f}/pas), "
              f"forward {stats['fwd']:.1f}s"
              + (" [eval 2v2]" if opp is not None else ""), flush=True)
    return fragments, summaries


def rollout_games(policy_path: str, n_games: int, *, workers: int, seed: int,
                  temperature: float, horizon: int, reward_mode: str,
                  payment_scale: float, uma, uma_scale: float,
                  infer_device=None, opponent_path: str | None = None
                  ) -> tuple[list[dict], list[dict]]:
    """Rollout parallèle.

    opponent_path : chemin d'une politique adverse figée -> évaluation 2v2
    (principale aux sièges réels (0,1) des parties paires, (2,3) des
    impaires). None = self-play historique, comportement inchangé.

    Mode serveur si workers>1 ET infer_device CUDA : pool persistant de
    workers moteur-seul + forwards batchés GPU (cache anneau). Sinon mode
    local historique : chaque worker charge la politique et fait ses
    forwards CPU un pas à la pas (Pool recréé à chaque appel)."""
    workers = max(1, int(workers))
    if workers > n_games:
        workers = n_games
    use_server = (workers > 1 and infer_device is not None
                  and torch.device(infer_device).type == 'cuda')
    if use_server:
        return _rollout_server(policy_path, n_games, workers=workers,
                               seed=seed, temperature=temperature,
                               horizon=horizon, reward_mode=reward_mode,
                               payment_scale=payment_scale, uma=uma,
                               uma_scale=uma_scale,
                               infer_device=torch.device(infer_device),
                               opponent_path=opponent_path)
    if workers <= 1:
        _worker_init(policy_path, 'cpu', opponent_path)
        return play_games(n_games, seed=seed, temperature=temperature,
                          horizon=horizon, reward_mode=reward_mode,
                          payment_scale=payment_scale, uma=uma,
                          uma_scale=uma_scale)
    per = max(1, n_games // workers)
    counts = [per] * workers
    counts[0] += n_games - per * workers
    # initargs : UN seul tuple, déballé en _worker_init(*initargs) pour
    # CHAQUE worker — pas une liste de tuples par worker (sinon TypeError
    # « takes from 1 to 2 positional arguments but N were given » et le
    # Pool respawn des workers en boucle).
    with mp.get_context('spawn').Pool(
            processes=workers, initializer=_worker_init,
            initargs=(policy_path, 'cpu', opponent_path)) as pool:
        jobs = [pool.apply_async(play_games, kwds=dict(
            n_games=c, seed=seed + 1000 * w, temperature=temperature,
            horizon=horizon, reward_mode=reward_mode,
            payment_scale=payment_scale, uma=tuple(uma),
            uma_scale=uma_scale, first_game_id=sum(counts[:w])))
            for w, c in enumerate(counts)]
        fragments: list[dict] = []
        summaries: list[dict] = []
        for j in jobs:
            fr, sm = j.get()
            fragments.extend(fr)
            summaries.extend(sm)
    return fragments, summaries


__all__ = ["rollout_games", "play_games", "shutdown_pool", "_HORIZON"]
