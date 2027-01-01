"""
Sniffer FTT — agent MIAI (mahjong_ai/miai) dans le sniffer Mahjong Soul.

Lance comme le sniffer habituel, mais l'inference est l'agent FTT (VRPO /
sl_pretrain) au lieu des 5 tetes CNN Suphx :

    mitmdump -s mahjong_ai/sniffer_ftt.py

Variables d'environnement :
    FTTS_AGENT   : checkpoint miai_v1 (agent_ema.pt recommande, sinon
                   agent.pt) — REQUIS, sinon l'addon refuse de demarrer.
    FTTS_DEVICE  : "cpu" (defaut) ou "cuda"
    MIAI_ENABLE  : "1" = options Mikiri affichees en plus (moteur independant)
    AUTOPLAY_*   : injection automatique, identique au sniffer Suphx

Ce qui est reutilise de sniffer_suphx (aucune regression sur l'ancien
sniffer, qui reste utilisable en parallele) :
    - parse_message + GameState (machine a etats Majsoul)
    - masques de legalite (defausse/pon/chi/kan/riichi/ron)
    - agari rule-based (RON/ZIMO — l'agent FTT n'a pas de tete de win,
      MIAI/Mortal non plus : RON toujours oui si legal)
    - affichage show_all_heads + compute_final_recommendation
    - compute_final_action + autoplayer (injection client)
    - moteur Mikiri optionnel (miai_render)

Bridge GameState -> SeatRecorder (meme contrat que le collector RL) :
    - hand        : state.hand_counts (34)
    - rivers      : state._discard_hist (paires (tile34, tsumogiri), deja
                    tenues par le sniffer) — la tuile claimee y reste, comme
                    river_all cote GameEnv
    - melds       : state.melds / state.opp_melds, enrichis du `src`
                    (reconstruit par diff de trames : pon/chi/daiminkan ->
                    discarder ; ankan/kakan -> le siege lui-meme) ; la
                    mutation pon->shouminkan est rejouee en pseudo-kakan
    - dora/scores : state.dora_indicators / state.scores
    - riichi_turns: tour de declaration reconstruit depuis les trames
                    ActionDiscardTile is_liqi (absent de GameState)
    - round meta  : state.round_idx / honba / kyoutaku

Sequence des pas FTT, identique a l'ordre des requetes GameEnv
(envs/multi_agent.py) pour l'alignement RoPE pas a pas :
    - tour propre  : KONG (ankan/kakan si offert) -> RIICHI (si legal)
                     -> DISCARD ; apres KONG oui ou RIICHI oui, pas de pas
                     supplementaire (defaussee forcee / rinshan)
    - appel        : RON (rule-based, sans pas) -> KONG (daiminkan)
                     -> PONG -> CHOW ; on s'arrete au premier oui
Un pas = observe_and_record (deltas depuis la decision precedente du
siege) + agent.step_seat (cache KV par siege). Fragments = manches :
recorder + caches KV remises a zero a chaque ActionNewRound.

Ecarts documentes :
    - chi : tiles triees par le sniffer -> le token "tuile appelnee" du
      recorder peut differer de l'ordre mjai quand la tuile claimee n'est
      pas la plus basse (impact mineur, rare).
    - les logits du pas RIICHI servent aussi au choix de la tuile riichi
      (_best_riichi_discard) ; en training ce pas n'a pas de tete
      defausse supervisee (choix heuristique, comme cote Suphx).
"""
import os
import sys
import time

# [fix mitm v1] mitmdump -s charge ce fichier comme script autonome : seul
# son dossier est ajoute a sys.path, pas la racine du repo.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np

import mahjong_ai.sniffer_suphx as base
from mahjong_ai.sniffer_suphx import (
    GameState, N_TILES, parse_message, _say, tile_to_34,
    get_discard_mask, get_pong_mask, get_chow_mask, get_kong_mask,
    get_riichi_mask, _normalized, compute_final_action,
    show_all_heads, get_autoplayer,
)
from mahjong_ai.miai.fields import SeatRecorder
from mahjong_ai.miai.model import load_agent_checkpoint

AGENT_PATH = os.environ.get("FTTS_AGENT", "checkpoints\\miai_vrpo2\\agent.pt")
DEVICE = os.environ.get("FTTS_DEVICE", "cpu")


def _softmax(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max()
    e = np.exp(x)
    s = e.sum()
    return (e / s).astype(np.float32) if s > 0 else \
        np.full(len(x), 1.0 / max(len(x), 1), np.float32)


# ═══════════════════════════════════════════════════════════════════════
# BACKEND FTT
# ═══════════════════════════════════════════════════════════════════════

class FTTBackend:
    """Charge le checkpoint miai_v1 et tient le pont GameState -> FTT."""

    def __init__(self, path, device="cpu"):
        if not path:
            raise SystemExit(
                "FTTS_AGENT manquant : exporte le chemin du checkpoint "
                "miai_v1 (ex. checkpoints\\miai_sl\\agent.pt)")
        if not os.path.exists(path):
            raise SystemExit(f"FTTS_AGENT introuvable : {path}")
        cfg, agent, _ = load_agent_checkpoint(path, device=device)
        agent.eval()
        self.cfg = cfg
        self.agent = agent
        self.agent.init_rollout(n_seats=4, device=device)
        self.device = device
        self._reset_round_state()
        _say(f"[FTT] agent charge : {path} "
             f"(d={cfg.d}, layers={cfg.layers}, heads={cfg.heads}, "
             f"window={cfg.window}, device={device})")

    # ------------------------------------------------------------ manche --
    def _reset_round_state(self):
        self.rec = None                  # SeatRecorder du siege courant
        self.rec_seat = None
        self.meld_store = [[] for _ in range(4)]   # dicts {type,tiles,src}
        self.meld_snap = [[] for _ in range(4)]    # [(type, tuple(tiles))]
        self.riichi_turns = [None, None, None, None]

    def on_new_round(self):
        """Frontiere de fragment : caches KV + recorder remis a zero."""
        self.agent.reset_rollout()
        self._reset_round_state()

    # ------------------------------------------------------------- trames --
    def on_frame(self, state, action_name, data):
        """Hooks par trame serveur, APRES state.handle()."""
        seat = data.get("seat") if isinstance(data, dict) else None
        if action_name == "ActionDiscardTile" and seat is not None \
                and data.get("is_liqi") and 0 <= seat < 4:
            hist = state._discard_hist[seat] \
                if hasattr(state, "_discard_hist") else None
            if hist:
                # la defausse riichi (tsumogiri) vient d'etre appended
                self.riichi_turns[seat] = len(hist) - 1
        self._diff_melds(state)

    def _diff_melds(self, state):
        if state.my_seat is None:
            return
        for s in range(4):
            if s == state.my_seat:
                cur = state.melds
            else:
                oi = state.opp_index(s)
                cur = state.opp_melds[oi] if oi is not None else []
            sigs = [(m.get("type"), tuple(m.get("tiles", [])))
                    for m in cur]
            seen = self.meld_snap[s]
            for i, (mtype, tiles) in enumerate(sigs):
                if i < len(seen):
                    if seen[i] != (mtype, tiles) and mtype == "shouminkan":
                        # pon -> shouminkan : pseudo-kakan (tuile ajoutee)
                        added = tiles[-1] if tiles else 0
                        self.meld_store[s].append(
                            {"type": "kakan", "tiles": [int(added)],
                             "src": s})
                else:
                    if mtype == "kan_closed":
                        src = s
                    else:
                        src = state.last_discarder_seat
                        if src is None or not 0 <= src < 4:
                            src = s
                    self.meld_store[s].append(
                        {"type": mtype, "tiles": [int(t) for t in tiles],
                         "src": int(src)})
            self.meld_snap[s] = sigs

    # ---------------------------------------------------- etat -> recorder --
    def _observe_kwargs(self, state):
        hand = np.asarray(state.hand_counts, dtype=np.int64)
        rivers = []
        for s in range(4):
            hist = state._discard_hist[s] \
                if hasattr(state, "_discard_hist") else []
            rivers.append([(int(t), bool(tg)) for t, tg in hist])
        melds = [list(self.meld_store[s]) for s in range(4)]
        return dict(
            hand=hand,
            rivers=rivers,
            melds=melds,
            dora_indicators=list(state.dora_indicators or []),
            riichi_turns=list(self.riichi_turns),
            scores=[float(x) for x in state.scores],
            round_idx=int(getattr(state, "round_idx", 0) or 0),
            honba=int(getattr(state, "honba", 0) or 0),
            kyoutaku=int(getattr(state, "kyoutaku", 0) or 0),
        )

    def _ensure_recorder(self, state):
        if state.my_seat is None:
            return False
        if self.rec is None or self.rec_seat != int(state.my_seat):
            self.rec = SeatRecorder(int(state.my_seat))
            self.rec_seat = int(state.my_seat)
        return True

    def _step(self, state):
        """observe_and_record + step_seat -> (logits_d, logits_c)."""
        if not self._ensure_recorder(state):
            return None, None
        self.rec.observe_and_record(**self._observe_kwargs(state))
        tokens, mask = self.rec.last_step()
        return self.agent.step_seat(int(state.my_seat), tokens, mask)

    # ----------------------------------------------------------- decisions --
    def decide_probs(self, state, phase):
        """Consomme les pas FTT dans l'ordre GameEnv -> dict head_probs
        {discard (34), riichi (2), pong (2), chow (4), kong (2)}."""
        hp = {"discard": _softmax(np.zeros(N_TILES)),
              "riichi": _softmax(np.zeros(2)),
              "pong": _softmax(np.zeros(2)),
              "chow": _softmax(np.zeros(4)),
              "kong": _softmax(np.zeros(2))}
        pending = state.last_pending_tile
        ops = state.last_ops

        if phase == "DISCARD":
            # 1) KONG (ankan / kakan) — premier pas si offert
            kong_mask = get_kong_mask(state, phase, pending, ops)
            if kong_mask[1] > 0.5:
                ld, lc = self._step(state)
                if lc is not None:
                    hp["kong"] = _softmax(lc[:2])
                    m = _normalized(hp["kong"], kong_mask)
                    if m is not None and m[1] > 0.5:
                        return hp          # kan -> fin du tour (rinshan)
            # 2) RIICHI
            riichi_mask = get_riichi_mask(state, phase)
            if riichi_mask[1] > 0.5:
                ld, lc = self._step(state)
                if lc is not None:
                    hp["riichi"] = _softmax(lc[:2])
                    if ld is not None:
                        hp["discard"] = _softmax(ld)   # choix tuile riichi
                    m = _normalized(hp["riichi"], riichi_mask)
                    if m is not None and m[1] > 0.5:
                        return hp          # riichi oui -> defaussee forcee
            # 3) DISCARD
            ld, lc = self._step(state)
            if ld is not None:
                hp["discard"] = _softmax(ld)

        elif phase == "CALL":
            # RON : rule-based sans pas FTT (compute_final_action)
            kong_mask = get_kong_mask(state, phase, pending, ops)
            if kong_mask[1] > 0.5:
                ld, lc = self._step(state)
                if lc is not None:
                    hp["kong"] = _softmax(lc[:2])
                    m = _normalized(hp["kong"], kong_mask)
                    if m is not None and m[1] > 0.5:
                        return hp          # daiminkan
            pong_mask = get_pong_mask(state, phase, pending, ops)
            if pong_mask[1] > 0.5:
                ld, lc = self._step(state)
                if lc is not None:
                    hp["pong"] = _softmax(lc[:2])
                    m = _normalized(hp["pong"], pong_mask)
                    if m is not None and m[1] > 0.5:
                        return hp          # pon
            chow_mask = get_chow_mask(state, phase, pending, ops)
            if chow_mask[1:].sum() > 0:
                ld, lc = self._step(state)
                if lc is not None:
                    hp["chow"] = _softmax(lc[:4])
            # sinon : aucun pas (pass silencieux, comme le collector)

        return hp


# ═══════════════════════════════════════════════════════════════════════
# DECISION
# ═══════════════════════════════════════════════════════════════════════

_FTT = None          # backend global


def decide_ftt(state, flow=None):
    global _FTT
    phase = state.pending_action.get("name") if state.pending_action else None
    state.pending_action = None
    if phase not in ("DISCARD", "CALL"):
        return
    if state.my_seat is None:
        return

    t0 = time.time()
    try:
        head_probs = _FTT.decide_probs(state, phase)
    except Exception as e:
        _say(f"[ERREUR] FTT decide_probs : {e}")
        import traceback
        traceback.print_exc()
        return
    t1 = time.time()

    # [AUTOPLAY] meme contrat que le sniffer Suphx
    auto_action = None
    try:
        auto_action, _auto_prob = compute_final_action(state, head_probs,
                                                       phase)
    except Exception as e:
        _say(f"[AUTO] compute_final_action : {e}")
        import traceback
        traceback.print_exc()
        auto_action = None

    show_all_heads(state, head_probs, phase, inference_tag="[FTT]")
    print(f"  (inference [FTT] : {(t1 - t0) * 1000:.1f} ms)", flush=True)

    # [MIAI] options Mikiri si MIAI_ENABLE=1 (moteur independant)
    if base.miai_render is not None:
        try:
            base.miai_render(state, phase)
        except Exception as e:
            _say(f"[MIAI] render : {e}")

    if auto_action is not None and flow is not None \
            and get_autoplayer is not None:
        try:
            ap = get_autoplayer((base.CHOW_LOWER, base.CHOW_MID,
                                 base.CHOW_UPPER), tile_to_34)
            ap.send(flow, state, auto_action)
        except Exception as e:
            _say(f"[AUTO] send : {e}")
            import traceback
            traceback.print_exc()

    state.last_claimed_tile = None
    state.last_chi_tiles = None
    if phase == "DISCARD":
        state.last_pending_tile = None
        state.last_ops = None


# ═══════════════════════════════════════════════════════════════════════
# ADDON
# ═══════════════════════════════════════════════════════════════════════

_state = None


class SnifferFTTAddon:
    """Meme machine a etats que SnifferAddon, decision FTT."""

    def __init__(self):
        global _state, _FTT
        _state = GameState()
        _FTT = FTTBackend(AGENT_PATH, DEVICE)
        _say("Sniffer FTT demarre, en attente de partie...")
        # [MIAI] moteur Mikiri optionnel
        if base.MIAI_ENABLE and base.miai_warmup is not None:
            base.miai_warmup(_say)
        # [AUTOPLAY] bannieres
        if get_autoplayer is not None:
            get_autoplayer((base.CHOW_LOWER, base.CHOW_MID,
                            base.CHOW_UPPER), tile_to_34)

    def websocket_message(self, flow):
        if flow.websocket is None:
            return
        try:
            msg = flow.websocket.messages[-1]
        except (IndexError, AttributeError):
            return
        # trames du CLIENT : garde anti double-action + apprentissage
        if msg.from_client and not getattr(msg, "injected", False):
            name = base._client_req_name(msg.content)
            if name in base.GAME_INPUT_METHODS and get_autoplayer is not None:
                try:
                    get_autoplayer((base.CHOW_LOWER, base.CHOW_MID,
                                    base.CHOW_UPPER),
                                   tile_to_34).notify_user_action()
                except Exception:
                    pass
            base._learn_capture_client_request(msg)
            return
        if msg.is_text:
            return

        try:
            method, data, action_name = parse_message(msg.content)
        except Exception:
            return
        if method is None or action_name is None or not data:
            return

        try:
            _state.handle(method, data, action_name)
        except Exception as e:
            _say(f"[ERREUR] handle : {e}")
            import traceback
            traceback.print_exc()

        # hooks FTT : riichi turns, melds src, frontiere de manche
        try:
            if action_name == "ActionNewRound":
                _FTT.on_new_round()
            else:
                _FTT.on_frame(_state, action_name, data)
        except Exception as e:
            _say(f"[WARN] FTT on_frame : {e}")

        if _state.pending_action is not None:
            try:
                decide_ftt(_state, flow=flow)
            except Exception as e:
                _say(f"[ERREUR] decide : {e}")
                import traceback
                traceback.print_exc()
                _state.pending_action = None


addons = [SnifferFTTAddon()]
