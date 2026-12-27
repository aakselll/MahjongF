"""
Sniffer Mahjong Soul - compatible avec les 5 modeles SL Suphx + pMCPA.

[FIX 2025-XX] Ajout de _an_gang_add_gang manquante (bug shouminkan qui
laissait la 4eme tuile en main).

[pMCPA] Integration de Parametric Monte-Carlo Policy Adaptation (§3.4) :
    - Au debut de chaque manche : reset sur poids offline + K simulations
      + finetune pondere par R(tau)
    - Pendant la manche : utilise theta_a (policy adaptee) au lieu de theta_o
    - A la manche suivante : reset sur theta_o

Variables d'environnement :
    SL_CHECKPOINT_DIR : dossier contenant discard.pt, riichi.pt, ...
                        (defaut : rl_final)
    SL_ENABLE         : "1" (defaut) ou "0"
    SL_USE_LOOKAHEAD  : "0" (defaut) pour skip le DFS look-ahead
    SNIFFER_TRACE     : "1" (defaut)
    PMCPA_ENABLE      : "1" pour activer pMCPA (defaut : "0")
    PMCPA_K           : nombre de simulations (defaut : 20)
    PMCPA_LR          : learning rate d'adaptation (defaut : 1e-4)
    PMCPA_GRAD_STEPS  : nombre de gradient updates (defaut : 3)
    PMCPA_TIMEOUT     : timeout adaptation en secondes (defaut : 60)

[AUTOPLAY] Injection automatique des actions du modele dans le client
(voir mahjong_ai/autoplayer.py et LISEZMOI-AUTOPLAY.md) :
    AUTOPLAY_ENABLE   : "1" pour jouer automatiquement (defaut : "0")
    AUTOPLAY_LEARN    : "1" journalise tes requetes clientes (apprentissage)
    AUTOPLAY_DELAY_MIN_MS / AUTOPLAY_DELAY_MAX_MS : delai aleatoire avant envoi
    AUTOPLAY_LEARN_FILE / AUTOPLAY_REQ_ID_BASE : reglages fins
"""
import os
import struct
import time
from datetime import datetime

import numpy as np
import torch
from google.protobuf.json_format import MessageToDict
from ms import protocol_pb2 as pb

from mahjong_ai.envs.suphx_features import (
    build_suphx_obs, N_CHANNELS, N_TILES as _N_TILES_SL,
    RED_TYPES as _RED_TYPES,
)
from mahjong_ai.envs.multi_agent import (
    DISCARD, PONG, CHOW, KONG, RIICHI,
    CHOW_PASS, CHOW_LOWER, CHOW_MID, CHOW_UPPER,
)

# [AUTOPLAY] injection des actions dans le client (import protege : les
# tests stubbent mahjong_ai.* et n'ont pas besoin de ce module).
try:
    from mahjong_ai.autoplayer import (
        get_autoplayer, find_offer as _ap_find_offer,
    )
except Exception:
    get_autoplayer = None
    _ap_find_offer = None

N_TILES = 34
HAND_SIZE = 13
INITIAL_WALL_SIZE = 70
COPIES_PER_TILE = 4

# CHECKPOINT_DIR = os.environ.get("SL_CHECKPOINT_DIR", "export/tonpusen_red_run1_ex")
CHECKPOINT_DIR = os.environ.get("SL_CHECKPOINT_DIR", "checkpoints\\rl3_run2\\export1240")
USE_SL = os.environ.get("SL_ENABLE", "1") == "1"
USE_LOOKAHEAD = os.environ.get("SL_USE_LOOKAHEAD", "1") == "1"

# [pMCPA] Config via variables d'environnement
PMCPA_ENABLE = os.environ.get("PMCPA_ENABLE", "1") == "0"
PMCPA_K = int(os.environ.get("PMCPA_K", "100"))
PMCPA_LR = float(os.environ.get("PMCPA_LR", "1e-4"))
PMCPA_GRAD_STEPS = int(os.environ.get("PMCPA_GRAD_STEPS", "3"))
PMCPA_TIMEOUT = float(os.environ.get("PMCPA_TIMEOUT", "1000"))

KEYS = [0x84, 0x5E, 0x4E, 0x42, 0x39, 0xA2, 0x1F, 0x60, 0x1C]

HONOR_MAP = {
    "1z": 27, "2z": 28, "3z": 29, "4z": 30, "5z": 31, "6z": 32, "7z": 33,
    "E": 27, "S": 28, "W": 29, "N": 30,
    "Wh": 31, "Gr": 32, "Rd": 33,
    "P": 31, "F": 32, "C": 33,
}

OP_CHI = 2
OP_PON = 3
OP_KAN = 4
OP_RIICHI = 5
OP_RON = 8

SCORE_BASELINE = 25000.0
TRACE_ALL_ACTIONS = os.environ.get("SNIFFER_TRACE", "1") == "1"


# ═══════════════════════════════════════════════════════════════════════
# CONVERSION DES TUILES
# ═══════════════════════════════════════════════════════════════════════

def tile_to_34(t):
    if t is None:
        return -1
    if isinstance(t, int):
        return t // 4 if t >= 34 else t
    s = str(t).strip()
    if not s:
        return -1
    if len(s) >= 2 and s[-1] in ("m", "p", "s") and s[:-1].isdigit():
        n = int(s[:-1])
        if n == 0:
            n = 5
        if not (1 <= n <= 9):
            return -1
        offset = {"m": 0, "p": 9, "s": 18}[s[-1]]
        return offset + (n - 1)
    if s in HONOR_MAP:
        return HONOR_MAP[s]
    s_up = s.upper()
    for k, v in HONOR_MAP.items():
        if k.upper() == s_up:
            return v
    if s.isdigit():
        n = int(s)
        return n // 4 if n >= 34 else n
    return -1


# [ROUGES] Mahjong Soul envoie les 5 rouges sous la forme "0m" / "0p" / "0s"
_RED_STRS = {"0m": 0, "0p": 1, "0s": 2, "5mr": 0, "5pr": 1, "5sr": 2}

# [ROUGES][COMPTAGE] ids 136 des rouges = 4*t (16 / 52 / 88) — convention
# identique a lib mahjong (is_aka_dora) et a l'env d'entrainement
# (envs/multi_agent.py). Un id 136 situe sur 4*t pour un 5 est un aka ;
# les ids 4*t+1..4*t+3 sont des copies normales.
_AKA_ID = {4: 16, 13: 52, 22: 88}


def tile_red_index(t):
    """0/1/2 si `t` est un 5 rouge (5m/5p/5s), sinon -1."""
    if t is None or isinstance(t, int):
        return -1
    return _RED_STRS.get(str(t).strip().lower(), -1)


def _win_tile_is_red(state, win_tile):
    """[ROUGES][COMPTAGE] La tuile gagnante est-elle elle-meme un 5 rouge ?

    Cas ron : la defausse pendeante est le rouge (last_discard_red).
    Cas tsumo : le rouge pioche est deja marque dans red_hand ; s'il est
    dans mes tuiles, il l'est forcement dans les 14 (pioche incluse).
    """
    if win_tile is None or win_tile not in _RED_TYPES:
        return False
    k = _RED_TYPES.index(win_tile)
    try:
        if bool(state.red_hand[k]):
            return True
    except Exception:
        pass
    return (getattr(state, "last_discard_red", -1) == k
            and state.last_pending_tile == win_tile)


def _raw_tile_of(data):
    """Chaine brute de la tuile d'un message (pour retrouver le rouge)."""
    for key in ("tile", "pai", "tiles"):
        v = data.get(key)
        if isinstance(v, list):
            v = v[0] if v else None
        if isinstance(v, str) and v.strip():
            return v
    return None


def _extract_single_tile(data):
    """Extrait une seule tuile depuis un dict MJAI."""
    for key in ("tile", "pai", "tiles", "consumed"):
        if key not in data:
            continue
        v = data[key]
        if isinstance(v, list):
            for x in v:
                idx = tile_to_34(x)
                if idx >= 0:
                    return idx, key
        else:
            idx = tile_to_34(v)
            if idx >= 0:
                return idx, key
    return -1, None


def disp_hand(hand, red_hand):
    """Main triee ; la copie rouge d'un 5 s'affiche 5mr / 5pr / 5sr."""
    out, shown = [], set()
    for t in sorted(hand):
        k = _RED_TYPES.index(t) if t in _RED_TYPES else -1
        if k >= 0 and red_hand[k] and k not in shown:
            shown.add(k)
            out.append(tile_str(t) + "r")
        else:
            out.append(tile_str(t))
    return " ".join(out)


def disp_tile(state, t):
    """5m -> '5mr' (ou '5mr/5m' si j'ai aussi une copie normale) quand
    j'ai le rouge en main ; l'IA choisit un TYPE de tuile, pas la copie."""
    s = tile_str(t)
    if t in _RED_TYPES and state.red_hand[_RED_TYPES.index(t)]:
        return s + "r" if state.hand.count(t) <= 1 else s + "r/" + s
    return s


def tile_str(idx):
    if idx < 0:
        return "?"
    if idx < 9:   return f"{idx+1}m"
    if idx < 18:  return f"{idx-9+1}p"
    if idx < 27:  return f"{idx-18+1}s"
    return ["Est", "Sud", "Ouest", "Nord", "Blanc", "Vert", "Rouge"][idx - 27]


def decode_payload(data):
    data = bytearray(data)
    for i in range(len(data)):
        u = (23 ^ len(data)) + 5 * i + KEYS[i % len(KEYS)] & 255
        data[i] ^= u
    return bytes(data)


def msg_to_dict(obj):
    for kwargs in (
        {"always_print_fields_with_no_presence": True},
        {"including_default_value_fields": True},
        {},
    ):
        try:
            return MessageToDict(obj, preserving_proto_field_name=True, **kwargs)
        except TypeError:
            continue
    return {}


_req_tracker = {}


def parse_message(content):
    if len(content) < 2:
        return None, None, None
    msg_type = content[0]

    if msg_type == 1:
        wrapper = pb.Wrapper()
        try:
            wrapper.ParseFromString(content[1:])
        except Exception:
            return None, None, None
        method = wrapper.name
        if not method:
            return None, None, None
        name = method.split(".")[-1]
        cls = getattr(pb, name, None)
        if cls is None:
            return method, None, None
        obj = cls()
        try:
            obj.ParseFromString(wrapper.data)
        except Exception:
            return method, None, None

        if name == "ActionPrototype":
            action_name = getattr(obj, "name", None)
            action_data = getattr(obj, "data", None)
            if not action_name or not action_data:
                return method, None, action_name
            action_cls = getattr(pb, action_name, None)
            if action_cls is None:
                return method, None, action_name
            try:
                act = action_cls()
                act.ParseFromString(decode_payload(action_data))
                return method, msg_to_dict(act), action_name
            except Exception:
                return method, None, action_name
        else:
            try:
                return method, msg_to_dict(obj), None
            except Exception:
                return method, None, None

    elif msg_type == 2:
        if len(content) < 3:
            return None, None, None
        req_id = struct.unpack("<H", content[1:3])[0]
        wrapper = pb.Wrapper()
        try:
            wrapper.ParseFromString(content[3:])
        except Exception:
            return None, None, None
        method = wrapper.name
        if method:
            _req_tracker[req_id] = method
        return method, None, None

    elif msg_type == 3:
        if len(content) < 3:
            return None, None, None
        req_id = struct.unpack("<H", content[1:3])[0]
        return _req_tracker.pop(req_id, None), None, None

    return None, None, None


# ═══════════════════════════════════════════════════════════════════════
# FURITEN : helpers
# ═══════════════════════════════════════════════════════════════════════

_SHANTEN = None


def _is_agari(counts):
    """True si `counts` (14 tuiles equivalentes) est une main complete :
    standard + chiitoitsu + KOKUSHI (la lib `mahjong` les gere par defaut).
    [FIX FURITEN] update_furiten utilisait shanten_of() qui a
    use_kokushi=False : un kokushi n'etait jamais detecte comme attente."""
    global _SHANTEN
    try:
        if _SHANTEN is None:
            from mahjong.shanten import Shanten
            _SHANTEN = Shanten()
        return _SHANTEN.calculate_shanten([int(x) for x in counts]) == -1
    except Exception:
        from mahjong_ai.envs.tiles import shanten_of
        return shanten_of([int(x) for x in counts]) == -1


# ═══════════════════════════════════════════════════════════════════════
# ETAT DE JEU
# ═══════════════════════════════════════════════════════════════════════

class GameState:
    def __init__(self):
        self._pmcpa_pending_adapt = False
        self.reset()

    def reset(self):
        self.my_seat = None
        self.hand = []
        self.hand_counts = np.zeros(N_TILES, dtype=np.int32)
        self.melds = []
        self.discards = [[], [], [], []]
        self.opp_melds = [[], [], []]
        self.opp_hand_sizes = [13, 13, 13]
        self.own_riichi = False
        self.opp_riichi = [False, False, False]
        self.dora_indicators = []
        self.wall_remaining = INITIAL_WALL_SIZE
        self.pending_action = None
        self.last_claimed_tile = None
        self.last_chi_tiles = None
        self.last_pending_tile = None
        self.last_ops = None
        # [FIX FURITEN] trois sources, `furiten` = leur OU :
        #   furiten_perm   : une attente est dans MA riviere (sutehai),
        #                    tuiles prises par un adversaire comprises
        #   furiten_temp   : ron manque -> jusqu'a MA prochaine defausse
        #   furiten_riichi : ron manque en riichi -> jusqu'a fin de manche
        self.furiten = False
        self.furiten_perm = False
        self.furiten_temp = False
        self.furiten_riichi = False
        self._river_all = [[] for _ in range(4)]   # defausses COMPLETES
        self._ron_watch = None                     # tuile gagnante a resoudre
        self._clear_reds()
        self.last_discarder_seat = None
        self.last_discarded_tile = None
        self.round_wind_idx = 0
        self.dealer_seat = 0
        self.honba = 0
        self.kyoutaku = 0

        self.round_idx = 0
        self.game_format = os.environ.get("SUPHX_GAME_FORMAT", "tonpuu")
        if self.game_format not in ("hanchan", "tonpuu"):
            raise ValueError(
                "SUPHX_GAME_FORMAT doit valoir 'hanchan' ou 'tonpuu'"
            )
        self.scores = [0.0, 0.0, 0.0, 0.0]
        # [AGARI] sticks de riichi sur la table (mis a jour a chaque NewRound)
        self.liqibang = 0
        self._score_baseline = None
        self._initial_wall_size = INITIAL_WALL_SIZE
        self._safe_after_riichi = [np.zeros(N_TILES, dtype=np.float32) for _ in range(4)]
        self._discard_hist = [[] for _ in range(4)]
        self._last_draw_per_seat = [None, None, None, None]
        self._any_call = False
        self._last_discarder = None
        self._has_drawn_since_call = True  # True au debut de manche


    # ------------------------------------------------------------------ #
    # [ROUGES] suivi des 3 rouges (0m, 0p, 0s)
    # ------------------------------------------------------------------ #
    def _clear_reds(self):
        self.red_hand = np.zeros(3, dtype=bool)                 # MA main
        self.red_river = [np.zeros(3, dtype=bool) for _ in range(4)]
        self.red_meld = [np.zeros(3, dtype=bool) for _ in range(4)]
        self.red_indicator = np.zeros(3, dtype=bool)
        self.last_discard_red = -1

    def _set_indicators(self, raw_list):
        """Met a jour les indicateurs de dora (et leur eventuel rouge)."""
        inds = []
        for x in raw_list:
            t = tile_to_34(x)
            if t >= 0:
                inds.append(t)
            k = tile_red_index(x)
            if k >= 0:
                self.red_indicator[k] = True
        if inds:
            self.dora_indicators = inds

    def _red_into_meld(self, seat, k):
        for s in range(4):
            self.red_river[s][k] = False
        self.red_meld[seat][k] = True
        if seat == self.my_seat:
            self.red_hand[k] = False

    def red_state(self):
        hand = [np.zeros(3, dtype=bool) for _ in range(4)]
        if self.my_seat is not None:
            hand[self.my_seat] = self.red_hand.copy()
        pending = -1
        t = self.last_pending_tile
        k = self.last_discard_red
        if (t is not None and 0 <= k < 3 and _RED_TYPES[k] == t):
            pending = k
        return {'hand': hand, 'meld': [m.copy() for m in self.red_meld],
                'river': [r.copy() for r in self.red_river],
                'indicator': self.red_indicator.copy(),
                'pending': pending}

    def update_counts(self):
        self.hand_counts = np.zeros(N_TILES, dtype=np.int32)
        for t in self.hand:
            if 0 <= t < N_TILES:
                self.hand_counts[t] += 1

    def opp_index(self, seat):
        if self.my_seat is None:
            return None
        idx = (seat - self.my_seat - 1) % 4
        return idx if 0 <= idx < 3 else None

    def riichi_of(self, real_seat):
        if real_seat == self.my_seat:
            return self.own_riichi
        idx = self.opp_index(real_seat)
        if idx is None:
            return False
        return self.opp_riichi[idx]

    def _update_opp_hand_sizes(self):
        for i in range(3):
            removed = 0
            for m in self.opp_melds[i]:
                t = m["type"] if isinstance(m, dict) else None
                if t in ("chi", "pon", "kan_open"):
                    removed += 3
                elif t in ("kan_closed", "shouminkan"):
                    removed += 4
                else:
                    removed += 3
            self.opp_hand_sizes[i] = max(0, HAND_SIZE - removed)

    def _tenpai_counts(self):
        """Compte 34 de MA main (13 tuiles equivalentes hors pioche) :
        main + melds, un kan compte pour 3."""
        counts = np.zeros(34, dtype=np.int32)
        for t in self.hand:
            if 0 <= t < 34:
                counts[t] += 1
        for m in self.melds:
            for t in m["tiles"]:
                counts[t] += 1
        for m in self.melds:
            if m["type"] in ("kan_closed", "shouminkan", "kan_open"):
                counts[m["tiles"][0]] -= 1
        return counts

    def my_waits(self):
        """Tuiles qui completent ma main de 13 (standard, chiitoi, kokushi)."""
        counts = self._tenpai_counts()
        if int(counts.sum()) >= 14:
            return []
        waits = []
        for t in range(34):
            if counts[t] >= 4:
                continue
            trial = counts.copy()
            trial[t] += 1
            if _is_agari(trial):
                waits.append(t)
        return waits

    def update_furiten(self):
        """Furiten = permanent (sutehai) OU temporaire OU riichi.

        Permanent : calcule sur 13 tuiles ; a 14 tuiles (apres pioche) il
        vaut False, comme dans l'env d'entrainement (_is_furiten). Les
        furiten temporaire / riichi, eux, persistent a 14 tuiles.
        [FIX FURITEN] La riviere utilisee est `_river_all` : une tuile
        defaussee puis prise par un adversaire (chi/pon/kan) compte encore."""
        if self.my_seat is None:
            self.furiten = self.furiten_perm = False
            return
        perm = False
        try:
            counts = self._tenpai_counts()
            if int(counts.sum()) < 14:
                for t in set(self._river_all[self.my_seat]):
                    if 0 <= t < 34:
                        trial = counts.copy()
                        trial[t] += 1
                        if _is_agari(trial):
                            perm = True
                            break
        except Exception:
            perm = False
        self.furiten_perm = perm
        self.furiten = bool(perm or self.furiten_temp or self.furiten_riichi)

    def _arm_ron_watch(self, tile):
        """Un adversaire vient de defausser (ou d'ajouter en kakan) `tile`.
        Si j'aurais pu faire ron (attente, pas deja furiten, yaku), je
        note la tuile : le message SUIVANT dira si j'ai pris le ron
        (ActionHule) ou passe (la partie continue)."""
        self._ron_watch = None
        if self.my_seat is None or self.furiten:
            return
        try:
            if tile in self.my_waits() and (
                    self.own_riichi or has_yaku(self, tile)):
                self._ron_watch = tile
        except Exception as e:
            _say(f"[WARN] arm_ron_watch: {e}")

    def _resolve_ron_watch(self, action_name):
        if self._ron_watch is None:
            return
        if action_name in ("ActionDealTile", "ActionChiPengGang",
                           "ActionAnGangAddGang"):
            tile = self._ron_watch
            self._ron_watch = None
            self.furiten_temp = True
            if self.own_riichi:
                self.furiten_riichi = True
            _say(f"[FURITEN] ron manque sur {tile_str(tile)} -> "
                 f"{'riichi (jusqu a la fin de la manche)' if self.own_riichi else 'temporaire (jusqu a ta defausse)'}")
        else:
            # ActionHule / ActionNoTile / ActionLiuJu / ActionNewRound :
            # la manche s'arrete, rien a marquer.
            self._ron_watch = None

    def _force_kong_coherence(self):
        for t in range(N_TILES):
            if self.hand_counts[t] >= 4:
                for m in self.melds:
                    if m["type"] == "kan_closed" and m["tiles"][0] == t:
                        removed = 0
                        while t in self.hand and removed < 4:
                            self.hand.remove(t)
                            removed += 1
                        _say(f"[FIX] Corrige doublon kan {tile_str(t)} "
                             f"({removed} tuiles retirees)")
                        self.update_counts()
                        break

    def handle(self, method, data, action_name):
        if action_name is None or not isinstance(data, dict):
            return
        seat = data.get("seat")

        # [FIX FURITEN] resout le ron potentiel de l'action precedente
        self._resolve_ron_watch(action_name)

        if TRACE_ALL_ACTIONS and action_name and action_name.startswith("Action"):
            keys = list(data.keys())[:12]
            _say(f"[TRACE] {action_name} keys={keys}")

        if (self.my_seat is None
                and action_name == "ActionDealTile"
                and "operation" in data
                and seat is not None):
            self.my_seat = seat
            _say(f"Vous etes le joueur {seat + 1}")

        # [pMCPA] Reset sur poids offline AVANT la nouvelle manche
        if action_name == "ActionNewRound":
            if _pmcpa is not None:
                _pmcpa.reset()
            self._new_round(data)
        elif action_name == "ActionDealTile":
            self._deal(data)
            if seat == self.my_seat:
                _say(f"[DBG-DEAL] hand={sorted(self.hand)} "
                     f"melds={[m['type'] for m in self.melds]}")

            # [pMCPA] Lance l'adaptation des qu'on connait my_seat
            # (au premier DealTile avec operation).
            if (getattr(self, "_pmcpa_pending_adapt", False)
                    and self.my_seat is not None
                    and _pmcpa is not None):
                self._pmcpa_pending_adapt = False
                try:
                    _say(f"[pMCPA] Lancement adaptation "
                         f"(main: {len(self.hand)} tuiles, "
                         f"seat={self.my_seat})")
                    _pmcpa.adapt_from_sniffer_state(self)
                except Exception as e:
                    _say(f"[pMCPA] Erreur lancement : {e}")
                    import traceback
                    traceback.print_exc()

            
            if seat == self.my_seat:
                _say(f"[DBG-DEAL] hand={sorted(self.hand)} "
                     f"melds={[m['type'] for m in self.melds]}")
        elif action_name == "ActionDiscardTile":
            self._discard(data)
        elif action_name == "ActionChiPengGang":
            self._call(data)
        elif action_name == "ActionAnGangAddGang":
            self._an_gang_add_gang(data)
        elif action_name == "ActionLiqi":
            self._riichi(data)

        # [ROUGES/DORA] un kan revele un nouvel indicateur : Mahjong Soul
        # renvoie la liste complete dans `doras` (jamais relue avant).
        if action_name != "ActionNewRound" and data.get("doras"):
            self._set_indicators(data["doras"])

        self._update_opp_hand_sizes()
        self._force_kong_coherence()
        self.update_furiten()

        # [pMCPA] Lance l'adaptation apres avoir recu la main initiale
        # (13 tuiles pour les non-dealers, 14 pour le dealer apres pioche)
        # [pMCPA] Marque qu'on veut lancer l'adaptation des que my_seat
        # sera connu (au premier DealTile avec operation).
        if (action_name == "ActionNewRound" and len(self.hand) >= 13
                and _pmcpa is not None):
            self._pmcpa_pending_adapt = True

        if action_name == "ActionNewRound" and len(self.hand) >= 14:
            if self.my_seat is None:
                self.my_seat = 0
                _say(f"Vous etes le joueur 1 (dealer, {len(self.hand)} tuiles)")
            self.last_pending_tile = None
            # [AUTOPLAY] on garde les offres serveur (zimo/liqi/kan) pour
            # l'injection automatique ; l'affichage ne les utilise pas.
            self.last_ops = data.get("operation", {}) or {}
            self.pending_action = {"name": "DISCARD"}
            return

        if (action_name == "ActionDealTile"
                and "operation" in data
                and seat == self.my_seat):
            self.last_pending_tile = None
            # [AUTOPLAY] offres serveur gardees (zimo/liqi/kan) pour l'auto-play
            self.last_ops = data.get("operation", {}) or {}
            self.pending_action = {"name": "DISCARD"}
            return

        if (action_name == "ActionChiPengGang"
                and seat == self.my_seat
                and "operation" in data):
            self.last_pending_tile = None
            # [AUTOPLAY] offres serveur gardees (kakan/liqi apres appel)
            self.last_ops = data.get("operation", {}) or {}
            self.pending_action = {"name": "DISCARD"}
            return

        if (action_name == "ActionDiscardTile" and seat != self.my_seat):
            self.last_pending_tile = tile_to_34(data.get("tile"))
            self.last_ops = data.get("operation", {})
            self.pending_action = {"name": "CALL", "discard_seat": seat}
            return

    def _new_round(self, data):
        self.melds = []
        self.discards = [[], [], [], []]
        self.opp_melds = [[], [], []]
        self.opp_hand_sizes = [13, 13, 13]
        self.own_riichi = False
        self.opp_riichi = [False, False, False]
        self.hand = []
        self.pending_action = None
        self.last_claimed_tile = None
        self.last_chi_tiles = None
        self.last_pending_tile = None
        self.last_ops = None
        self.furiten = False
        self.furiten_perm = False
        self.furiten_temp = False
        self.furiten_riichi = False
        self._river_all = [[] for _ in range(4)]
        self._ron_watch = None
        self._clear_reds()
        self.last_discarder_seat = None
        self.last_discarded_tile = None
        self.wall_remaining = INITIAL_WALL_SIZE
        self._initial_wall_size = INITIAL_WALL_SIZE
        self._safe_after_riichi = [np.zeros(N_TILES, dtype=np.float32) for _ in range(4)]
        self._discard_hist = [[] for _ in range(4)]
        self._last_draw_per_seat = [None, None, None, None]
        self._any_call = False
        self._last_discarder = None
        self._pmcpa_pending_adapt = False

        self.round_wind_idx = int(data.get("chang", 0) or 0)
        self.dealer_seat = int(data.get("ju", 0) or 0)
        self.honba = int(data.get("ben", 0) or 0)
        # [AGARI] sticks de riichi sur la table au debut du tour (les sticks
        # declares APRES — dont le notre — sont ajoutes dans rule_based_agari)
        self.liqibang = int(data.get("liqibang", 0) or 0)

        raw_scores = data.get("scores")
        if isinstance(raw_scores, list) and len(raw_scores) == 4:
            if self._score_baseline is None:
                self._score_baseline = [float(s) for s in raw_scores]
            self.scores = [
                (float(raw_scores[p]) - self._score_baseline[p]) / 1000.0
                for p in range(4)
            ]

        if getattr(self, "_round_seen", False):
            self.round_idx += 1
        self._round_seen = True

        if data.get("doras"):
            self._set_indicators(data["doras"])
        if data.get("tiles"):
            raw = data["tiles"]
            self.hand = [t for t in (tile_to_34(x) for x in raw) if t >= 0]
            for x in raw:
                k = tile_red_index(x)
                if k >= 0:
                    self.red_hand[k] = True
            self.update_counts()
            hand_display = disp_hand(self.hand, self.red_hand)
            _say(f"Main initiale ({len(self.hand)} tuiles) : {hand_display}")
        if "left_tile_count" in data:
            self.wall_remaining = data["left_tile_count"]
            self._initial_wall_size = max(self.wall_remaining, 1)

    def _deal(self, data):
        seat = data.get("seat")
        tile = data.get("tile")
        if "left_tile_count" in data:
            self.wall_remaining = data["left_tile_count"]
        if seat is None or tile is None:
            return
        idx = tile_to_34(tile)
        if idx < 0:
            return
        self._last_draw_per_seat[seat] = idx
        if seat == self.my_seat:
            k = tile_red_index(tile)
            if k >= 0:
                self.red_hand[k] = True
            self.hand.append(idx)
            self.update_counts()
            # [FIX KAN-TIMING] On vient de piocher -> kan a nouveau autorise
            self._has_drawn_since_call = True

    def _discard(self, data):
        seat = data.get("seat")
        tile = data.get("tile")
        if seat is None or tile is None:
            return
        idx = tile_to_34(tile)
        if idx < 0:
            return

        tsumogiri = (self._last_draw_per_seat[seat] == idx)
        self._last_draw_per_seat[seat] = None

        k_red = tile_red_index(tile)
        self.last_discard_red = k_red
        if k_red >= 0:
            if seat == self.my_seat:
                self.red_hand[k_red] = False
            if 0 <= seat < 4:
                self.red_river[seat][k_red] = True

        if seat == self.my_seat and idx in self.hand:
            self.hand.remove(idx)
            self.update_counts()
        if 0 <= seat < len(self.discards):
            self.discards[seat].append(idx)

        self._discard_hist[seat].append((idx, bool(tsumogiri)))
        self._river_all[seat].append(idx)
        self._last_discarder = seat
        for other in range(4):
            if other == seat:
                continue
            if self.riichi_of(other):
                self._safe_after_riichi[other][idx] = 1.0

        self.last_discarder_seat = seat
        self.last_discarded_tile = idx
        if data.get("is_liqi"):
            if seat == self.my_seat:
                self.own_riichi = True
            else:
                oi = self.opp_index(seat)
                if oi is not None:
                    self.opp_riichi[oi] = True

        # [FIX FURITEN] ma defausse met fin au furiten temporaire (pas au
        # furiten riichi) ; la defausse d'un adversaire est un ron potentiel.
        if seat == self.my_seat:
            self.furiten_temp = False
            self._ron_watch = None
        else:
            self._arm_ron_watch(idx)

    def _call(self, data):
        seat = data.get("seat")
        raw = data.get("tiles", [])
        if seat is None or not raw:
            return

        meld = [t for t in (tile_to_34(x) for x in raw) if t >= 0]
        if not meld:
            return

        ms = sorted(meld)

        if len(meld) == 3 and ms[0] == ms[1] == ms[2]:
            meld_type = "pon"
        elif len(meld) == 3 and ms[1] == ms[0] + 1 and ms[2] == ms[1] + 1:
            meld_type = "chi"
        elif len(meld) == 4 and ms[0] == ms[1] == ms[2] == ms[3]:
            if seat == self.my_seat and self.hand_counts[ms[0]] >= 4:
                meld_type = "kan_closed"
                _say(f"[INFO] Ankan detecte via ChiPengGang "
                     f"({tile_str(ms[0])})")
            else:
                meld_type = "kan_open"
        else:
            meld_type = "unknown"

        if meld_type in ("pon", "chi", "kan_open"):
            if (self.last_discarder_seat is not None
                    and self.last_discarded_tile is not None):
                d = self.discards[self.last_discarder_seat]
                if self.last_discarded_tile in d:
                    d.remove(self.last_discarded_tile)

        self._any_call = True
        self._last_draw_per_seat[seat] = None

        # [ROUGES] le rouge de la tuile appelee (riviere -> meld) ou venant
        # de la main (consume) entre dans le meld
        if 0 <= seat < 4:
            for x in raw:
                k = tile_red_index(x)
                if k >= 0:
                    self._red_into_meld(seat, k)

        if seat == self.my_seat:
            self.melds.append({"type": meld_type, "tiles": ms})
            self.last_chi_tiles = ms if meld_type == "chi" else None

            if meld_type == "kan_closed":
                n_to_remove = 4
            else:
                n_to_remove = len(meld) - 1

            removed = 0
            for m_tile in list(meld):
                if removed >= n_to_remove:
                    break
                if m_tile in self.hand:
                    self.hand.remove(m_tile)
                    removed += 1

            if meld_type == "kan_closed":
                self.last_claimed_tile = None
            else:
                remaining = list(meld)
                for m_tile in list(remaining):
                    if m_tile in self.hand:
                        remaining.remove(m_tile)
                self.last_claimed_tile = remaining[-1] if remaining else meld[-1]

            self.update_counts()
            # [FIX KAN-TIMING] On vient d'appeler -> kan interdit jusqu'a
            # la prochaine pioche. Un kan (open/closed) compte aussi comme
            # un "appel" : la tuile rinshan qui suit remettra le flag a True.
            self._has_drawn_since_call = False
            _say(f"[INFO] Meld {meld_type} : "
                 f"{[tile_str(t) for t in ms]} ({removed} retires)")
        else:
            oi = self.opp_index(seat)
            if oi is not None:
                self.opp_melds[oi].append({"type": meld_type, "tiles": ms})

    def _an_gang_add_gang(self, data):
        """Ankan et shouminkan robustes."""
        seat = data.get("seat")
        gang_type = data.get("type")

        idx, src = _extract_single_tile(data)
        if seat is None or idx < 0:
            _say(f"[WARN] AnGangAddGang sans seat ou tuile: {data}")
            return

        _say(f"[DBG-KAN-RAW] seat={seat} type={gang_type!r} "
             f"src={src!r} idx={idx}({tile_str(idx)}) "
             f"hand_count={self.hand_counts[idx]}")

        if gang_type is None:
            gt = ""
        else:
            try:
                gt = str(int(gang_type)).lower()
            except (ValueError, TypeError):
                gt = str(gang_type).strip().lower()

        is_ankan = False
        is_shouminkan = False

        if gt in ("kan", "ankan", "closed", "closed_kan"):
            is_ankan = True
        elif gt in ("add_gang", "kakan", "shouminkan",
                    "added", "added_kan"):
            is_shouminkan = True
        elif gt in ("1", "2"):
            has_pon = any(m["type"] == "pon" and m["tiles"][0] == idx
                          for m in self.melds)
            if has_pon and self.hand_counts[idx] >= 1:
                is_shouminkan = True
            elif self.hand_counts[idx] >= 4:
                is_ankan = True
            else:
                is_ankan = True
        else:
            has_pon = any(m["type"] == "pon" and m["tiles"][0] == idx
                          for m in self.melds)
            if has_pon and self.hand_counts[idx] >= 1:
                is_shouminkan = True
                _say(f"[FIX] Type inconnu ({gang_type!r}) + pon existant "
                     f"-> SHouminkan {tile_str(idx)}")
            elif self.hand_counts[idx] >= 4:
                is_ankan = True
                _say(f"[FIX] Type inconnu ({gang_type!r}) + 4 en main "
                     f"-> ankan {tile_str(idx)}")
            else:
                _say(f"[WARN] AnGangAddGang type inconnu ({gang_type!r}) "
                     f"et etat ambigu (hand_count={self.hand_counts[idx]})")
                return

        _say(f"[DBG-KAN] seat={seat} type={gang_type!r} tile={tile_str(idx)} "
             f"-> ankan={is_ankan} shouminkan={is_shouminkan}")

        self._any_call = True

        # [ROUGES] ankan : 4 copies d'un 5 => le rouge y est ; kakan : la
        # tuile ajoutee est rouge si le message le dit (sinon, pour moi, si
        # ma derniere copie en main etait le rouge).
        # [FIX COMPTAGE] reset de last_discard_red sinon une valeur stale
        # (defausse/kakan rouge precedente) ferait compter un aka fantome
        # sur un chankan de 5 NORMAL via _win_tile_is_red.
        k_five = {t: i for i, t in enumerate(_RED_TYPES)}.get(idx, -1)
        if 0 <= seat < 4 and k_five >= 0:
            k_raw = tile_red_index(_raw_tile_of(data))
            if is_ankan:
                self._red_into_meld(seat, k_five)
                self.last_discard_red = -1     # un ankan n'est pas defaussable
            elif is_shouminkan:
                if k_raw == k_five:
                    self._red_into_meld(seat, k_five)
                elif (seat == self.my_seat and self.red_hand[k_five]
                        and self.hand.count(idx) <= 1):
                    self._red_into_meld(seat, k_five)
                if k_raw == k_five or self.red_meld[seat][k_five]:
                    self.last_discard_red = k_five   # chankan possible
                else:
                    self.last_discard_red = -1

        if seat == self.my_seat:
            if is_ankan:
                removed = 0
                for _ in range(4):
                    if idx in self.hand:
                        self.hand.remove(idx)
                        removed += 1
                if removed < 4:
                    _say(f"[WARN] Ankan: seulement {removed}/4 tuiles "
                         f"trouvees en main, etat desynchronise ?")
                existing_kan = any(
                    m["type"] == "kan_closed" and m["tiles"][0] == idx
                    for m in self.melds)
                if not existing_kan:
                    self.melds.append({"type": "kan_closed",
                                        "tiles": [idx] * 4})
                    _say(f"[INFO] Ankan : {tile_str(idx)}")
                else:
                    _say(f"[INFO] Ankan deja existant pour {tile_str(idx)}, "
                         f"skip meld add")

            elif is_shouminkan:
                if idx in self.hand:
                    self.hand.remove(idx)
                    _say(f"[DBG] retrait {tile_str(idx)} de la main "
                         f"(reste {self.hand.count(idx)} copies)")
                else:
                    _say(f"[WARN] Shouminkan: {tile_str(idx)} pas en main "
                         f"(hand_count={self.hand_counts[idx]})")
                found = False
                for m in self.melds:
                    if m["type"] == "pon" and m["tiles"][0] == idx:
                        m["type"] = "shouminkan"
                        m["tiles"].append(idx)
                        found = True
                        break
                if found:
                    _say(f"[INFO] Shouminkan : {tile_str(idx)}")
                else:
                    _say(f"[WARN] Shouminkan sans pon existant pour "
                          f"{tile_str(idx)}")

            self._last_draw_per_seat[seat] = None
            self.update_counts()
            # [FIX KAN-TIMING] Un kan consomme la pioche courante (on va
            # piocher en rinshan). Jusqu'a cette rinshan -> pas d'autre kan.
            self._has_drawn_since_call = False
            _say(f"[DBG-KAN-AFTER] hand_size={len(self.hand)} "
                 f"melds={[m['type'] for m in self.melds]}")

        else:
            oi = self.opp_index(seat)
            if oi is None:
                return
            if is_ankan:
                self.opp_melds[oi].append(
                    {"type": "kan_closed", "tiles": [idx] * 4})
            elif is_shouminkan:
                for m in self.opp_melds[oi]:
                    if m["type"] == "pon" and m["tiles"][0] == idx:
                        m["type"] = "shouminkan"
                        m["tiles"].append(idx)
                        break
                # [FIX FURITEN] chankan possible : passer = ron manque
                self._arm_ron_watch(idx)

    def _riichi(self, data):
        seat = data.get("seat")
        if seat is None:
            return
        if seat == self.my_seat:
            self.own_riichi = True
        else:
            oi = self.opp_index(seat)
            if oi is not None:
                self.opp_riichi[oi] = True


# ═══════════════════════════════════════════════════════════════════════
# OBSERVATION
# ═══════════════════════════════════════════════════════════════════════

def _build_hands_list(state):
    hands = [np.zeros(N_TILES, dtype=np.int32) for _ in range(4)]
    if state.my_seat is not None:
        hands[state.my_seat] = state.hand_counts.copy()
    return hands


def _build_melds_list(state):
    melds = [[] for _ in range(4)]
    if state.my_seat is not None:
        melds[state.my_seat] = state.melds
    for i in range(3):
        real_seat = ((state.my_seat or 0) + 1 + i) % 4
        melds[real_seat] = state.opp_melds[i]
    return melds


def _build_discards_list(state):
    discards = [np.zeros(N_TILES, dtype=np.int32) for _ in range(4)]
    for p in range(4):
        for t in state.discards[p]:
            if 0 <= t < N_TILES:
                discards[p][t] += 1
    return discards


def _build_discard_hist(state):
    return state._discard_hist


def _build_riichi_flags(state):
    flags = [False] * 4
    if state.my_seat is not None:
        flags[state.my_seat] = state.own_riichi
    for i in range(3):
        real_seat = ((state.my_seat or 0) + 1 + i) % 4
        flags[real_seat] = state.opp_riichi[i]
    return flags


def build_observation(state):
    if state.my_seat is None:
        return np.zeros((N_CHANNELS, N_TILES), dtype=np.float32)

    round_id = (state.round_idx % 4) + 1
    normal_round_count = 4 if state.game_format == "tonpuu" else 8
    rounds_remaining = max(
        normal_round_count - (state.round_idx + 1), 0
    )
    is_last_normal_round = (
        state.round_idx == normal_round_count - 1
    )
    is_extension = state.round_idx >= normal_round_count
    extension_index = max(
        0, state.round_idx - normal_round_count + 1
    )

    return build_suphx_obs(
        hands=_build_hands_list(state),
        melds=_build_melds_list(state),
        discards=_build_discards_list(state),
        discard_hist=_build_discard_hist(state),
        riichi_flags=_build_riichi_flags(state),
        furiten_flag=state.furiten,
        dora_indicators=state.dora_indicators,
        wall_remaining=state.wall_remaining,
        scores=list(state.scores),
        dealer_seat=state.dealer_seat,
        round_wind=state.round_wind_idx,
        round_id=round_id,
        honba=state.honba,
        kyoutaku=state.kyoutaku,
        seat=state.my_seat,
        pending_claim_tile=state.last_pending_tile,
        compute_lookahead_flag=USE_LOOKAHEAD,
        # [SUPPRIME] game_format=state.game_format,
        is_last_normal_round=is_last_normal_round,
        is_extension=is_extension,
        extension_index=extension_index,
        normal_round_count=normal_round_count,
        # [SUPPRIME] round_progress=state.round_idx + 1,
        rounds_remaining=rounds_remaining,
        red_state=state.red_state(),
    )

# ═══════════════════════════════════════════════════════════════════════
# CHARGEMENT DES MODELES
# ═══════════════════════════════════════════════════════════════════════

_sl = None
_pmcpa = None   # [pMCPA] instance partagee

HEAD_NAMES = ['discard', 'riichi', 'chow', 'pong', 'kong']

ACTION_TYPE_TO_HEAD = {
    DISCARD: 'discard',
    RIICHI:  'riichi',
    CHOW:    'chow',
    PONG:    'pong',
    KONG:    'kong',
}


def load_sl_models():
    global _sl, _pmcpa
    if _sl is not None:
        return _sl
    if not USE_SL:
        return None

    try:
        from mahjong_ai.agents.suphx_cnn import (
            build_model, IN_CHANNELS_ORACLE, ORACLE_DIM, adapt_in_channels,
        )

        models = {}
        for head in HEAD_NAMES:
            path = os.path.join(CHECKPOINT_DIR, f'{head}.pt')
            if not os.path.isfile(path):
                print(f"[sniffer] Fichier manquant : {path}", flush=True)
                return None

            print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                  f"Chargement {head} : {path}...", flush=True)
            t0 = time.time()
            ck = torch.load(path, map_location='cpu', weights_only=False)

            if 'policy' in ck:
                print(f"[sniffer] {head} : format RL detecte", flush=True)
                cfg = ck.get('config', {})
                policy_state = ck['policy']
                input_weight = policy_state.get('trunk.input_conv.weight')
                channels = cfg.get('channels')
                if channels is None and input_weight is not None:
                    channels = input_weight.shape[0]
                channels = int(channels or 256)

                block_indices = [
                    int(k.split('.')[2])
                    for k in policy_state
                    if k.startswith('trunk.blocks.') and
                    len(k.split('.')) > 2 and k.split('.')[2].isdigit()
                ]
                n_blocks = cfg.get('n_blocks')
                if n_blocks is None:
                    n_blocks = max(block_indices) + 1 if block_indices else 16

                # [plan C v6.1] detection du checkpoint 284 canaux (canal
                # danger) : config in_channels OU largeur reelle du poids.
                # 283 (RL oracle) reste le defaut historique ; 268/272/279
                # passent par adapt_in_channels comme avant.
                ck_width = (int(input_weight.shape[1])
                            if input_weight is not None else 0)
                cfg_in = int(cfg.get('in_channels', 0) or 0)
                in_channels = IN_CHANNELS_ORACLE
                if IN_CHANNELS_ORACLE + 1 in (cfg_in, ck_width):
                    in_channels = IN_CHANNELS_ORACLE + 1
                    print(f"[sniffer] {head} : checkpoint plan C detecte "
                          f"({in_channels} canaux = 279 + 4 plans + 1 "
                          f"danger)", flush=True)

                model = build_model(
                    head,
                    use_oracle=True,
                    channels=channels,
                    n_blocks=int(n_blocks),
                    binary_hidden=int(cfg.get('binary_hidden', 256)),
                    in_channels=in_channels,
                )
                my_state = model.state_dict()
                for k, v in policy_state.items():
                    if k not in my_state:
                        continue
                    if my_state[k].shape == v.shape:
                        my_state[k].copy_(v)
                    elif k == 'trunk.input_conv.weight':
                        # [ROUGES] ancien ckpt 272 canaux -> 283 : poids nuls
                        # pour les 11 canaux rouges, oracle remis a sa place
                        my_state[k].copy_(
                            adapt_in_channels(v, my_state[k].shape[1]))
                model.load_state_dict(my_state)
                val_acc = ck.get('val_acc', None)
                val_str = f"{val_acc:.4f}" if val_acc is not None else "RL"
            elif 'model_state_dict' in ck:
                cfg = ck.get('config', {})
                model = build_model(
                    head,
                    channels=cfg.get('channels', 256),
                    n_blocks=cfg.get('n_blocks', 16),
                    binary_hidden=cfg.get('binary_hidden', 256),
                    # [ROUGES] toujours N_CHANNELS : un ancien checkpoint a
                    # 268 canaux est adapte au chargement (poids rouges = 0)
                    in_channels=N_CHANNELS,
                )
                model.load_state_dict(ck['model_state_dict'])
                val_acc = ck.get('val_acc', None)
                val_str = f"{val_acc:.4f}" if val_acc is not None else "?"
            else:
                print(f"[sniffer] {head} : format inconnu "
                      f"({list(ck.keys())})", flush=True)
                return None

            model.eval()
            models[head] = model
            dt = time.time() - t0
            print(f"[sniffer] {head} charge en {dt:.2f}s "
                  f"(val_acc={val_str})", flush=True)

        _sl = models

        # [pMCPA] Instancie l'adaptateur si active
        if PMCPA_ENABLE:
            try:
                from mahjong_ai.agents.pmcpa import PMCPA

                head_sizes = {
                    DISCARD: 34, PONG: 2, CHOW: 4,
                    KONG: 2, RIICHI: 2,
                }
                _pmcpa = PMCPA(
                    models=models,
                    head_sizes=head_sizes,
                    device='cpu',
                    k=PMCPA_K,
                    lr=PMCPA_LR,
                    grad_steps=PMCPA_GRAD_STEPS,
                    timeout_s=PMCPA_TIMEOUT,
                    verbose=True,
                )
                print(f"[sniffer] pMCPA active (K={PMCPA_K}, "
                      f"lr={PMCPA_LR}, steps={PMCPA_GRAD_STEPS}, "
                      f"timeout={PMCPA_TIMEOUT}s)", flush=True)
            except Exception as e:
                print(f"[sniffer] pMCPA non disponible : {e}", flush=True)
                import traceback
                traceback.print_exc()
                _pmcpa = None

        return models
    except Exception as e:
        print(f"[ERREUR] Chargement SL/RL : {e}", flush=True)
        import traceback
        traceback.print_exc()
        return None


# [fix v6.1b] ORACLE_DIM doit exister au niveau MODULE : run_all_heads et
# _sniffer_danger_row l'utilisent comme global, mais l'import v6.1 etait
# local a load_sl_models() -> NameError au premier checkpoint 283/284.
try:
    from mahjong_ai.agents.suphx_cnn import ORACLE_DIM
except Exception:
    ORACLE_DIM = 4


def _sniffer_danger_row(obs):
    """[plan C v6.1] Canal danger (34,) pour un modele discard 284.

    p = sigmoid(tete danger(tronc SL(obs 279))) via DANGER_HEAD_PATH.
    Sans DANGER_HEAD_PATH : canal a ZERO (un avertissement unique) — la
    policy tourne alors sans defense, comme un checkpoint 284 dont le
    5e canal serait muet. Le predictor est construit une seule fois sur un
    shim du modele 284 : ses 5 colonnes d'entree supplementaires reoivent
    des entrees nulles, donc le tronc 284 calcule EXACTEMENT les memes
    features que le tronc SL (colonnes publiques figees au SL — verifie
    par la sonde [1] max|diff|=0 — et BatchNorm en mode eval)."""
    global _danger_predictor, _danger_setup_done
    if not _danger_setup_done:
        _danger_setup_done = True
        path = os.environ.get('DANGER_HEAD_PATH', 'D:\\MahjongF\\checkpoints\\danger_head_unified\\danger_head.pt')
        if not path:
            print('[sniffer] checkpoint plan C 284 sans DANGER_HEAD_PATH : '
                  'canal danger a ZERO (policy deployee sans defense). '
                  'Exporter DANGER_HEAD_PATH=checkpoints\\danger_head_unified\\danger_head.pt',
                  flush=True)
        else:
            try:
                from mahjong_ai.rl2_oracle.collector import (
                    DangerPredictor, TrunkZeroPad,
                )
                discard = _sl.get('discard') if _sl else None
                if discard is None:
                    raise RuntimeError('modele discard non charge')
                _danger_predictor = DangerPredictor(
                    path, TrunkZeroPad(discard, ORACLE_DIM + 1), device='cpu')
            except Exception as e:
                print(f'[sniffer] tete danger inutilisable ({path}) : {e}',
                      flush=True)
                _danger_predictor = None
    if _danger_predictor is None:
        return np.zeros(obs.shape[1], dtype=np.float32)
    p = _danger_predictor.probs(np.asarray(obs, dtype=np.float32))
    return p[0].cpu().numpy().astype(np.float32)


_danger_predictor = None
_danger_setup_done = False


def run_all_heads(models, obs):
    """Forward 5 tetes.

    [FIX] Detecte la taille d'input attendue par chaque modele :
        - SL standard      : in_channels = N_CHANNELS (pas d'oracle)
        - RL avec oracle   : in_channels = N_CHANNELS + ORACLE_DIM (283)
        - RL plan C [v6.1] : in_channels = 284 -> 4 plans a zero + 1 canal
          danger compose par la tete (DANGER_HEAD_PATH, sinon zeros)
    """
    results = {}
    with torch.no_grad():
        for head in HEAD_NAMES:
            model = models[head]

            # Detecte in_channels attendu depuis le premier conv
            expected_c = None
            for name, p in model.named_parameters():
                if name.endswith('input_conv.weight'):
                    expected_c = p.shape[1]
                    break
            if expected_c is None:
                raise RuntimeError(f"input_conv introuvable dans {head}")

            actual_c = obs.shape[0]
            if expected_c == actual_c:
                obs_input = obs
            elif expected_c == actual_c + ORACLE_DIM:
                # Modele avec oracle -> ajoute 4 canaux de zeros
                oracle_zeros = np.zeros((ORACLE_DIM, obs.shape[1]), dtype=obs.dtype)
                obs_input = np.concatenate([obs, oracle_zeros], axis=0)
            elif expected_c == actual_c + ORACLE_DIM + 1:
                # [plan C v6.1] 284 canaux : 4 plans zeros + canal danger
                danger_row = _sniffer_danger_row(obs)
                danger_row = danger_row.reshape(1, obs.shape[1]).astype(obs.dtype)
                extra = np.concatenate(
                    [np.zeros((ORACLE_DIM, obs.shape[1]), dtype=obs.dtype),
                     danger_row], axis=0)
                obs_input = np.concatenate([obs, extra], axis=0)
            else:
                raise RuntimeError(
                    f"Channel mismatch {head}: modele attend {expected_c}, "
                    f"obs a {actual_c}. Verifie N_CHANNELS et IN_CHANNELS_ORACLE."
                )

            obs_t = torch.as_tensor(obs_input, dtype=torch.float32).unsqueeze(0)
            logits = model(obs_t)[0]
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            results[head] = probs
    return results

# ═══════════════════════════════════════════════════════════════════════
# MASQUES
# ═══════════════════════════════════════════════════════════════════════

def get_discard_mask(state):
    mask = (state.hand_counts > 0).astype(np.float32)
    if state.last_claimed_tile is not None:
        mask[state.last_claimed_tile] = 0.0
    if state.last_chi_tiles is not None:
        a, b, c = sorted(state.last_chi_tiles)
        forbidden = {a, b, c}
        if a < 27:
            suit_start = (a // 9) * 9
            suit_end = suit_start + 8
            if a - 1 >= suit_start:
                forbidden.add(a - 1)
            if c + 1 <= suit_end:
                forbidden.add(c + 1)
        for t in forbidden:
            if 0 <= t < N_TILES:
                mask[t] = 0.0
    if not mask.any():
        mask = (state.hand_counts > 0).astype(np.float32)
    return mask


def get_pong_mask(state, phase, pending_tile, ops):
    if phase != "CALL" or state.own_riichi:
        return np.array([1.0, 0.0], dtype=np.float32)
    if pending_tile is None or pending_tile < 0 or pending_tile >= N_TILES:
        return np.array([1.0, 0.0], dtype=np.float32)
    if state.hand_counts[pending_tile] >= 2:
        return np.array([1.0, 1.0], dtype=np.float32)
    return np.array([1.0, 0.0], dtype=np.float32)


def get_chow_mask(state, phase, pending_tile, ops):
    mask = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    if phase != "CALL" or state.own_riichi:
        return mask
    if pending_tile is None or pending_tile < 0 or pending_tile >= 27:
        return mask
    if state.my_seat is None or state.last_discarder_seat is None:
        return mask
    if state.last_discarder_seat != (state.my_seat - 1) % 4:
        return mask
    col = pending_tile % 9
    h = state.hand_counts
    if col >= 2 and h[pending_tile - 2] >= 1 and h[pending_tile - 1] >= 1:
        mask[CHOW_LOWER] = 1.0
    if 1 <= col <= 7 and h[pending_tile - 1] >= 1 and h[pending_tile + 1] >= 1:
        mask[CHOW_MID] = 1.0
    if col <= 6 and h[pending_tile + 1] >= 1 and h[pending_tile + 2] >= 1:
        mask[CHOW_UPPER] = 1.0
    return mask


def _offered_ankan_tiles(ops):
    if not isinstance(ops, dict):
        return []
    operation_list = ops.get("operationList") or ops.get("operation_list") or []
    tiles = []
    for offer in operation_list:
        if not isinstance(offer, dict):
            continue
        try:
            is_ankan_offer = int(offer.get("type", -1)) == 4
        except (TypeError, ValueError):
            continue
        if not is_ankan_offer:
            continue
        for combination in offer.get("combination") or []:
            if not isinstance(combination, str) or "|" in combination:
                continue
            tile = tile_to_34(combination)
            if 0 <= tile < N_TILES and tile not in tiles:
                tiles.append(tile)
    return tiles


def _riichi_ankan_tiles(state, ops):
    """[FIX RIICHI-ANKAN] Kan fermes offerts pendant riichi.

    Le serveur (Mahjong Soul / Tenhou) n'offre l'ankan en riichi QUE si les
    attentes ne changent pas -> on fait confiance a l'offre. L'ancien filtre
    `tile == tuile_piochee` rejetait le cas des 4 copies DEJA en main au
    moment du riichi (kan sur une tuile non piochee) -> kan juges illegaux.
    """
    if state.my_seat is None:
        return []
    return [
        tile for tile in _offered_ankan_tiles(ops)
        if 0 <= tile < N_TILES and state.hand_counts[tile] == 4
    ]


def get_kong_mask(state, phase, pending_tile, ops):
    # [FIX KAN-TIMING] Pas de kan tant qu'on n'a pas pioche depuis notre
    # dernier appel (chii/pon/kan). Regle Majsoul/Tenhou : un kan exige
    # une pioche depuis le dernier meld. La tuile rinshan apres un kan
    # remet le drapeau a True -> double kan reste possible.
    if not getattr(state, "_has_drawn_since_call", True):
        return np.array([1.0, 0.0], dtype=np.float32)

    if state.own_riichi:
        can_ankan = phase == "DISCARD" and bool(
            _riichi_ankan_tiles(state, ops))
        return np.array([1.0, float(can_ankan)], dtype=np.float32)

    if phase == "DISCARD":
        for t in range(N_TILES):
            if state.hand_counts[t] >= 4:
                return np.array([1.0, 1.0], dtype=np.float32)
        for m in state.melds:
            if isinstance(m, dict) and m.get("type") == "pon":
                t = m["tiles"][0]
                if 0 <= t < N_TILES and state.hand_counts[t] >= 1:
                    return np.array([1.0, 1.0], dtype=np.float32)
        return np.array([1.0, 0.0], dtype=np.float32)
    if phase == "CALL":
        if pending_tile is not None and 0 <= pending_tile < N_TILES:
            if state.hand_counts[pending_tile] >= 3:
                return np.array([1.0, 1.0], dtype=np.float32)
        return np.array([1.0, 0.0], dtype=np.float32)
    return np.array([1.0, 0.0], dtype=np.float32)

def get_riichi_mask(state, phase):
    if phase != "DISCARD" or state.own_riichi:
        return np.array([1.0, 0.0], dtype=np.float32)
    for m in state.melds:
        if m["type"] != "kan_closed":
            return np.array([1.0, 0.0], dtype=np.float32)
    if state.wall_remaining < 4:
        return np.array([1.0, 0.0], dtype=np.float32)
    if len(state.hand) < 14:
        return np.array([1.0, 0.0], dtype=np.float32)
    try:
        from mahjong.shanten import Shanten
        _shanten = Shanten()
        counts = np.zeros(34, dtype=np.int32)
        for t in state.hand:
            counts[t] += 1
        for m in state.melds:
            for t in m["tiles"]:
                counts[t] += 1
        for m in state.melds:
            if m["type"] in ("kan_closed", "shouminkan", "kan_open"):
                counts[m["tiles"][0]] -= 1
        for t in range(34):
            if counts[t] > 0:
                trial = counts.copy()
                trial[t] -= 1
                if _shanten.calculate_shanten(trial.tolist()) == 0:
                    return np.array([1.0, 1.0], dtype=np.float32)
    except Exception:
        return np.array([1.0, 0.0], dtype=np.float32)
    return np.array([1.0, 0.0], dtype=np.float32)


def _build_hand_136(state, win_tile, hand=None):
    """[AGARI] Construit la representation 136 pour HandCalculator.

    Renvoie (tiles136, melds136, win136) ou (None, None, None) si un
    meld a un type inconnu. hand : main cachee SANS win_tile (ajoute ici).

    [ROUGES][FIX COMPTAGE] L'id aka (4*t = 16/52/88) n'est attribue a une
    copie de 5 que si le rouge est REELLEMENT dans mes tuiles (meld via
    red_meld, main cachee ou tuile gagnante via red_hand / tuile pendante
    rouge). Avant : la 1ere copie de chaque 5 recuperait systematiquement
    l'id aka -> aka fantome des qu'un 5 (normal) etait en main. A l'inverse
    le comptage ignorait les vrais rouges (has_aka_dora desactive par
    defaut dans mahjong 2.0.0) : cf. test_counting_fix.py.
    """
    from mahjong.meld import Meld

    hand_tiles = list(state.hand) if hand is None else list(hand)

    aka_meld, aka_hand = set(), set()
    try:
        seat = state.my_seat
        rm = getattr(state, "red_meld", None)
        rh = getattr(state, "red_hand", None)
        for k, t in enumerate(_RED_TYPES):
            if rm is not None and seat is not None and bool(rm[seat][k]):
                aka_meld.add(t)      # le rouge est pose dans un de mes melds
            elif rh is not None and k < len(rh) and bool(rh[k]):
                aka_hand.add(t)      # le rouge est dans mes 14 tuiles
        if win_tile in aka_hand or _win_tile_is_red(state, win_tile):
            aka_hand.add(win_tile)   # ron/tsumo directement sur le rouge
    except Exception:
        pass

    used = {}
    used_aka = {}

    def mk(t, allow_aka=False):
        """Prochain id 136 libre pour le type t. Si allow_aka et l'id aka
        (4*t) n'est pas deja pris, la premiere copie le recupere ; sinon
        on SAUTE l'id aka pour ne pas compter un aka fantome."""
        c = used.get(t, 0)
        used[t] = c + 1
        ident = t * 4 + c
        if ident == _AKA_ID.get(t):
            if allow_aka and not used_aka.get(t, False):
                used_aka[t] = True
            else:
                ident = t * 4 + used[t]
                used[t] += 1
        return ident

    tiles136 = []
    melds136 = []
    for m in state.melds:
        ts = [mk(t, allow_aka=(t in aka_meld)) for t in m["tiles"]]
        tiles136 += ts
        mt = m["type"]
        if mt == "chi":
            melds136.append(Meld(meld_type=Meld.CHI, tiles=ts, opened=True))
        elif mt == "pon":
            melds136.append(Meld(meld_type=Meld.PON, tiles=ts, opened=True))
        elif mt in ("kan_open", "shouminkan"):
            melds136.append(Meld(meld_type=Meld.KAN, tiles=ts, opened=True))
        elif mt == "kan_closed":
            melds136.append(Meld(meld_type=Meld.KAN, tiles=ts, opened=False))
        else:
            return None, None, None
    tiles136 += [mk(t, allow_aka=(t in aka_hand)) for t in hand_tiles]
    if win_tile is not None:
        # le rouge dans les 14 tuiles peut etre la tuile gagnante elle-meme
        # (tsumo du rouge pioche / ron sur le rouge defausse) : si l'id aka
        # n'a pas deja ete attribue a une copie de la main, la gagnante
        # l'obtient.
        win136 = mk(win_tile, allow_aka=(win_tile in aka_hand
                                         or win_tile in aka_meld))
    else:
        win136 = None
    tiles136.append(win136)
    return tiles136, melds136, win136


def _dora_indicators_136(state):
    """[COMPTAGE] Indicateurs de dora en ids 136 pour HandCalculator.

    state.dora_indicators est une liste 34-idx ; la conversion t*4 suffit
    (le successeur dora ne depend que du type ; un id aka 16/52/88 donne
    le meme successeur qu'un id normal — verifie en mahjong 2.0.0).
    """
    return [int(t) * 4
            for t in (getattr(state, "dora_indicators", None) or [])
            if t is not None and 0 <= t < 34]


def has_yaku(state, win_tile, hand=None, is_tsumo=False):
    """Yaku present pour un gain sur win_tile.

    hand : liste 34-idx de la main cachee SANS win_tile (has_yaku l'ajoute
    lui-meme) ; par defaut state.hand. is_tsumo=True pour un gain sur
    pioche : le menzen tsumo compte alors comme yaku si la main est
    fermee (ankan/daiminkan geres via les melds).

    [FIX COMPTAGE] has_aka_dora=True explicite : dans mahjong==2.0.0
    (req.txt) ce flag vaut False PAR DEFAUT, les red fives de la main ne
    comptaient donc jamais (1 han par rouge manquant). Les indicateurs de
    dora sont passes aussi (le nombre de dora n'influe pas sur la presence
    d'un yaku, mais on garde le meme moteur que get_win_value).
    """
    try:
        from mahjong.hand_calculating.hand import HandCalculator
        from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules

        tiles136, melds, win136 = _build_hand_136(state, win_tile, hand)
        if tiles136 is None:
            return False

        winds = [27, 28, 29, 30]
        seat_wind = winds[(state.my_seat - state.dealer_seat) % 4]
        round_wind = winds[state.round_wind_idx % 4]

        config = HandConfig(
            is_tsumo=bool(is_tsumo),
            is_riichi=bool(state.own_riichi),
            # [FIX AGARI-DERNIERE-TUILE] houtei = ron sur la derniere
            # DEFAUSSE ; sur une pioche c'est HAITEI. Avant :
            # is_houtei=(wall==0) etait passe meme pour un tsumo -> la lib
            # rejetait ('houtei_with_tsumo_not_allowed') -> aucun yaku ->
            # tsumo refuse systematiquement sur la derniere tuile du mur.
            is_houtei=(state.wall_remaining == 0 and not is_tsumo),
            is_haitei=(state.wall_remaining == 0 and bool(is_tsumo)),
            player_wind=seat_wind,
            round_wind=round_wind,
            options=OptionalRules(has_open_tanyao=True,
                                  has_double_yakuman=True,
                                  has_aka_dora=True),
        )
        res = HandCalculator().estimate_hand_value(
            tiles136, win136, melds=melds,
            dora_indicators=_dora_indicators_136(state) or None,
            config=config)
        if res.error is not None:
            return False
        return bool(res.han and res.han > 0) or bool(res.yaku)
    except Exception as e:
        print(f"[WARN] has_yaku: {e}", flush=True)
        return False


def get_win_value(state, win_tile, is_tsumo, hand=None):
    """[AGARI][LITTERATURE] Valeur complete d'un gain (han/fu/yakus/points).

    Moteur identique a has_yaku mais renvoie les POINTS calcules par
    HandCalculator au lieu de les jeter. Sert au N2 de agari_decision
    (journalisation + dominance) et a l'affichage. None si la lib est
    absente ou la main invalide.

    [FIX COMPTAGE] has_aka_dora=True explicite (defaut False dans
    mahjong 2.0.0 -> les red fives de la main ne comptaient pas) et
    indicateurs de dora passes (les dora/kan-dora ne comptaient pas non
    plus) : la valeur journalisee / affichee et la regle N3
    (rule_based_agari, sorties de dernier en all-last) utilisent enfin le
    total reel. Le champ `doras` = han total moins le han des yakus.
    """
    try:
        from mahjong.hand_calculating.hand import HandCalculator
        from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules

        if win_tile is None:
            return None
        tiles136, melds, win136 = _build_hand_136(state, win_tile, hand)
        if tiles136 is None:
            return None

        winds = [27, 28, 29, 30]
        seat_wind = winds[(state.my_seat - state.dealer_seat) % 4]
        round_wind = winds[state.round_wind_idx % 4]

        config = HandConfig(
            is_tsumo=bool(is_tsumo),
            is_riichi=bool(state.own_riichi),
            # [FIX AGARI-DERNIERE-TUILE] houtei = ron sur la derniere
            # DEFAUSSE ; sur une pioche c'est HAITEI. Avant :
            # is_houtei=(wall==0) etait passe meme pour un tsumo -> la lib
            # rejetait ('houtei_with_tsumo_not_allowed') -> aucun yaku ->
            # tsumo refuse systematiquement sur la derniere tuile du mur.
            is_houtei=(state.wall_remaining == 0 and not is_tsumo),
            is_haitei=(state.wall_remaining == 0 and bool(is_tsumo)),
            player_wind=seat_wind,
            round_wind=round_wind,
            options=OptionalRules(has_open_tanyao=True,
                                  has_double_yakuman=True,
                                  has_aka_dora=True),
        )
        res = HandCalculator().estimate_hand_value(
            tiles136, win136, melds=melds,
            dora_indicators=_dora_indicators_136(state) or None,
            config=config)
        if res.error is not None:
            return None
        cost = res.cost if isinstance(res.cost, dict) else \
            {"main": getattr(res.cost, "main", 0),
             "additional": getattr(res.cost, "additional", 0),
             "total": getattr(res.cost, "total", 0)}
        han = int(res.han) if res.han else 0
        # [FIX COMPTAGE] mahjong 2.0.0 liste Dora / Aka Dora / Ura Dora
        # comme entrees de res.yaku (han_open / han_closed) : le han des
        # dora = han total moins le han des vrais yakus.
        is_open = any(getattr(m, "opened", False) for m in (melds or []))

        def _item_han(item):
            ho = int(getattr(item, "han_open", 0) or 0)
            if is_open and ho:
                return ho
            return int(getattr(item, "han_closed", 0) or 0)

        yaku_items = list(res.yaku or [])
        real_yaku_han = sum(_item_han(y) for y in yaku_items if getattr(
            y, "name", "") not in ("Dora", "Ura Dora", "Aka Dora"))
        return {
            "han": han,
            "fu": int(res.fu) if res.fu else 0,
            "yaku": [getattr(y, "name", "?") for y in yaku_items],
            # dora + aka dora (red fives) ; ura dora jamais connu en cours
            # de manche (revele seulement a la declaration) -> 0 ici
            "doras": max(0, han - real_yaku_han),
            # ron : main = montant paye par le discarder ;
            # tsumo : main = paiement du dealer, additional = paiement enfant
            "main": int(cost.get("main", 0) or 0),
            "additional": int(cost.get("additional", 0) or 0),
            "total": int(cost.get("total", 0) or 0),
            "is_tsumo": bool(is_tsumo),
        }
    except Exception as e:
        print(f"[WARN] get_win_value: {e}", flush=True)
        return None


def _points_from_hanfu(fu, han, is_dealer, is_tsumo):
    """[AGARI] Formule standard des points (caps mangan/haneman/baiman/
    sanbaiman/yakuman). Utilisee pour la victoire maximale theorique
    (ura dora best-case) de rule_based_agari.
    """
    if han >= 13:
        base = 8000
    elif han >= 11:
        base = 6000
    elif han >= 8:
        base = 4000
    elif han >= 6:
        base = 3000
    elif han >= 5:
        base = 2000
    else:
        base = min(int(fu) * 2 ** (2 + han), 2000)
    if not is_tsumo:
        pts = base * 6 if is_dealer else base * 4
        return -(-pts // 100) * 100          # arrondi sup 100
    if is_dealer:
        each = -(-base * 2 // 100) * 100
        return each * 3
    dealer_pay = -(-base * 2 // 100) * 100
    child_pay = -(-base // 100) * 100
    return dealer_pay + 2 * child_pay


def get_ron_mask(state, phase, pending_tile, ops):
    if phase != "CALL" or state.my_seat is None:
        return np.array([1.0, 0.0], dtype=np.float32)
    if pending_tile is None or pending_tile < 0 or pending_tile >= N_TILES:
        return np.array([1.0, 0.0], dtype=np.float32)
    if state.furiten:
        return np.array([1.0, 0.0], dtype=np.float32)
    try:
        from mahjong.shanten import Shanten
        _shanten = Shanten()
        counts = np.zeros(34, dtype=np.int32)
        for t in state.hand:
            counts[t] += 1
        for m in state.melds:
            for t in m["tiles"]:
                counts[t] += 1
        for m in state.melds:
            if m["type"] in ("kan_closed", "shouminkan", "kan_open"):
                counts[m["tiles"][0]] -= 1
        if int(counts.sum()) >= 14:
            return np.array([1.0, 0.0], dtype=np.float32)
        river = getattr(state, "_river_all", None)
        river = river[state.my_seat] if river else state.discards[state.my_seat]
        for t in set(river):
            if 0 <= t < N_TILES:
                trial = counts.copy()
                trial[t] += 1
                if _shanten.calculate_shanten(trial.tolist()) == -1:
                    return np.array([1.0, 0.0], dtype=np.float32)
        trial = counts.copy()
        trial[pending_tile] += 1
        if _shanten.calculate_shanten(trial.tolist()) == -1:
            if has_yaku(state, pending_tile):
                return np.array([1.0, 1.0], dtype=np.float32)
            return np.array([1.0, 0.0], dtype=np.float32)
    except Exception as e:
        print(f"[WARN] get_ron_mask: {e}", flush=True)
    return np.array([1.0, 0.0], dtype=np.float32)


# ═══════════════════════════════════════════════════════════════════════
# RECOMMANDATION
# ═══════════════════════════════════════════════════════════════════════

def hand_is_closed(state):
    """[TSUMO] Main fermee ? Aucun meld ouvert (pon/chi/daiminkan/kakan).
    Seul l'ankan (kan_closed) preserve la fermeture."""
    for m in state.melds:
        if m.get("type") != "kan_closed":
            return False
    return True


def get_tsumo_mask(state, phase):
    """[TSUMO] Arbre de decision miroir de get_ron_mask, pour le gain sur
    pioche (zimo). Differences vs ron :
      - furiten NON applicable : le tsumo reste valide meme en furiten ;
      - le menzen tsumo compte comme yaku pour une main fermee.

    Etapes :
      1. phase DISCARD uniquement (tour propre : apres pioche ou au deal,
         ce qui couvre aussi le Tenhou du dealer) et siege connu ;
      2. porte legale serveur : offre type 8 (OP_ZIMO) dans last_ops ;
      3. main a 14 tuiles incluant la pioche (protection anti-desync) ;
      4. shanten(counts) == -1 : main complete avec la tuile piochee
         (rejette une offre stale/mal parse) ;
      5. yaku verifie avec is_tsumo=True sur la main SANS la tuile
         piochee (has_yaku re-ajoute win_tile lui-meme) ;
      6. si la lib mahjong est absente ou l'analyse impossible, repli sur
         l'offre serveur seule (comportement anterieur).
    """
    no = np.array([1.0, 0.0], dtype=np.float32)
    yes = np.array([1.0, 1.0], dtype=np.float32)
    if phase != "DISCARD" or state.my_seat is None:
        return no

    # porte legale : le serveur doit offrir le zimo (type 8)
    offer_ok = False
    if _ap_find_offer is not None:
        offer, _ = _ap_find_offer(state, 8)   # 8 = OP_ZIMO
        if offer is None:
            return no
        offer_ok = True

    try:
        from mahjong.shanten import Shanten
        _sh = Shanten()
        counts = np.zeros(34, dtype=np.int32)
        for t in state.hand:
            counts[t] += 1
        # les melds participent a la main ; un kan compte pour 1 tuile de
        # moins (4 tuiles posees pour un set de 3) — cf. get_ron_mask
        for m in state.melds:
            for t in m["tiles"]:
                counts[t] += 1
        for m in state.melds:
            if m["type"] in ("kan_closed", "shouminkan", "kan_open"):
                counts[m["tiles"][0]] -= 1
        if int(counts.sum()) != 14:
            # etat mal syncrone : on retombe sur l'offre seule
            return yes if offer_ok else no
        if _sh.calculate_shanten(counts.tolist()) != -1:
            return no   # offre stale : la main n'est pas complete
        drawn = None
        try:
            drawn = state._last_draw_per_seat[state.my_seat]
        except Exception:
            drawn = None
        if drawn is not None and 0 <= drawn < N_TILES:
            hand_no_draw = list(state.hand)
            hand_no_draw.remove(int(drawn))
            if not has_yaku(state, drawn, hand=hand_no_draw, is_tsumo=True):
                return no   # main complete mais sans yaku
        # drawn inconnu : offre + main complete suffisent (cf. docstring)
    except Exception as e:
        print(f"[WARN] get_tsumo_mask: {e}", flush=True)
        return yes if offer_ok else no

    return yes


# ═══════════════════════════════════════════════════════════════════════
# DECISION AGARI (ron/tsumo) — derivee de la litterature
#
#   Suphx (Ni et al. 2020, arXiv:2003.13590, §2.1 "winning model") :
#     modele a base de regles distinct des 5 modeles appris — declarer
#     toujours, SAUF dernier tour si la victoire laisse quand meme dernier.
#   Mortal (Equim-chan, libriichi agent_helper.rs rule_based_agari L226-325) :
#     "agari guard" par regles au-dessus de la politique apprise — declarer
#     si pas all-last / dealer / pas dernier ; en all-last dernier au score,
#     declarer seulement si la victoire MAXIMALE THEORIQUE (ura dora
#     best-case si riichi) evite la derniere place ou permet le 西入.
#   akochan : evalue le gain par espérance de points ; le refus de gain
#     n'apparait que dans ces memes situations de fin de partie.
# ═══════════════════════════════════════════════════════════════════════

def _fmt_win_value(value):
    """[AGARI] Ligne de synthese han/fu/points pour l'affichage.

    [FIX COMPTAGE] affiche aussi le nombre de dora (aka dora des red
    fives comprises) quand il n'est pas nul."""
    if not value:
        return ""
    try:
        s = f"{value['han']}han{value['fu']}fu {value['total']} pts"
        if value.get("doras"):
            s += f" [{value['doras']} dora]"
        if value.get("is_tsumo") and value.get("main"):
            s += f" ({value['main']}+{value['additional']}x2)"
        return s
    except Exception:
        return ""


def rule_based_agari(state, value, win_tile, is_ron):
    """[AGARI][N3] Regle de declaration (Mortal rule_based_agari adapte,
    branche Suphx all-last incluse). Renvoie True = declarer le gain.

    Preconditions : N1 (legalite) et N2 (valeur) deja passes par l'appelant.
    Approximations vs Mortal : ura dora borne sup (1 han par indicateur,
    cap yakuman) au lieu de l'enumeration best-case ; sticks de riichi des
    rivaux du tour courant non comptes (seulement ceux du NewRound + le
    notre) ; 西入/30000 garde (mort sur Majsoul mais fidele a Mortal/Tenhou).
    """
    # contexte de fin de partie : dernier tour du format
    last_chang = 1 if getattr(state, "game_format", "tonpuu") == "hanchan" \
        else 0
    is_all_last = (getattr(state, "round_wind_idx", 0) == last_chang
                   and getattr(state, "dealer_seat", 0) == 3)
    is_dealer = (getattr(state, "my_seat", 0) == getattr(state,
                                                        "dealer_seat", 0))

    def _abs_scores():
        base = getattr(state, "_score_baseline", None) or [25000.0] * 4
        scores = getattr(state, "scores", None) or [0.0] * 4
        return [float(base[p]) + float(scores[p]) * 1000.0
                for p in range(4)]

    def _rank(scores):
        # rang 0-based (0=1er, 3=dernier) comme Mortal : "rank < 3" =
        # pas dernier [Mortal get_rank / L240, L324]
        me = scores[state.my_seat]
        return sum(1 for p in range(4)
                   if p != state.my_seat and scores[p] > me)

    # (a) pas all-last, ou dealer, ou pas dernier au score -> declarer
    #     [Suphx §2.1 L172 / Mortal L240]
    if not is_all_last or is_dealer or _rank(_abs_scores()) < 3:
        return True

    # all-last, non-dealer, dernier au score : la victoire doit permettre
    # d'echapper a la derniere place pour valoir le coup [Mortal L254-324]
    if value is None:
        # N2 non calculable (lib absente) -> on declare par defaut,
        # comportement anterieur + regle Suphx hors all-last
        return True

    max_total = int(value.get("total", 0) or 0)
    if state.own_riichi and 0 < value.get("han", 0) < 13:
        # victoire maximale theorique : ura dora best-case (borne sup :
        # chaque indicateur peut matcher) [Mortal L255-290]
        n_ura = min(len(getattr(state, "dora_indicators", []) or []), 8)
        max_han = min(value["han"] + n_ura, 13)
        max_total = _points_from_hanfu(value["fu"], max_han, is_dealer,
                                       value.get("is_tsumo", False))

    sticks = (getattr(state, "liqibang", 0) or 0) \
        + (1 if getattr(state, "own_riichi", False) else 0)
    exp = _abs_scores()
    i = state.my_seat
    exp[i] += max_total + sticks * 1000 + state.honba * 300
    if value.get("is_tsumo"):
        for p in range(4):
            if p == i:
                continue
            pay = value.get("main", 0) if p == state.dealer_seat \
                else value.get("additional", 0)
            exp[p] -= pay + state.honba * 100
    else:
        payer = getattr(state, "last_discarder_seat", None)
        if payer is None or payer == i:
            payer = (i + 1) % 4
        exp[payer] -= max_total + state.honba * 300

    # (e1) 西入 / 30000 encore possible apres le gain [Mortal L319]
    if all(s < 30000 for s in exp):
        return True
    # (e2) la meilleure sortie theorique evite la derniere place
    return _rank(exp) < 3


def agari_decision(state, kind, win_tile=None):
    """[AGARI] Arbre de decision ron/tsumo en 3 niveaux, derive de la
    litterature (Suphx §2.1, Mortal rule_based_agari, akochan) :

      N1 legalite  : masques (get_ron_mask / get_tsumo_mask) — verifie par
                     l'appelant AVANT d'appeler cette fonction ;
      N2 valeur    : get_win_value -> han/fu/yakus/points, journalises et
                     affiches ; verifie la dominance (total > 0) ;
      N3 declaration: rule_based_agari -> toujours declarer, sauf all-last
                     dernier-au-score avec victoire max insuffisante.

    Renvoie (action_dict|None, value_dict|None). action_dict=None = refus :
    l'appelant poursuit alors avec les alternatives (kan/pon/chi/discard).
    """
    if win_tile is None:
        if kind == "RON":
            win_tile = getattr(state, "last_pending_tile", None)
        elif state.my_seat is not None:
            win_tile = state._last_draw_per_seat[state.my_seat]
    hand_for_value = None
    if kind == "ZIMO" and win_tile is not None:
        # get_win_value re-ajoute win_tile lui-meme : pour un tsumo la main
        # contient deja la tuile piochee -> on la retire de la copie
        hand_for_value = list(state.hand)
        try:
            hand_for_value.remove(int(win_tile))
        except ValueError:
            hand_for_value = None
    value = get_win_value(state, win_tile, is_tsumo=(kind == "ZIMO"),
                          hand=hand_for_value)
    # N2 : dominance — un gain legal est strictement positif (minima
    # verifies : ron >= 1000 pts, tsumo >= 3 paiements + sticks)
    if value is not None and (value.get("total") or 0) <= 0:
        return None, value
    # N3 : regle de declaration de la litterature
    if not rule_based_agari(state, value, win_tile, is_ron=(kind == "RON")):
        return None, value
    return {"kind": kind, "value": value}, value


def _normalized(probs, mask):
    if mask.sum() <= 0:
        return None
    m = probs * mask
    if m.sum() <= 0:
        return None
    return m / m.sum()


def _uses_red_copy(state, tile34):
    if tile34 not in _RED_TYPES:
        return False
    k = _RED_TYPES.index(tile34)
    normal_copies = int(state.hand_counts[tile34]) - (
        1 if state.red_hand[k] else 0)
    return normal_copies <= 0


def _best_riichi_discard(state, head_probs):
    try:
        from mahjong.shanten import Shanten
        _shanten = Shanten()
        counts = np.zeros(34, dtype=np.int32)
        for t in state.hand:
            counts[t] += 1
        for m in state.melds:
            for t in m["tiles"]:
                counts[t] += 1
        for m in state.melds:
            if m["type"] in ("kan_closed", "shouminkan", "kan_open"):
                counts[m["tiles"][0]] -= 1

        valid_options = []
        for t in range(34):
            if counts[t] > 0:
                trial = counts.copy()
                trial[t] -= 1
                if _shanten.calculate_shanten(trial.tolist()) == 0:
                    valid_options.append(t)

        if not valid_options:
            return None

        riichi_discard_mask = np.zeros(N_TILES, dtype=np.float32)
        for t in valid_options:
            riichi_discard_mask[t] = 1.0

        probs = head_probs["discard"].copy()
        masked = probs * riichi_discard_mask
        if masked.sum() <= 0:
            return int(valid_options[0])
        best = int(np.argmax(masked))
        return best
    except Exception:
        return None


def compute_final_action(state, head_probs, phase):
    """[AUTOPLAY] Action structuree (dict) + proba, meme logique que
    compute_final_recommendation mais exploitable par l'auto-play.

    Les offres serveur (last_ops) servent a verifier la legalite ; la copie
    rouge d'un 5 est gardee si possible (on defausse la copie normale).
    """
    pending = state.last_pending_tile

    if phase == "CALL":
        ron_mask = get_ron_mask(state, phase, pending, state.last_ops)
        if ron_mask[1] > 0.5:
            # [AGARI][N2+N3] valeur + regle de declaration (litterature) :
            # refus possible en all-last dernier-au-score -> on poursuit
            # alors avec les alternatives (kan/pon/chi).
            action, _ = agari_decision(state, "RON", pending)
            if action is not None:
                return action, 1.0

        kan_mask = get_kong_mask(state, phase, pending, state.last_ops)
        m = _normalized(head_probs["kong"], kan_mask)
        if m is not None and m[1] > 0.5:
            return {"kind": "KAN", "kan_kind": "ming",
                    "pending_t34": pending}, float(m[1])

        pon_mask = get_pong_mask(state, phase, pending, state.last_ops)
        m = _normalized(head_probs["pong"], pon_mask)
        if m is not None and m[1] > 0.5:
            return {"kind": "PON", "pending_t34": pending}, float(m[1])

        chi_mask = get_chow_mask(state, phase, pending, state.last_ops)
        m = _normalized(head_probs["chow"], chi_mask)
        if m is not None and chi_mask[1:].sum() > 0:
            best_variant = int(np.argmax(m[1:])) + 1
            if m[best_variant] > 0.5:
                return {"kind": "CHI", "variant": best_variant,
                        "pending_t34": pending}, float(m[best_variant])

        return {"kind": "PASS"}, 1.0

    if phase == "DISCARD":
        # [TSUMO] arbre de decision miroir de get_ron_mask : offre serveur
        # (type 8) + main complete + yaku (menzen tsumo compte pour une
        # main fermee). Furiten non applicable au tsumo.
        tsumo_mask = get_tsumo_mask(state, phase)
        if tsumo_mask[1] > 0.5:
            # [AGARI][N2+N3] meme arbre que le ron ; refus possible en
            # all-last dernier-au-score -> kan/riichi/discard ensuite.
            drawn = state._last_draw_per_seat[state.my_seat] \
                if state.my_seat is not None else None
            action, _ = agari_decision(state, "ZIMO", drawn)
            if action is not None:
                return action, 1.0

        kan_mask = get_kong_mask(state, phase, pending, state.last_ops)
        m = _normalized(head_probs["kong"], kan_mask)
        if m is not None and m[1] > 0.5:
            if state.own_riichi:
                ankan_tiles = _riichi_ankan_tiles(state, state.last_ops)
                if ankan_tiles:
                    return {"kind": "KAN", "kan_kind": "an",
                            "tile34": ankan_tiles[0]}, float(m[1])
            else:
                for t in range(N_TILES):
                    if state.hand_counts[t] >= 4:
                        return {"kind": "KAN", "kan_kind": "an",
                                "tile34": t}, float(m[1])
                for meld in state.melds:
                    if isinstance(meld, dict) and meld.get("type") == "pon":
                        t = meld["tiles"][0]
                        if state.hand_counts[t] >= 1:
                            return {"kind": "KAN", "kan_kind": "kakan",
                                    "tile34": t}, float(m[1])
                # defaut defensif : la premiere combinaison offerte tranchera
                return {"kind": "KAN", "kan_kind": "an",
                        "tile34": None}, float(m[1])

        riichi_mask = get_riichi_mask(state, phase)
        m = _normalized(head_probs["riichi"], riichi_mask)
        if m is not None and m[1] > 0.5:
            tile34 = _best_riichi_discard(state, head_probs)
            return {"kind": "RIICHI", "tile34": tile34,
                    "use_red": _uses_red_copy(state, tile34)}, float(m[1])

        discard_mask = get_discard_mask(state)
        discard_probs = _normalized(head_probs["discard"], discard_mask)
        if discard_probs is not None:
            best_idx = int(np.argmax(discard_probs))
            use_red = _uses_red_copy(state, best_idx)
            moqie = (state._last_draw_per_seat[state.my_seat] == best_idx) \
                if state.my_seat is not None else False
            return {"kind": "DISCARD", "tile34": best_idx,
                    "use_red": use_red, "moqie": moqie}, \
                float(discard_probs[best_idx])

    return None, 0.0


def compute_final_recommendation(state, head_probs, phase):
    """Recommandation affichee, derivee de l'action structuree."""
    action, prob = compute_final_action(state, head_probs, phase)
    if action is None:
        return None
    kind = action["kind"]
    pending = action.get("pending_t34") if isinstance(action, dict) \
        else None
    if pending is None:
        pending = state.last_pending_tile

    if kind == "RON":
        return ("RON", 1.0, _fmt_win_value(action.get("value")))
    if kind == "ZIMO":
        drawn = None
        if state.my_seat is not None:
            drawn = state._last_draw_per_seat[state.my_seat]
        detail = f"tsumo({tile_str(drawn)})" if drawn is not None else ""
        value_detail = _fmt_win_value(action.get("value"))
        if value_detail:
            detail = f"{detail} {value_detail}" if detail else value_detail
        return ("ZIMO", 1.0, detail)
    if kind == "PASS":
        return ("PASSER", 1.0, "")
    if kind == "KAN":
        if phase == "CALL":
            detail = (f"daiminkan({tile_str(pending)})"
                      if pending is not None else "")
        elif action.get("tile34") is not None:
            detail = (f"ankan({tile_str(action['tile34'])})"
                      if action.get("kan_kind") == "an"
                      else f"shouminkan({tile_str(action['tile34'])})")
        else:
            detail = ""
        return ("KAN", prob, detail)
    if kind == "PON":
        detail = f"pon({tile_str(pending)})" if pending is not None else ""
        return ("PON", prob, detail)
    if kind == "CHI":
        labels = {CHOW_LOWER: "lower", CHOW_MID: "mid", CHOW_UPPER: "upper"}
        return ("CHI", prob, f"chi {labels.get(action.get('variant'), '?')}")
    if kind == "RIICHI":
        t34 = action.get("tile34")
        detail = f"-> puis defausser {tile_str(t34)}" if t34 is not None \
            else ""
        return ("RIICHI", prob, detail)
    if kind == "DISCARD":
        return ("DISCARD", prob, disp_tile(state, action["tile34"]))
    return None


# ═══════════════════════════════════════════════════════════════════════
# AFFICHAGE
# ═══════════════════════════════════════════════════════════════════════

def show_all_heads(state, head_probs, phase, inference_tag=""):
    hand_str = disp_hand(state.hand, state.red_hand)
    meld_str = " ".join(
        f"[{' '.join(tile_str(t) for t in m['tiles'])}]" for m in state.melds
    )
    pending = state.last_pending_tile
    ops = state.last_ops

    ts_now = datetime.now().strftime("%H:%M:%S")
    pmcpa_tag = ""
    if _pmcpa is not None:
        if _pmcpa.is_adapted:
            pmcpa_tag = "  [pMCPA adapte]"
        elif _pmcpa._thread and _pmcpa._thread.is_alive():
            pmcpa_tag = "  [pMCPA en cours...]"
        else:
            pmcpa_tag = "  [pMCPA offline]"

    print(flush=True)
    print("=" * 70, flush=True)
    print(f"  [{ts_now}] TON TOUR  (phase: {phase}){pmcpa_tag}", flush=True)
    print(f"  Main : {hand_str}", flush=True)
    if meld_str:
        print(f"  Melds: {meld_str}", flush=True)
    print(f"  ({len(state.hand)} tuiles + {len(state.melds)} meld(s))",
          flush=True)

    total_discards = sum(len(d) for d in state.discards)
    if state.my_seat is not None:
        my_disc = len(state.discards[state.my_seat])
        opp_disc = [len(state.discards[(state.my_seat + 1 + i) % 4])
                    for i in range(3)]
    else:
        my_disc = "?"
        opp_disc = "?"
    print(f"  [DBG] Defausses: total={total_discards} "
          f"(toi={my_disc}, opp={opp_disc})", flush=True)
    print(f"  [DBG] Mur restant: {state.wall_remaining} tuiles", flush=True)
    print(f"  [DBG] furiten={state.furiten} "
          f"opp_hand_sizes={state.opp_hand_sizes}", flush=True)
    if state.furiten:
        kinds = [k for k, v in (("permanent", state.furiten_perm),
                                ("temporaire", state.furiten_temp),
                                ("riichi", state.furiten_riichi)) if v]
        print(f"  [FURITEN] {' + '.join(kinds)}", flush=True)
    print("-" * 70, flush=True)

    if phase == "DISCARD":
        probs = head_probs["discard"]
        mask = get_discard_mask(state)
        m = _normalized(probs, mask)
        if m is not None:
            top5 = np.argsort(-m)[:5]
            top5_str = "  ".join(f"{disp_tile(state, int(t))}({m[t]:.2f})"
                                  for t in top5 if m[t] > 0.01)
            print(f"  DISCARD  {top5_str}", flush=True)

        probs = head_probs["kong"]
        mask = get_kong_mask(state, phase, pending, ops)
        m = _normalized(probs, mask)
        legal = "oui" if mask[1] > 0 else "non"
        if m is not None:
            print(f"  KAN      passer({m[0]:.2f})  kan({m[1]:.2f})  "
                  f"[kan legal: {legal}]", flush=True)
        else:
            print(f"  KAN      [kan legal: {legal}]", flush=True)

        probs = head_probs["riichi"]
        mask = get_riichi_mask(state, phase)
        m = _normalized(probs, mask)
        legal = "oui" if mask[1] > 0 else "non"
        if m is not None:
            print(f"  RIICHI   passer({m[0]:.2f})  riichi({m[1]:.2f})  "
                  f"[riichi legal: {legal}]", flush=True)
        else:
            print(f"  RIICHI   [riichi legal: {legal}]", flush=True)

    elif phase == "CALL":
        ron_mask = get_ron_mask(state, phase, pending, ops)
        legal = "oui" if ron_mask[1] > 0 else "non"
        detail = (f"  (sur {tile_str(pending)})"
                  if pending is not None and pending >= 0 else "")
        print(f"  RON      [rule-based, ron legal: {legal}]{detail}", flush=True)

        probs = head_probs["kong"]
        mask = get_kong_mask(state, phase, pending, ops)
        m = _normalized(probs, mask)
        legal = "oui" if mask[1] > 0 else "non"
        if m is not None:
            print(f"  KAN      passer({m[0]:.2f})  kan({m[1]:.2f})  "
                  f"[kan legal: {legal}]", flush=True)
        else:
            print(f"  KAN      [kan legal: {legal}]", flush=True)

        probs = head_probs["pong"]
        mask = get_pong_mask(state, phase, pending, ops)
        m = _normalized(probs, mask)
        legal = "oui" if mask[1] > 0 else "non"
        if m is not None:
            print(f"  PON      passer({m[0]:.2f})  pon({m[1]:.2f})  "
                  f"[pon legal: {legal}]", flush=True)
        else:
            print(f"  PON      [pon legal: {legal}]", flush=True)

        probs = head_probs["chow"]
        mask = get_chow_mask(state, phase, pending, ops)
        m = _normalized(probs, mask)
        legal = "oui" if mask[1:].sum() > 0 else "non"
        if m is not None:
            print(f"  CHI      passer({m[0]:.2f})  lower({m[1]:.2f})  "
                  f"mid({m[2]:.2f})  upper({m[3]:.2f})  "
                  f"[chi legal: {legal}]", flush=True)
        else:
            print(f"  CHI      [chi legal: {legal}]", flush=True)

    print("-" * 70, flush=True)
    final = compute_final_recommendation(state, head_probs, phase)
    if final is None:
        print(f"  * ACTION : (rien a faire)", flush=True)
    else:
        name, proba, detail = final
        suffix = f" {detail}" if detail else ""
        print(f"  * ACTION : {name}{suffix}  (p={proba:.2f})", flush=True)

    print("=" * 70, flush=True)
    print(flush=True)


# ═══════════════════════════════════════════════════════════════════════
# DECISION
# ═══════════════════════════════════════════════════════════════════════

def decide(state, flow=None):
    models = load_sl_models()
    if models is None:
        state.pending_action = None
        return

    phase = state.pending_action.get("name") if state.pending_action else None
    state.pending_action = None

    if phase not in ("DISCARD", "CALL"):
        return

    try:
        obs = build_observation(state)
    except Exception as e:
        print(f"[ERREUR] build_observation : {e}", flush=True)
        import traceback
        traceback.print_exc()
        return

    if obs.shape != (N_CHANNELS, N_TILES):
        print(f"[ERREUR] obs.shape={obs.shape} != ({N_CHANNELS}, {N_TILES})",
              flush=True)
        return

    t0 = time.time()
    # [pMCPA] Utilise la policy adaptee si disponible, sinon offline
    if _pmcpa is not None and _pmcpa.is_adapted:
        try:
            head_probs = _pmcpa.run_all_heads_adapted(obs)
            adapted_tag = "[pMCPA]"
        except Exception as e_inf:
            print(f"[WARN] pMCPA inference : {e_inf}", flush=True)
            head_probs = run_all_heads(models, obs)
            adapted_tag = "[offline]"
    else:
        head_probs = run_all_heads(models, obs)
        if _pmcpa is not None:
            adapted_tag = "[offline - adaptation en cours]"
        else:
            adapted_tag = ""
    t1 = time.time()

    # [AUTOPLAY] action structuree AVANT de nettoyer l'etat du tour
    auto_action = None
    try:
        auto_action, _auto_prob = compute_final_action(state, head_probs,
                                                       phase)
    except Exception as e:
        _say(f"[AUTO] compute_final_action : {e}")
        import traceback
        traceback.print_exc()
        auto_action = None

    show_all_heads(state, head_probs, phase, inference_tag=adapted_tag)
    print(f"  (inference {adapted_tag} : {(t1-t0)*1000:.1f} ms)", flush=True)

    # [AUTOPLAY] injection de l'action dans le client Mahjong Soul
    if (auto_action is not None and flow is not None
            and get_autoplayer is not None):
        try:
            ap = get_autoplayer((CHOW_LOWER, CHOW_MID, CHOW_UPPER),
                                tile_to_34)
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


def _say(msg):
    ts_now = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts_now}] {msg}", flush=True)


# ------------------------------------------------------------------
# [AUTOPLAY] helpers pour les trames du CLIENT
# ------------------------------------------------------------------

GAME_INPUT_METHODS = (
    ".lq.FastTest.inputOperation",
    ".lq.FastTest.inputChiPengGang",
    ".lq.FastTest.confirmNewRound",
)


def _client_req_name(content):
    """Nom de methode d'une trame client (type 2), sans dependance pb.

    Wrapper = champ 1 (name, string) -> tag 0x0A + longueur + octets.
    """
    try:
        if len(content) < 5 or content[0] != 2 or content[3] != 0x0A:
            return None
        ln = content[4]
        if 5 + ln > len(content):
            return None
        return content[5:5 + ln].decode("utf-8", "ignore")
    except Exception:
        return None


def _learn_capture_client_request(msg):
    """[AUTOPLAY] mode apprentissage : journalise une requete reelle."""
    try:
        if get_autoplayer is None:
            return
        ap = get_autoplayer((CHOW_LOWER, CHOW_MID, CHOW_UPPER), tile_to_34)
        if not ap.learn:
            return
        content = msg.content
        if len(content) < 3 or content[0] != 2:
            return
        req_id = struct.unpack("<H", content[1:3])[0]
        wrapper = pb.Wrapper()
        wrapper.ParseFromString(content[3:])
        if wrapper.name in (".lq.FastTest.inputOperation",
                            ".lq.FastTest.inputChiPengGang"):
            ap.on_client_frame(wrapper.name, wrapper.data.hex(), req_id)
    except Exception:
        pass


class SnifferAddon:
    def __init__(self):
        global _state
        _state = GameState()
        _say("Sniffer demarre, en attente de partie...")
        if USE_SL:
            _say(f"Checkpoint dir : {CHECKPOINT_DIR}")
            _say(f"Look-ahead SL : {'ON' if USE_LOOKAHEAD else 'OFF (recommande)'}")
            _say(f"pMCPA : {'ON' if PMCPA_ENABLE else 'OFF'}")
            load_sl_models()

        # [AUTOPLAY] initialise l'auto-play (affiche les bannieres)
        if get_autoplayer is not None:
            get_autoplayer((CHOW_LOWER, CHOW_MID, CHOW_UPPER), tile_to_34)

    def websocket_message(self, flow):
        if flow.websocket is None:
            return
        try:
            msg = flow.websocket.messages[-1]
        except (IndexError, AttributeError):
            return
        # [AUTOPLAY] trames du CLIENT : garde anti double-action + apprentissage
        if msg.from_client and not getattr(msg, "injected", False):
            name = _client_req_name(msg.content)
            if name in GAME_INPUT_METHODS and get_autoplayer is not None:
                try:
                    get_autoplayer((CHOW_LOWER, CHOW_MID, CHOW_UPPER),
                                   tile_to_34).notify_user_action()
                except Exception:
                    pass
            _learn_capture_client_request(msg)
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

        if _state.pending_action is not None:
            try:
                decide(_state, flow=flow)
            except Exception as e:
                _say(f"[ERREUR] decide : {e}")
                import traceback
                traceback.print_exc()
                _state.pending_action = None


addons = [SnifferAddon()]