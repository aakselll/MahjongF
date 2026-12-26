"""
test_sniffer_fixes.py -- Reproduction + regression des deux bugs de jeu du
sniffer Suphx :

  bug 1 : kan ferme (ankan) juge illegal en riichi alors qu'il est legal
          (le serveur n'offre l'ankan en riichi QUE si les attentes ne
          changent pas -> il faut lui faire confiance) ;
  bug 2 : tsumo refuse quand la victoire se fait sur la DERNIERE tuile du
          mur (haitei) : is_houtei=(wall_remaining==0) est passe a la lib
          mahjong meme pour un tsumo -> erreur 'houtei_with_tsumo_not_allowed'
          -> has_yaku()=False -> masque tsumo=0 -> le bot defausse la tuile
          gagnante.

Usage :
    python mahjong_ai/test_sniffer_fixes.py [chemin/vers/sniffer_suphx.py]

Isolation : torch / protobuf / ms / mahjong_ai.* stubbes comme dans
test_furiten_sniffer.py ; la lib `mahjong` reelle sert au calcul.
"""
import contextlib
import importlib.util
import io
import os
import sys
import types

import numpy as np

os.environ["SL_ENABLE"] = "0"
os.environ["SNIFFER_TRACE"] = "0"
os.environ["PMCPA_ENABLE"] = "0"


def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def load_sniffer(path):
    _stub("torch")
    _stub("google"); sys.modules["google"].__path__ = []
    _stub("google.protobuf"); sys.modules["google.protobuf"].__path__ = []
    _stub("google.protobuf.json_format", MessageToDict=lambda *a, **k: {})
    _stub("ms"); sys.modules["ms"].__path__ = []
    _stub("ms.protocol_pb2")
    sys.modules["ms"].protocol_pb2 = sys.modules["ms.protocol_pb2"]
    pk = _stub("mahjong_ai"); pk.__path__ = []
    pe = _stub("mahjong_ai.envs"); pe.__path__ = []
    _stub("mahjong_ai.envs.suphx_features", build_suphx_obs=lambda **k: None,
          N_CHANNELS=1, N_TILES=34, RED_TYPES=(4, 13, 22))
    _stub("mahjong_ai.envs.multi_agent", DISCARD=0, PONG=1, CHOW=2, KONG=3,
          RIICHI=4, CHOW_PASS=0, CHOW_LOWER=1, CHOW_MID=2, CHOW_UPPER=3)
    _stub("mahjong_ai.envs.tiles",
          shanten_of=lambda c: c and 0)

    # autoplayer : vraie logique find_offer/has_any_offer (meme parsing que
    # la production) pour que les portes de legalite zimo/kan soient actives
    def _operation_list(ops):
        if not isinstance(ops, dict):
            return []
        lst = ops.get("operationList") or ops.get("operation_list") or []
        return [op for op in lst if isinstance(op, dict) and "type" in op]

    def find_offer(state, op_type):
        for op in _operation_list(state.last_ops):
            try:
                if int(op.get("type", -1)) == int(op_type):
                    return op, list(op.get("combination") or [])
            except (TypeError, ValueError):
                continue
        return None, []

    def has_any_offer(state):
        return bool(_operation_list(state.last_ops))

    _stub("mahjong_ai.autoplayer", find_offer=find_offer,
          has_any_offer=has_any_offer, get_autoplayer=lambda *a, **k: None)

    spec = importlib.util.spec_from_file_location("sniffer_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sniffer_under_test"] = mod
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- harness
class Game:
    """Rejoue des messages comme le serveur : moi = siege 0 (dealer)."""

    def __init__(self, mod):
        self.m = mod
        self.s = mod.GameState()
        self.m._state = self.s

    def send(self, name, **data):
        with contextlib.redirect_stdout(io.StringIO()):
            self.s.handle(None, data, name)

    def new_round(self, hand13, left=69):
        self.send("ActionNewRound", chang=0, ju=0, ben=0,
                  tiles=list(hand13), scores=[25000] * 4, doras=["1m"],
                  left_tile_count=left)

    def me_discard(self, tile, liqi=False):
        self.send("ActionDiscardTile", seat=0, tile=tile, is_liqi=liqi)

    def me_riichi(self):
        self.send("ActionLiqi", seat=0)

    def me_draw(self, tile, left=50, operation=None):
        self.send("ActionDealTile", seat=0, tile=tile, left_tile_count=left,
                  operation=operation if operation is not None else {})

    def opp_draw_discard(self, seat, tile, left=50):
        self.send("ActionDealTile", seat=seat, left_tile_count=left)
        self.send("ActionDiscardTile", seat=seat, tile=tile, operation={},
                  is_liqi=False)

    def mask_tsumo(self):
        return self.m.get_tsumo_mask(self.s, "DISCARD")

    def mask_kong(self, ops):
        return self.m.get_kong_mask(self.s, "DISCARD", None, ops)

    def mask_ron(self, t34, ops):
        return self.m.get_ron_mask(self.s, "CALL", t34, ops)

    def agari_tsumo(self, drawn):
        action, value = self.m.agari_decision(self.s, "ZIMO", drawn)
        return action, value

    def final_action(self, head_probs, phase):
        action, prob = self.m.compute_final_action(self.s, head_probs, phase)
        return action, prob


RESULTS = []


def check(scn, label, cond):
    RESULTS.append((scn, label, bool(cond)))
    print(f"  [{'OK  ' if cond else 'FAIL'}] {label}")


def diag(g, ops, tag):
    drawn = g.s._last_draw_per_seat[g.s.my_seat]
    offered = g.m._offered_ankan_tiles(ops)
    r_tiles = g.m._riichi_ankan_tiles(g.s, ops)
    print(f"      [{tag}] drawn={drawn} offres_ankan={offered} "
          f"filtre_riichi={r_tiles} counts={list(g.s.hand_counts[offered])} "
          f"wall={g.s.wall_remaining} riichi={g.s.own_riichi}")


# ------------------------------------------------------------- mains test
# tenpai 111m 234m 567m 88p 1z1z, attente 8p (tanki -> triplet)
HAND_TSUMO = ['1m', '1m', '1m', '2m', '3m', '4m', '5m', '6m', '7m',
              '8p', '8p', '1z', '1z']
WIN_8P = '8p'
# tenpai attente 1z (tanki)
HAND_RON = HAND_TSUMO
# riichi : 555m 234m 678m 1z1z 2p3p, attente 1p/4p ; ankan 5m legal
HAND_ANKAN_DRAWN = ['5m', '5m', '5m', '2m', '3m', '4m', '6m', '7m', '8m',
                    '1z', '1z', '2p', '3p']
# riichi : 5555m 234m 678m 12p 1z1z (4 copies DEJA en main), ankan 5m legal
HAND_ANKAN_HELD = ['5m', '5m', '5m', '5m', '2m', '3m', '4m', '6m', '7m',
                   '8m', '1z', '1z', '2p']


def scenarios(mod):
    print("\n== SC1/SC2 : tsumo (derniere tuile vs mi-partie) ==")

    # --- SC1 : tsumo sur la DERNIERE tuile du mur (haitei) ---
    g = Game(mod)
    g.new_round(HAND_TSUMO, left=1)
    ops_zimo = {"operationList": [{"type": 8, "combination": []}]}
    g.me_draw(WIN_8P, left=0, operation=ops_zimo)
    m = g.mask_tsumo()
    print(f"      wall={g.s.wall_remaining} tsumo_mask={list(m)}")
    check("SC1", "tsumo DERNIERE tuile : masque ouvert [1,1]",
          m[1] > 0.5)
    a, v = g.agari_tsumo(g.m.tile_to_34(WIN_8P))
    print(f"      agari_decision -> action={'oui' if a else 'non'} "
          f"value={'None' if v is None else v}")
    check("SC1", "agari_decision ZIMO : action + valeur calculee "
          "(haitei dans les yakus)",
          a is not None and v is not None
          and (v.get("total") or 0) > 0
          and any("Haitei" in str(y) for y in (v.get("yaku") or [])))

    # --- SC2 : tsumo en mi-partie (regression) ---
    g2 = Game(mod)
    g2.new_round(HAND_TSUMO, left=30)
    g2.me_draw(WIN_8P, left=29, operation=ops_zimo)
    m2 = g2.mask_tsumo()
    print(f"      wall={g2.s.wall_remaining} tsumo_mask={list(m2)}")
    check("SC2", "tsumo mi-partie : masque ouvert [1,1]", m2[1] > 0.5)

    # --- SC3 : ron houtei sur la derniere defausse (regression) ---
    g3 = Game(mod)
    g3.new_round(HAND_RON, left=1)
    g3.me_draw('9s', left=0, operation={})
    g3.me_discard('9s')
    g3.opp_draw_discard(1, '1z', left=0)
    ops_rong = {"operationList": [{"type": 9, "combination": []}]}
    m3 = g3.mask_ron(g3.m.tile_to_34('1z'), ops_rong)
    print(f"      wall={g3.s.wall_remaining} ron_mask={list(m3)}")
    check("SC3", "ron houtei (derniere defausse) : masque ouvert", m3[1] > 0.5)

    print("\n== SC4-SC6 : ankan ==")

    # --- SC4 : ankan hors riichi (regression) ---
    g4 = Game(mod)
    g4.new_round(HAND_ANKAN_DRAWN, left=50)
    ops_ankan = {"operationList": [{"type": 4, "combination": ["5m"]}]}
    g4.me_draw('5m', left=49, operation=ops_ankan)
    diag(g4, ops_ankan, "SC4")
    m4 = g4.mask_kong(ops_ankan)
    print(f"      kong_mask={list(m4)} riichi={g4.s.own_riichi}")
    check("SC4", "ankan hors riichi : masque ouvert", m4[1] > 0.5)

    # --- SC5 : ankan en riichi, tuile = tuile piochee (cas courant) ---
    # sequence reelle : pioche (my_seat connu) -> defausse riichi ->
    # ActionLiqi -> pioche suivante avec l'offre ankan du serveur
    g5 = Game(mod)
    g5.new_round(HAND_ANKAN_DRAWN, left=50)
    g5.me_draw('9s', left=49, operation={})
    g5.me_discard('9s', liqi=True)
    g5.me_riichi()
    g5.me_draw('5m', left=48, operation=ops_ankan)
    diag(g5, ops_ankan, "SC5")
    m5 = g5.mask_kong(ops_ankan)
    print(f"      kong_mask={list(m5)} riichi={g5.s.own_riichi} "
          f"hand={len(g5.s.hand)}")
    check("SC5", "ankan riichi (tuile piochee) : masque ouvert",
          m5[1] > 0.5)

    # --- SC6 : ankan en riichi, 4 copies DEJA en main (pioche != kan) ---
    g6 = Game(mod)
    g6.new_round(HAND_ANKAN_HELD, left=50)
    g6.me_draw('9s', left=49, operation={})
    g6.me_discard('9s', liqi=True)
    g6.me_riichi()
    ops_held = {"operationList": [{"type": 4, "combination": ["5m"]}]}
    g6.me_draw('1z', left=48, operation=ops_held)
    diag(g6, ops_held, "SC6")
    m6 = g6.mask_kong(ops_held)
    print(f"      kong_mask={list(m6)} riichi={g6.s.own_riichi}")
    check("SC6", "ankan riichi (4 copies deja en main) : masque ouvert",
          m6[1] > 0.5)

    # --- SC7 : decision complete compute_final_action (riichi + ankan) ---
    g7 = Game(mod)
    g7.new_round(HAND_ANKAN_DRAWN, left=50)
    g7.me_draw('9s', left=49, operation={})
    g7.me_discard('9s', liqi=True)
    g7.me_riichi()
    g7.me_draw('5m', left=48, operation=ops_ankan)
    hp = {
        "discard": np.ones(34, np.float32),
        "riichi": np.array([1.0, 0.0], np.float32),
        "kong": np.array([0.1, 0.9], np.float32),
        "pong": np.array([0.5, 0.5], np.float32),
        "chi": np.array([1.0, 0.3, 0.3, 0.3], np.float32),
    }
    a7, p7 = g7.final_action(hp, "DISCARD")
    print(f"      action={a7}")
    check("SC7", "compute_final_action -> KAN an (riichi)",
          isinstance(a7, dict) and a7.get("kind") == "KAN"
          and a7.get("kan_kind") == "an")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "sniffer_suphx.py")
    mod = load_sniffer(path)
    scenarios(mod)
    n_fail = sum(1 for _, _, ok in RESULTS if not ok)
    print(f"\n{'TOUT OK' if n_fail == 0 else f'{n_fail} ECHEC(S)'} "
          f"({len(RESULTS) - n_fail}/{len(RESULTS)})")
    sys.exit(1 if n_fail else 0)
