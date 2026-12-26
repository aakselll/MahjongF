"""
test_autoplayer.py -- Tests du module d'auto-play Mahjong Soul.

Usage :
    py test_autoplayer.py [chemin/vers/sniffer_suphx.py]

Isolation : reutilise le harnais de test_furiten_sniffer.py (torch / protobuf /
ms / mahjong_ai.* remplaces par des stubs). Le module autoplayer est teste
directement pour sa logique pure (conversions, offres, build_request,
encode_frame avec un pb factice) et via le sniffer pour compute_final_action.

Protocole verifie par ces tests (cf. LISEZMOI-AUTOPLAY.md) :
  - trame client : 0x02 + req_id uint16 PETIT-BOUTISTE + Wrapper ;
  - ReqSelfOperation {type, index, tile, cancel_operation, moqie, timeuse} ;
  - ReqChiPengGang {type, index, cancel_operation, timeuse} ;
  - enum E_PlayOperation : 1=dapai, 2=chi, 3=peng, 4=an_gang, 5=ming_gang,
    6=add_gang, 7=liqi, 8=zimo, 9=rong ;
  - combination serveur : "5s|6s" (chi), "3m" (kan), index = position.
"""
import importlib.util
import io
import os
import struct
import sys
import contextlib

import numpy as np

import test_furiten_sniffer as T
from test_furiten_sniffer import Game, load_sniffer, _stub, check, RESULTS

os.environ["AUTOPLAY_ENABLE"] = "0"   # tests : pas d'envoi reel

SNIFFER_PATH = sys.argv[1] if len(sys.argv) > 1 else \
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "sniffer_suphx.py")

# ---------------------------------------------------------------- pb factice


class _FakeMsg:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def SerializeToString(self):
        return repr(sorted(self.__dict__.items())).encode("utf-8")


class _FakePB:
    Wrapper = _FakeMsg
    ReqSelfOperation = _FakeMsg
    ReqChiPengGang = _FakeMsg


def load_autoplayer():
    """Charge mahjong_ai/autoplayer.py sans ses dependances reelles."""
    here = os.path.dirname(os.path.abspath(__file__))
    # la lib mahjong / ms sont deja stubbees par le harnais si absentes
    if "mahjong_ai" not in sys.modules or not hasattr(
            sys.modules.get("mahjong_ai"), "__path__"):
        _stub("mahjong_ai")
        sys.modules["mahjong_ai"].__path__ = []
    spec = importlib.util.spec_from_file_location(
        "mahjong_ai.autoplayer", os.path.join(here, "autoplayer.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mahjong_ai.autoplayer"] = mod
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    return mod


ap = load_autoplayer()
mod, real_mahjong = load_sniffer(SNIFFER_PATH)


class _State:
    """Etat minimal pour build_request (attrs utilises par autoplayer)."""
    def __init__(self, last_ops=None, my_seat=0, hand=None):
        self.last_ops = last_ops or {}
        self.my_seat = my_seat
        self.hand_counts = np.zeros(34, dtype=np.int32)
        for t in (hand or []):
            self.hand_counts[t] += 1


def run():
    # ---------------------------------------------------------- A. tuiles
    print("\n=== A. chaines de tuiles Mahjong Soul ===")
    check("A1", "5m/5p/5s normaux",
          [ap.tile_str_ms(t) for t in (4, 13, 22)] == ["5m", "5p", "5s"])
    check("A2", "copies rouges",
          [ap.tile_str_ms(t, True) for t in (4, 13, 22)]
          == ["0m", "0p", "0s"])
    check("A3", "honneurs 1z..7z",
          ap.tile_str_ms(27) == "1z" and ap.tile_str_ms(33) == "7z")
    check("A4", "aller-retour tile_to_34",
          [ap.tile_to_34_ms(ap.tile_str_ms(t)) for t in range(34)]
          == list(range(34)))
    check("A5", "alias honneurs E/P/C",
          [ap.tile_to_34_ms(x) for x in ("E", "P", "C")] == [27, 31, 33])
    check("A6", "parse_combination",
          ap.parse_combination("5s|6s") == ["5s", "6s"]
          and ap.parse_combination("3m") == ["3m"])

    # ---------------------------------------------------------- B. offres
    print("\n=== B. operationList du serveur ===")
    state = _State(last_ops={"seat": 0, "operation_list": [
        {"type": 2, "combination": ["5s|6s", "6s|8s"]},
        {"type": 9, "combination": []},
    ]})
    offer, combs = ap.find_offer(state, ap.OP_CHI)
    check("B1", "offre chi trouvee (operation_list snake_case)",
          offer is not None and combs == ["5s|6s", "6s|8s"])
    offer, _ = ap.find_offer(state, ap.OP_RONG)
    check("B2", "offre rong (9) trouvee", offer is not None)
    check("B3", "offre peng (3) absente", ap.find_offer(state, 3)[0] is None)
    check("B4", "has_any_offer", ap.has_any_offer(state))
    state2 = _State(last_ops={})
    check("B5", "sans offre -> has_any_offer False",
          not ap.has_any_offer(state2))

    # index chi : offre ['5s|6s', '6s|8s'], tuile en attente 7s (=24)
    LOW, MID, UP = 1, 2, 3
    check("B6", "chi lower -> index 0",
          ap.chi_index_for_variant(state, LOW, 24, (LOW, MID, UP)) == 0)
    check("B7", "chi mid -> index 1",
          ap.chi_index_for_variant(state, MID, 24, (LOW, MID, UP)) == 1)
    check("B8", "chi upper -> absent (None)",
          ap.chi_index_for_variant(state, UP, 24, (LOW, MID, UP)) is None)
    check("B9", "honors hors chi -> None",
          ap.chi_index_for_variant(state, MID, 30, (LOW, MID, UP)) is None)

    # ---------------------------------------------------------- C. requetes
    print("\n=== C. build_request (trames requises) ===")
    hand = [0, 4, 8, 13, 22, 27, 31]
    state = _State(last_ops={}, hand=hand)
    m, kw = ap.build_request(state, {"kind": "DISCARD", "tile34": 0,
                                     "use_red": False, "moqie": False})
    check("C1", "defausse -> inputOperation type=dapai(1)",
          m == ".lq.FastTest.inputOperation" and kw["type"] == 1
          and kw["tile"] == "1m" and kw["moqie"] is False)
    m, kw = ap.build_request(state, {"kind": "DISCARD", "tile34": 4,
                                     "use_red": True, "moqie": True})
    check("C2", "defausse du rouge -> tile='0m', moqie=True",
          kw["tile"] == "0m" and kw["moqie"] is True)
    res = ap.build_request(state, {"kind": "DISCARD", "tile34": 1,
                                   "use_red": False, "moqie": False})
    check("C3", "tuile absente de la main -> None", res is None)

    # riichi exige l'offre liqi si le serveur a envoye des offres
    state_liqi = _State(last_ops={"operation_list": [
        {"type": 7, "combination": ["1z"]}]}, hand=hand)
    m, kw = ap.build_request(state_liqi, {"kind": "RIICHI", "tile34": 27})
    check("C4", "riichi avec offre -> type=liqi(7), tile",
          m == ".lq.FastTest.inputOperation" and kw["type"] == 7
          and kw["tile"] == "1z")
    m, _ = ap.build_request(state, {"kind": "RIICHI", "tile34": 27})
    check("C5", "riichi sans aucune offre -> on tente quand meme",
          m is not None)
    state_no_liqi = _State(last_ops={"operation_list": [
        {"type": 8, "combination": []}]}, hand=hand)
    res = ap.build_request(state_no_liqi, {"kind": "RIICHI", "tile34": 27})
    check("C6", "riichi refuse si offre liqi absente (offre zimo presente)",
          res is None)

    m, kw = ap.build_request(state, {"kind": "ZIMO"})
    check("C7", "zimo -> type=8", kw["type"] == 8)
    m, kw = ap.build_request(state, {"kind": "RON"})
    check("C8", "ron -> type=9", kw["type"] == 9)

    # pon / kan / chi : offre obligatoire
    pon_state = _State(last_ops={"operation_list": [
        {"type": 3, "combination": ["5s|5s"]}]}, hand=hand)
    m, kw = ap.build_request(pon_state, {"kind": "PON"})
    check("C9", "pon -> inputChiPengGang type=peng(3) index=0",
          m == ".lq.FastTest.inputChiPengGang" and kw["type"] == 3
          and kw["index"] == 0)
    res = ap.build_request(state, {"kind": "PON"})
    check("C10", "pon sans offre -> None", res is None)

    gang_state = _State(last_ops={"operation_list": [
        {"type": 5, "combination": ["3m"]},
        {"type": 4, "combination": ["3m"]},
        {"type": 6, "combination": ["5m"]}]}, hand=hand)
    m, kw = ap.build_request(gang_state, {"kind": "KAN", "kan_kind": "ming"})
    check("C11", "daiminkan -> type=ming_gang(5)",
          kw["type"] == 5 and kw["index"] == 0)
    m, kw = ap.build_request(gang_state, {"kind": "KAN", "kan_kind": "an"})
    check("C12", "ankan -> type=an_gang(4)", kw["type"] == 4)
    m, kw = ap.build_request(gang_state, {"kind": "KAN", "kan_kind": "kakan"})
    check("C13", "kakan -> type=add_gang(6)", kw["type"] == 6)

    chi_state = _State(last_ops={"operation_list": [
        {"type": 2, "combination": ["5s|6s", "6s|8s"]}]}, hand=hand)
    m, kw = ap.build_request(chi_state, {"kind": "CHI", "variant": MID,
                                         "pending_t34": 24})
    check("C14", "chi mid -> type=chi(2) index=1",
          kw["type"] == 2 and kw["index"] == 1)
    res = ap.build_request(chi_state, {"kind": "CHI", "variant": UP,
                                       "pending_t34": 24})
    check("C15", "chi upper absent -> None", res is None)

    m, kw = ap.build_request(pon_state, {"kind": "PASS"})
    check("C16", "pass avec offre -> cancel_operation=True",
          kw.get("cancel_operation") is True)
    res = ap.build_request(state, {"kind": "PASS"})
    check("C17", "pass sans offre -> rien envoyer", res is None)

    # ---------------------------------------------------------- D. trame
    print("\n=== D. encode_frame (trame binaire) ===")
    frame = ap.encode_frame(_FakePB, ".lq.FastTest.inputOperation",
                            {"type": 1, "tile": "1m", "moqie": False,
                             "timeuse": 1}, 30007)
    check("D1", "premier octet = 0x02 (requete client)", frame[0] == 2)
    check("D2", "req_id uint16 PETIT-BOUTISTE",
          struct.unpack("<H", frame[1:3])[0] == 30007)
    check("D3", "Wrapper en troisieme couche",
          b".lq.FastTest.inputOperation" in frame[3:])

    # ---------------------------------------------------------- E. sniffer
    print("\n=== E. compute_final_action du sniffer ===")
    probs = {"discard": np.zeros(34, dtype=np.float32),
             "riichi": np.zeros(2, dtype=np.float32),
             "chow": np.zeros(4, dtype=np.float32),
             "pong": np.zeros(2, dtype=np.float32),
             "kong": np.zeros(2, dtype=np.float32)}

    # E1 : defausse simple + garde du rouge
    g = Game(mod)
    g.send("ActionNewRound", chang=0, ju=0, ben=0, scores=[25000] * 4,
           tiles=['1m', '2m', '3m', '5m', '0m', '1p', '2p', '3p',
                  '1s', '2s', '3s', '1z', '2z'],
           doras=['1m'], left_tile_count=69)
    s = g.s
    probs["discard"][:] = 0.01
    probs["discard"][4] = 0.70     # 5m
    probs["discard"][0] = 0.05
    action, prob = mod.compute_final_action(s, probs, "DISCARD")
    check("E1", "defausse 5m choisie", action["kind"] == "DISCARD"
          and action["tile34"] == 4)
    check("E2", "garde du rouge : copie normale envoyee (use_red False)",
          action["use_red"] is False)
    rec = mod.compute_final_recommendation(s, probs, "DISCARD")
    check("E3", "affichage coherent DISCARD", rec[0] == "DISCARD"
          and rec[1] > 0.7 and "5m" in rec[2])

    # E2 : plus que le rouge -> on defausse le rouge
    g = Game(mod)
    g.send("ActionNewRound", chang=0, ju=0, ben=0, scores=[25000] * 4,
           tiles=['1m', '2m', '3m', '5p', '0m', '1p', '2p', '3p',
                  '1s', '2s', '3s', '1z', '2z'],
           doras=['1m'], left_tile_count=69)
    s = g.s
    probs["discard"][:] = 0.01
    probs["discard"][4] = 0.70
    action, _ = mod.compute_final_action(s, probs, "DISCARD")
    check("E4", "5m rouge seul en main -> use_red True",
          action["use_red"] is True)
    rec = mod.compute_final_recommendation(s, probs, "DISCARD")
    check("E5", "affichage '5mr' (le rouge part, marquage sniffer)",
          "5mr" in rec[2])

    # E3 : zimo offert -> ZIMO prioritaire sur la defausse
    # (main gagnante : le serveur n'offre un zimo que sur une main complete ;
    # une offre sur main non gagnante est stale et doit rester fermee)
    g = Game(mod)
    g.send("ActionNewRound", chang=0, ju=0, ben=0, scores=[25000] * 4,
           tiles=['1m', '1m', '1m', '2m', '3m', '4m', '5m', '6m',
                  '7m', '9m', '1z', '1z', '1z'],
           doras=['1m'], left_tile_count=69)
    g.me_draw('9m')
    s = g.s
    s.last_ops = {"seat": 0, "operation_list": [{"type": 8, "combination": []}]}
    probs["discard"][:] = 0.01
    probs["discard"][13] = 0.9
    action, _ = mod.compute_final_action(s, probs, "DISCARD")
    check("E6", "zimo offert -> action ZIMO (jamais de defausse)",
          action["kind"] == "ZIMO")
    rec = mod.compute_final_recommendation(s, probs, "DISCARD")
    check("E7", "affichage ZIMO", rec[0] == "ZIMO")

    # E4 : CALL sans offre serveur : le modele choisit chi, mais
    # build_request refuse d'envoyer (securite) -> rien ne part.
    g = Game(mod)
    g.send("ActionNewRound", chang=0, ju=0, ben=0, scores=[25000] * 4,
           tiles=['1m', '2m', '3m', '5m', '6m', '7m', '1p', '2p',
                  '3p', '1s', '2s', '3s', '1z'],
           doras=['1m'], left_tile_count=69)
    s = g.s
    s.my_seat = 0
    s.last_discarder_seat = 3   # l'adversaire au-dessus a defausse
    s.last_pending_tile = 5
    s.last_ops = {}
    probs["chow"][:] = 0.9
    probs["chow"][0] = 0.1
    action, _ = mod.compute_final_action(s, probs, "CALL")
    check("E8", "chi legal cote modele (le PASS se decide a l'envoi)",
          action["kind"] == "CHI")
    res = ap.build_request(s, action, (mod.CHOW_LOWER, mod.CHOW_MID,
                                       mod.CHOW_UPPER))
    check("E9", "chi SANS offre serveur -> aucune requete (None)",
          res is None)
    rec = mod.compute_final_recommendation(s, probs, "CALL")
    check("E10", "affichage chi mid", rec[0] == "CHI" and "mid" in rec[2])

    # E5 : CALL avec offre chi -> index correct dans combination
    s.last_ops = {"seat": 0, "operation_list": [
        {"type": 2, "combination": ["4m|5m", "5m|7m"]}]}
    m, kw = ap.build_request(s, action, (mod.CHOW_LOWER, mod.CHOW_MID,
                                         mod.CHOW_UPPER))
    check("E11", "chi mid avec offre -> index=1 (5m|7m)",
          kw["type"] == 2 and kw["index"] == 1)

    # E6 : ron rule-based en CALL
    g = Game(mod)
    g.send("ActionNewRound", chang=0, ju=0, ben=0, scores=[25000] * 4,
           tiles=['1m', '2m', '3m', '4m', '5m', '6m', '7m', '8m',
                  '9m', '1z', '1z', '1z', '2z'],
           doras=['1m'], left_tile_count=69)
    s = g.s
    s.my_seat = 0
    s.last_pending_tile = 28     # 2z (paire gagnante avec le 2z en main)
    s.last_ops = {"operation_list": [{"type": 9, "combination": []}]}
    mod.has_yaku = lambda state, t: True
    action, _ = mod.compute_final_action(s, probs, "CALL")
    check("E12", "ron legal -> action RON", action["kind"] == "RON")

    # E7 : riichi discard conserve l'index numerique des honneurs jusqu'a
    # la construction de la requete Mahjong Soul.
    probs["riichi"][:] = [0.09, 0.91]
    probs["discard"][:] = 0.01
    probs["discard"][28] = 0.9
    g = Game(mod)
    g.new_round(['1m', '2m', '3m', '4m', '5m', '6m',
                 '1p', '2p', '3p', '1s', '2s', '3s', '2z'])
    g.me_draw('2z')
    action, _ = mod.compute_final_action(g.s, probs, "DISCARD")
    check("E13", "riichi choisit l'honneur Sud comme index 28",
          action["kind"] == "RIICHI" and action["tile34"] == 28)
    request = ap.build_request(g.s, action)
    kwargs = request[1] if request else {}
    check("E14", "riichi honneur converti en tuile client 2z",
          kwargs.get("tile") == "2z")

    # E8 : un 5 rouge unique doit etre indique comme tel dans la requete.
    probs["discard"][:] = 0.01
    probs["discard"][4] = 0.9
    g = Game(mod)
    g.new_round(['1m', '2m', '3m', '1p', '2p', '3p',
                 '1s', '2s', '3s', '7m', '8m', '9m', '0m'])
    g.me_draw('2z')
    action, _ = mod.compute_final_action(g.s, probs, "DISCARD")
    request = ap.build_request(g.s, action)
    kwargs = request[1] if request else {}
    check("E15", "riichi envoie 0m si seul le 5 rouge est en main",
          action["kind"] == "RIICHI" and action["tile34"] == 4
          and action["use_red"] is True and kwargs.get("tile") == "0m")

    # E9 : un ankan explicitement offert apres riichi reste selectable.
    probs["kong"][:] = [0.1, 0.9]
    g = Game(mod)
    g.new_round(['1m', '1m', '1m', '2m', '3m', '4m', '2p', '3p',
                 '4p', '2s', '3s', '7z', '7z'])
    g.me_draw('1m')
    s = g.s
    s.own_riichi = True
    s.last_ops = {"operation_list": [
        {"type": 4, "combination": ["2m", "1m"]}]}
    action, _ = mod.compute_final_action(s, probs, "DISCARD")
    check("E16", "ankan offert apres riichi -> action KAN",
          action["kind"] == "KAN" and action["kan_kind"] == "an"
          and action["tile34"] == 0)
    _, kwargs = ap.build_request(s, action)
    check("E17", "ankan riichi utilise l'offre an_gang",
          kwargs["type"] == ap.OP_ANGANG and kwargs["index"] == 1)
    bad_action = dict(action, tile34=2)
    check("E18", "ankan refuse une combinaison d'une autre tuile",
          ap.build_request(s, bad_action) is None)

    s.last_ops = {}
    check("E19", "ankan riichi refuse sans offre serveur",
          mod.get_kong_mask(s, "DISCARD", None, s.last_ops)[1] == 0.0)
    s.last_ops = {"operation_list": [
        {"type": 4, "combination": ["2m"]}]}
    check("E20", "ankan riichi refuse si l'offre n'est pas la pioche",
          mod.get_kong_mask(s, "DISCARD", None, s.last_ops)[1] == 0.0)

    # ---------------------------------------------------------- F. helpers
    print("\n=== F. helpers trames client du sniffer ===")
    name = mod._client_req_name(
        b"\x02\x0f\x00\x0a\x1b.lq.FastTest.inputOperationXXXX")
    check("F1", "nom de methode extrait sans pb",
          name == ".lq.FastTest.inputOperation")
    check("F2", "trame serveur (type 1) -> None",
          mod._client_req_name(b"\x01\x0a\x1a.lq.FastTest.x") is None)

    # ---------------------------------------------------------- G. harnais
    print("\n=== G. compatibilite harnais (aucune injection en test) ===")
    apmod = ap.MajsoulAutoplayer()
    check("G1", "autoplayer desactive par defaut", apmod.enabled is False)
    flow = type("F", (), {"websocket": None})()
    apmod.send(flow, _State(), {"kind": "DISCARD", "tile34": 0})
    check("G2", "send() desactive : rien ne se passe", apmod._pending is None)


def main():
    run()
    ok = sum(1 for *_, c in RESULTS if c)
    total = len(RESULTS)
    print(f"\n{'=' * 50}\n  {ok}/{total} tests OK\n{'=' * 50}")
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
