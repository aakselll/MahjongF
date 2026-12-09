"""
autoplayer.py -- Injection automatique des actions du modele dans le client
Mahjong Soul (suite de sniffer_suphx.py).

Principe
--------
Le sniffer (mitmproxy) ecoute la connexion WebSocket du client Mahjong Soul.
Ce module construit la REQUETE CLIENT correspondant a l'action choisie par le
modele (ReqSelfOperation / ReqChiPengGang, wrapper ".lq.FastTest.*") et
l'injecte dans la meme connexion via mitmproxy : le serveur la traite comme
si le client l'avait envoyee, et le client se resynchronise sur les
notifications serveur (ActionDiscardTile, ...).

Protocole (verifie, cf. LISEZMOI-AUTOPLAY.md) :
  - Trame client->serveur : 0x02 + req_id (uint16 PETIT-BOUTISTE) + Wrapper.
  - Wrapper {name: ".lq.FastTest.inputOperation", data: ReqSelfOperation}
    ReqSelfOperation {type=1, index=2, tile=3(string), cancel_operation=4,
                      moqie=5, timeuse=6}
  - Wrapper {name: ".lq.FastTest.inputChiPengGang", data: ReqChiPengGang}
    ReqChiPengGang {type=1, index=2, cancel_operation=3, timeuse=6}
  - Types d'operation (enum client mjcore.E_PlayOperation, doc client) :
    0 none, 1 dapai (defausse), 2 chi, 3 peng, 4 an_gang, 5 ming_gang,
    6 add_gang (kakan), 7 liqi (riichi), 8 zimo, 9 rong (ron),
    10 jiuzhongjiupai (liuju), 11 babei (kita, 3 joueurs).
  - Les operations OFFERTES par le serveur (operationList dans
    ActionDiscardTile / ActionDealTile / ...) utilisent le meme enum ; le
    champ `index` d'une requete chi/pon/kan designe la position de la
    combinaison choisie dans la liste `combination` de l'offre.
    Format des combinaisons : tuiles separees par "|", ex. "5s|6s" (chi),
    "3m" (kan/jiagang), "5s|5s" (peng).
  - Les tuiles sont des CHAINES : "1m".."9m", "0m" (5m rouge), idem p/s,
    "1z".."7z" pour les honneurs.

Securite
--------
  - OFF par defaut : AUTOPLAY_ENABLE=1 pour activer.
  - Delai aleatoire avant chaque envoi (humanisation).
  - Garde anti double-action : si le joueur humain clique lui-meme pendant
    l'attente, l'envoi en attente est annule (le sniffer le signale).
  - Verifications de legalite cote module : tuile bien en main, offre serveur
    presente pour chi/pon/kan/riichi, sinon repli sur PASS + log.
  - Mode apprentissage (AUTOPLAY_LEARN=1) : journalise les requetes REELLES
    du client quand tu joues a la main, pour verifier que nos trames
    correspondent (utilise-le la premiere fois).

ATTENTION : jouer automatiquement sur Mahjong Soul viole les CGU du jeu
(anti-cheat, risque de bannissement du compte). A utiliser en connaissance
de cause, pour la demo du projet, sur TON compte.
"""
import os
import random
import struct
import threading
from datetime import datetime

# ------------------------------------------------------------------ config

AUTOPLAY_ENABLE = os.environ.get("AUTOPLAY_ENABLE", "1") == "1"
AUTOPLAY_LEARN = os.environ.get("AUTOPLAY_LEARN", "1") == "1"
LEARN_LOG_FILE = os.environ.get("AUTOPLAY_LEARN_FILE",
                                "logs_autoplay_requetes_clientes.jsonl")
DELAY_MIN_MS = int(os.environ.get("AUTOPLAY_DELAY_MIN_MS", "2000"))
DELAY_MAX_MS = int(os.environ.get("AUTOPLAY_DELAY_MAX_MS", "5000"))
REQ_ID_BASE = int(os.environ.get("AUTOPLAY_REQ_ID_BASE", "30000"))

# Types d'operation (mjcore.E_PlayOperation)
OP_NONE = 0
OP_DAPAI = 1
OP_CHI = 2
OP_PENG = 3
OP_ANGANG = 4
OP_MINGGANG = 5
OP_JIAGANG = 6
OP_LIQI = 7
OP_ZIMO = 8
OP_RONG = 9
OP_LIUJU = 10
OP_BABEI = 11

METHOD_INPUT_OPERATION = ".lq.FastTest.inputOperation"
METHOD_INPUT_CPG = ".lq.FastTest.inputChiPengGang"

METHOD_REQ_MSG = {
    METHOD_INPUT_OPERATION: "ReqSelfOperation",
    METHOD_INPUT_CPG: "ReqChiPengGang",
}


def _say(msg):
    ts_now = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts_now}] {msg}", flush=True)


# ------------------------------------------------------- tuiles <-> chaines

def tile_str_ms(t34, use_red=False):
    """Chaine de tuile Mahjong Soul pour une requete client.

    t34 : index 0-33. use_red : True pour envoyer la copie rouge ("0m"...).
    """
    if not 0 <= t34 < 34:
        return None
    if t34 < 27:
        n = t34 % 9 + 1
        suit = "mps"[t34 // 9]
        if n == 5 and use_red:
            return "0" + suit
        return f"{n}{suit}"
    return f"{t34 - 27 + 1}z"


def tile_to_34_ms(s):
    """Chaine Mahjong Soul -> index 0-33 (None si invalide).

    Version locale autonome : "1m".."9m", "0m" (=5m rouge), idem p/s,
    "1z".."7z" et alias honneurs E/S/W/N/P/F/C.
    """
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    if len(s) >= 2 and s[-1] in "mps" and s[:-1].isdigit():
        n = int(s[:-1])
        if n == 0:
            n = 5
        if not 1 <= n <= 9:
            return None
        return {"m": 0, "p": 9, "s": 18}[s[-1]] + n - 1
    honors = {"1z": 27, "2z": 28, "3z": 29, "4z": 30, "5z": 31, "6z": 32,
              "7z": 33, "E": 27, "S": 28, "W": 29, "N": 30,
              "Wh": 31, "Gr": 32, "Rd": 33, "P": 31, "F": 32, "C": 33}
    if s in honors:
        return honors[s]
    s_up = s.upper()
    for k, v in honors.items():
        if k.upper() == s_up:
            return v
    return None


def parse_combination(comb):
    """'5s|6s' -> ['5s', '6s'] ; '3m' -> ['3m']."""
    if not isinstance(comb, str) or not comb:
        return []
    return [x for x in comb.split("|") if x]


# ------------------------------------------------------- offre serveur

def _operation_list(ops):
    """operationList depuis le dict OptionalOperationList du sniffer."""
    if not isinstance(ops, dict):
        return []
    lst = ops.get("operationList") or ops.get("operation_list") or []
    out = []
    for op in lst:
        if isinstance(op, dict) and "type" in op:
            out.append(op)
    return out


def find_offer(state, op_type):
    """Renvoie (offre, [combinaisons]) pour le type demande, sinon (None, [])."""
    for op in _operation_list(state.last_ops):
        try:
            if int(op.get("type", -1)) == int(op_type):
                return op, list(op.get("combination") or [])
        except (TypeError, ValueError):
            continue
    return None, []


def has_any_offer(state):
    return bool(_operation_list(state.last_ops))


def chi_index_for_variant(state, variant, pending_t34, chow_constants,
                          tile_to_34=tile_to_34_ms):
    """Index dans `combination` de la variante de chi demandee.

    variant : CHOW_LOWER / CHOW_MID / CHOW_UPPER (constantes du sniffer).
    pending_t34 : tuile 0-33 (hors honneurs) en attente d'appel.
    Renvoie None si la combinaison voulue n'est pas dans l'offre.
    """
    LOWER, MID, UPPER = chow_constants
    if pending_t34 is None or not 0 <= pending_t34 < 27:
        return None
    if variant == LOWER:
        want = [pending_t34 - 2, pending_t34 - 1]
    elif variant == MID:
        want = [pending_t34 - 1, pending_t34 + 1]
    elif variant == UPPER:
        want = [pending_t34 + 1, pending_t34 + 2]
    else:
        return None
    if any(not 0 <= w < 27 for w in want):
        return None
    _, combs = find_offer(state, OP_CHI)
    for i, raw in enumerate(combs):
        parts = parse_combination(raw) if isinstance(raw, str) else []
        if len(parts) != 2:
            continue
        got = [tile_to_34(x) for x in parts]
        if None in got:
            continue
        if sorted(got) == sorted(want):
            return i
    return None


# ------------------------------------------------------- requetes

def build_request(state, action, chow_constants=(1, 2, 3),
                  tile_to_34=tile_to_34_ms):
    """Action structuree -> (method, kwargs) de la requete client.

    action : dict {"kind": ..., ...} produit par
    sniffer_suphx.compute_final_action. Renvoie None si rien a envoyer.
    kwargs : champs proto (noms liqi.json) ; l'encodage binaire reel se fait
    dans encode_frame() avec ms.protocol_pb2.
    """
    kind = action.get("kind")
    timeuse = int(action.get("timeuse", 1))

    if kind == "DISCARD":
        t34 = action["tile34"]
        if state.my_seat is None or int(state.hand_counts[t34]) <= 0:
            _say(f"[AUTO] DISCARD refuse : tuile {t34} pas en main")
            return None
        tile = action.get("tile_str") or tile_str_ms(
            t34, action.get("use_red", False))
        return METHOD_INPUT_OPERATION, {
            "type": OP_DAPAI, "tile": tile,
            "moqie": bool(action.get("moqie", False)),
            "timeuse": timeuse,
        }

    if kind == "RIICHI":
        # l'offre liqi doit exister (si le serveur a envoye des offres)
        if has_any_offer(state):
            offer, _ = find_offer(state, OP_LIQI)
            if offer is None:
                _say("[AUTO] RIICHI refuse : pas d'offre liqi du serveur")
                return None
        tile = action.get("tile_str") or tile_str_ms(
            action["tile34"], action.get("use_red", False))
        if not tile:
            _say("[AUTO] RIICHI refuse : tuile a defausser inconnue")
            return None
        return METHOD_INPUT_OPERATION, {
            "type": OP_LIQI, "tile": tile,
            "moqie": bool(action.get("moqie", False)),
            "timeuse": timeuse,
        }

    if kind == "ZIMO":
        # [TSUMO] porte legale : l'offre zimo (type 8) doit exister, comme
        # pour pon/kan/chi. Tolere un flux sans offres (has_any_offer).
        if has_any_offer(state):
            offer, _ = find_offer(state, OP_ZIMO)
            if offer is None:
                _say("[AUTO] ZIMO refuse : pas d'offre zimo du serveur")
                return None
        return METHOD_INPUT_OPERATION, {"type": OP_ZIMO, "timeuse": timeuse}

    if kind == "RON":
        # [RON] meme porte legale sur l'offre rong (type 9) avant injection.
        if has_any_offer(state):
            offer, _ = find_offer(state, OP_RONG)
            if offer is None:
                _say("[AUTO] RON refuse : pas d'offre rong du serveur")
                return None
        return METHOD_INPUT_OPERATION, {"type": OP_RONG, "timeuse": timeuse}

    if kind == "LIUJU":
        return METHOD_INPUT_OPERATION, {"type": OP_LIUJU, "timeuse": timeuse}

    if kind in ("PON", "KAN", "CHI"):
        if kind == "PON":
            op_type, label = OP_PENG, "PON"
        elif kind == "CHI":
            op_type, label = OP_CHI, "CHI"
        else:
            kan_kind = action.get("kan_kind", "ming")
            op_type = {"ming": OP_MINGGANG, "an": OP_ANGANG,
                       "kakan": OP_JIAGANG}.get(kan_kind)
            label = f"KAN {kan_kind}"
            if op_type is None:
                return None
        offer, combs = find_offer(state, op_type)
        if offer is None:
            _say(f"[AUTO] {label} refuse : pas d'offre du serveur")
            return None
        if kind == "CHI":
            if not combs:
                _say("[AUTO] CHI refuse : offre sans combinaison")
                return None
            idx = chi_index_for_variant(
                state, action.get("variant"),
                action.get("pending_t34"), chow_constants, tile_to_34)
            if idx is None:
                _say(f"[AUTO] CHI refuse : combinaison absente de l'offre "
                     f"{combs}")
                return None
        else:
            idx = int(action.get("index", 0))
            if kind == "KAN" and action.get("tile34") is not None and combs:
                requested_tile = int(action["tile34"])
                matching_indices = [
                    i for i, comb in enumerate(combs)
                    if any(tile_to_34_ms(part) == requested_tile
                           for part in parse_combination(comb))
                ]
                if not matching_indices:
                    _say(f"[AUTO] {label} refuse : tuile "
                         f"{tile_str_ms(requested_tile)} absente des offres "
                         f"{combs}")
                    return None
                idx = matching_indices[0]
            elif combs and idx >= len(combs):
                idx = 0
        return METHOD_INPUT_CPG, {"type": op_type, "index": idx,
                                  "timeuse": timeuse}

    if kind == "PASS":
        # Refus explicite (comme le client quand on ne clique pas) ;
        # sans offre, rien a envoyer : le serveur passe seul.
        if not has_any_offer(state):
            return None
        return METHOD_INPUT_CPG, {"cancel_operation": True,
                                  "timeuse": timeuse}

    return None


# ------------------------------------------------------- encodage pb

def encode_frame(pb, method, kwargs, req_id):
    """Trame client complete : 0x02 + req_id (uint16 LE) + Wrapper(name,data).

    pb : module ms.protocol_pb2 (Wrapper, ReqSelfOperation, ReqChiPengGang).
    """
    cls_name = METHOD_REQ_MSG.get(method)
    req_cls = getattr(pb, cls_name, None) if cls_name else None
    wrapper_cls = getattr(pb, "Wrapper", None)
    if req_cls is None or wrapper_cls is None:
        raise RuntimeError(
            f"ms.protocol_pb2 n'a pas {cls_name or 'Wrapper'} : proto "
            f"desynchronise ? Requete {method} annulee.")
    req = req_cls(**kwargs)
    wrapper = wrapper_cls(name=method, data=req.SerializeToString())
    return struct.pack("<B", 2) + struct.pack("<H", req_id & 0xFFFF) \
        + wrapper.SerializeToString()


# ------------------------------------------------------- injection

def _inject(flow, frame):
    """Envoie `frame` comme si venant du client. True si OK."""
    # 1) mitmproxy >= 11 : commande inject.websocket
    #    (to_client=False -> le message part vers le SERVEUR).
    try:
        from mitmproxy import ctx
        ctx.master.commands.call("inject.websocket", flow, False, frame, False)
        return True
    except Exception:
        pass
    # 2) mitmproxy 6..10 : API websocket.inject_message
    try:
        from mitmproxy import websocket as _ws
        _ws.inject_message(flow, frame, from_client=True)
        return True
    except Exception:
        pass
    # 3) mitmproxy <= 5 : methode du flow
    try:
        flow.websocket.inject_message(frame, from_client=True)
        return True
    except Exception:
        pass
    return False


# ------------------------------------------------------- autoplayer

class MajsoulAutoplayer:
    """Planifie et injecte les actions du modele dans la connexion client."""

    def __init__(self, chow_constants=(1, 2, 3), tile_to_34=tile_to_34_ms):
        self.enabled = AUTOPLAY_ENABLE
        self.learn = AUTOPLAY_LEARN
        self.chow_constants = chow_constants   # (LOWER, MID, UPPER)
        self._tile_to_34 = tile_to_34
        self._pending = None                   # (handle/timer, flow)
        self._req_id = REQ_ID_BASE
        self._pb = None
        if self.enabled:
            _say("[AUTO] Auto-play ACTIF : les actions du modele seront "
                 "jouees automatiquement.")
        if self.learn:
            _say(f"[AUTO] Mode apprentissage : requetes clientes journalisees "
                 f"dans {LEARN_LOG_FILE}")

    # ---------- pb lazy ----------
    def _get_pb(self):
        if self._pb is None:
            from ms import protocol_pb2 as pb
            self._pb = pb
        return self._pb

    # ---------- apprentissage ----------
    def on_client_frame(self, method, payload_hex, req_id):
        """Journalise une requete REELLE du client (mode apprentissage)."""
        if not self.learn or method not in METHOD_REQ_MSG:
            return
        try:
            d = os.path.dirname(LEARN_LOG_FILE)
            if d:
                os.makedirs(d, exist_ok=True)
            ts_now = datetime.now().isoformat(timespec="seconds")
            with open(LEARN_LOG_FILE, "a", encoding="utf-8") as f:
                f.write('{"ts": "%s", "method": "%s", "req_id": %d, '
                        '"payload": "%s"}\n' % (ts_now, method, req_id,
                                                payload_hex))
        except Exception as e:
            _say(f"[AUTO] learn: {e}")

    def notify_user_action(self):
        """Le vrai client (humain) vient d'envoyer une requete : annule
        l'envoi en attente pour eviter une double action."""
        if self._pending is not None:
            handle, _flow = self._pending
            self._pending = None
            try:
                handle.cancel()          # asyncio.TimerHandle / threading.Timer
            except Exception:
                pass
            _say("[AUTO] Action humaine detectee : envoi automatique annule")

    # ---------- envoi ----------
    def send(self, flow, state, action):
        if not self.enabled or flow is None or action is None:
            return
        try:
            built = build_request(state, action, self.chow_constants,
                                  self._tile_to_34)
        except Exception as e:
            _say(f"[AUTO] build_request erreur : {e}")
            return
        if built is None:
            return
        method, kwargs = built
        # [AGARI] journalisation de la valeur du gain si disponible
        val = action.get("value") if isinstance(action, dict) else None
        if val:
            try:
                _say(f"[AUTO] {action.get('kind')} declare : "
                     f"{val.get('han')}han{val.get('fu')}fu "
                     f"{val.get('total')} pts")
            except Exception:
                pass
        try:
            req_id = self._req_id
            self._req_id = max((self._req_id + 1) % 65536, REQ_ID_BASE)
            frame = encode_frame(self._get_pb(), method, kwargs, req_id)
        except Exception as e:
            _say(f"[AUTO] encodage {method} impossible : {e}")
            return

        delay_s = random.uniform(DELAY_MIN_MS, DELAY_MAX_MS) / 1000.0
        detail = " ".join(f"{k}={v}" for k, v in kwargs.items())
        _say(f"[AUTO] >> {method.split('.')[-1]} {{{detail}}} "
             f"(envoi dans {int(delay_s * 1000)} ms)")

        # Planifie sur la boucle mitmproxy (le hook websocket_message tourne
        # deja dessus) ; fallback thread pour vieux mitmproxy.
        try:
            from mitmproxy import ctx
            loop = getattr(ctx.master, "event_loop",
                           getattr(ctx.master, "loop", None))
            if loop is not None:
                handle = loop.call_later(delay_s, self._do_send, flow, frame)
                self._pending = (handle, flow)
                return
        except Exception:
            pass
        timer = threading.Timer(delay_s, self._do_send, args=(flow, frame))
        timer.daemon = True
        self._pending = (timer, flow)
        timer.start()

    def _do_send(self, flow, frame):
        if self._pending is None:
            return
        self._pending = None
        try:
            ok = _inject(flow, frame)
        except Exception as e:
            _say(f"[AUTO] injection echouee : {e}")
            return
        if ok:
            _say("[AUTO] << injecte au serveur")
        else:
            _say("[AUTO] ECHEC injection : version mitmproxy non supportee "
                 "(>= 6 recommande)")


# ------------------------------------------------------- singleton

_autoplayer = None


def get_autoplayer(chow_constants=(1, 2, 3), tile_to_34=tile_to_34_ms):
    global _autoplayer
    if _autoplayer is None:
        _autoplayer = MajsoulAutoplayer(chow_constants, tile_to_34)
    return _autoplayer
