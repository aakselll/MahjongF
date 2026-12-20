"""[MIAI] Adaptateur Mikiri (Miai Mahjong) pour le sniffer Mahjong Soul.

Branche le modele Miai/Mikiri (FTT, auto-play RL, arXiv 2611.35759) dans le
sniffer : chaque action serveur Majsoul est traduite en evenements MJAI,
fed au moteur Mikiri (lib native libmikiri_c), et les options classees
(top_k) + la table de risque par tuile (tile_danger) sont affichees a
chaque decision, en complement de la policy Suphx du sniffer.

Prerequis (bundle miai_engine/, voir LISEZMOI-MIAI.md) :
    miai_engine/libmikiri_c.dll                     (moteur, release win-x64)
    miai_engine/models/riichi-4p-2612.safetensors   (modele 4 joueurs)
    mahjong_ai/mikiri/                              (binding ctypes vendu, MIT)

Variables d'environnement :
    MIAI_ENABLE : "1" pour activer (defaut "0" — sniffer inchange sinon)
    MIAI_LIB    : chemin de la lib native
                  (defaut : <racine>/miai_engine/libmikiri_c.dll)
    MIAI_MODEL  : chemin du modele
                  (defaut : <racine>/miai_engine/models/riichi-4p-2612.safetensors)
    MIAI_BOT    : bot mikiri A/B/C/H (defaut "B", placement equilibre)
    MIAI_TOPK   : nb d'options affichees (defaut 6)
    MIAI_DANGER : "1" (defaut) affiche la table de risque par tuile

Lectures empiriques utilisees :
    - risque(tile) = 1 - probs[classe 0] moyenné sur les 3 adversaires
      (classes tile_danger non documentees ; classe 0 = 1.0 sur un etat
      ou tout est sur) — lecture a recalibrer si besoin ;
    - aux fenetres d'appel, Mikiri ne renvoie un top_k que quand LUI-MEME
      revendique (sinon acted=false, pas d'options) : on l'affiche tel quel.

Resynchronisation : tout refus du moteur (desynchro MJAI) reconstruit la
session et rejoue TOUTE la manche depuis start_kyoku — l'etat ne peut pas
deriver de facon permanente.

Licences : moteur + binding MIT (Mikiri, nanomena) ; modele Miai Model
License 1.0 (voir Licenses/ du bundle). Fichiers vendus tels quels.
"""
import os
import time
from collections import Counter

N_TILES = 34

MIAI_ENABLE = os.environ.get("MIAI_ENABLE", "0") == "1"
MIAI_BOT = os.environ.get("MIAI_BOT", "B").strip() or "B"
MIAI_TOPK = int(os.environ.get("MIAI_TOPK", "6"))
MIAI_DANGER = os.environ.get("MIAI_DANGER", "1") == "1"

_RED_136 = {16: "5mr", 52: "5pr", 88: "5sr"}
_HONORS = ["E", "S", "W", "N", "P", "F", "C"]


def tile136_to_mjai(t):
    """Tuile Majsoul (id 0-135, rouges 16/52/88) -> chaine MJAI."""
    if t is None:
        return None
    try:
        t = int(t)
    except (TypeError, ValueError):
        return None
    if not 0 <= t <= 135:
        return None
    if t in _RED_136:
        return _RED_136[t]
    typ = t // 4
    if typ < 27:
        return f"{typ % 9 + 1}{'mps'[typ // 9]}"
    return _HONORS[typ - 27]


def _t34_str(idx):
    """Tuile 0-33 -> chaine lisible pour l'affichage."""
    if not 0 <= idx < 34:
        return "?"
    if idx < 27:
        return f"{idx % 9 + 1}{'mps'[idx // 9]}"
    return _HONORS[idx - 27]


def tile34_to_mjai(idx):
    """Tuile 0-33 -> chaine MJAI (les 5 ne sont jamais rouges ici)."""
    if not 0 <= idx < 34:
        return None
    if idx < 27:
        return f"{idx % 9 + 1}{'mps'[idx // 9]}"
    return _HONORS[idx - 27]


def mjai_type(s):
    """Chaine MJAI ('5mr','1m','E'...) -> type 0-33 (pour les tris)."""
    if s in _RED_136:
        return {"5mr": 4, "5pr": 13, "5sr": 22}[s]
    if len(s) >= 2 and s[-1] in "mps":
        return {"m": 0, "p": 9, "s": 18}[s[-1]] + int(s[:-1]) - 1
    return 27 + _HONORS.index(s)


def _danger_of(td):
    """tile_danger moteur -> {type34: risque 1-P(classe 0), moy. adversaires}.

    p[physical, opponent, class] ; index physique 0-33 = types ordinaires
    (les 3 copies rouges sont aux index 34-36, meme type -> moyennes de
    toutes les occurrences du type).
    """
    if not td:
        return None
    try:
        import numpy as np
        p = np.asarray(td["probs"], dtype=np.float64).reshape(
            td["physical_tiles"], td["opponents"], td["classes"])
        safe = p[:34, :, 0].mean(axis=1)          # P(classe 0) par type
        risk = 1.0 - safe
        return risk
    except Exception:
        return None


class _FeedError(RuntimeError):
    """Refus moteur sur un evenement : porte l'event pour rejeu apres resync."""

    def __init__(self, event):
        super().__init__(f"feed refuse pour {event.get('type')}")
        self.event = event


class MiaiEngine:
    """Session MJAI Mikiri pilotee par les trames serveur Majsoul."""

    def __init__(self):
        self.enabled = MIAI_ENABLE
        self._handle = None
        self._lib = None
        self._sess = None
        self._loaded = False
        self._load_error = None
        self.reset_round()

    # ------------------------------------------------------------ chargement
    def warmup(self, say):
        """Charge lib + modele une fois pour toutes (banniere au demarrage)."""
        if not self.enabled or self._loaded:
            return
        t0 = time.time()
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        lib_path = os.environ.get(
            "MIAI_LIB", os.path.join(root, "miai_engine", "libmikiri_c.dll"))
        model_path = os.environ.get(
            "MIAI_MODEL",
            os.path.join(root, "miai_engine", "models",
                         "riichi-4p-2612.safetensors"))
        try:
            from mahjong_ai.mikiri import MikiriLibrary
            self._lib = MikiriLibrary(lib_path)
            self._handle = self._lib.load_file(model_path)
            info = self._handle.info
            self._loaded = True
            say(f"[MIAI] moteur OK ({time.time() - t0:.1f}s) : "
                f"bot={MIAI_BOT} top_k={MIAI_TOPK} "
                f"FTT L{info.layers} w{info.width} "
                f"actions={info.actions} sha={info.model_sha256[:8].hex()}")
        except Exception as e:
            self._load_error = str(e)
            self.enabled = False
            say(f"[MIAI] DESACTIVE (chargement impossible) : {e}")
            say(f"[MIAI] MIAI_LIB={lib_path}")
            say(f"[MIAI] MIAI_MODEL={model_path}")

    # -------------------------------------------------------------- manche
    def reset_round(self):
        self._meta = None              # meta ActionNewRound
        self._flushed = False
        self._my_seat = None
        self._my_hand_raw = []         # tuiles brutes connues (ids 0-135)
        self._my_extra = Counter()     # tuiles NewRound > 13 (variante dealer)
        self._events = []              # events MJAI emis cette manche
        self._doras_emitted = 0
        self._last_draw = {}           # seat -> tuile brute (tsumogiri fallback)
        self._last_dahai = None        # (seat, tuile mjai) pour les appels
        self._pending = []             # events MJAI en attente de flush
        self._retry = []               # events refuses en attente de rejeu
        self._expect = None            # evenement attendu (diagnostic tour)
        self.last_analysis = None      # dernier acted=True

    def _say(self, msg):
        from datetime import datetime
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"[{ts}] {msg}", flush=True)

    # ----------------------------------------------------------- evenements
    def on_frame(self, action_name, data, state):
        """Point d'entree : une trame serveur Majsoul (action deja decodee).

        Ordre d'appel dans le sniffer : AVANT GameState.handle.
        """
        if not self.enabled or not self._loaded or not isinstance(data, dict):
            return
        try:
            self._on_frame(action_name, data, state)
        except _FeedError as e:
            self._say(f"[MIAI] desynchro ({e}) -> resynchronisation")
            try:
                self._resync()
                self._retry.append(e.event)
                while self._retry:
                    self._feed(self._retry.pop(0))
            except Exception as e2:
                self._say(f"[MIAI] resynchronisation impossible : {e2}")
                self.enabled = False
        except Exception as e:
            self._say(f"[MIAI] erreur traduction ({e})")

    def _on_frame(self, action_name, data, state):
        if action_name == "ActionNewRound":
            self.reset_round()
            doras = [tile136_to_mjai(x) for x in (data.get("doras") or [])]
            self._meta = {
                "bakaze": ["E", "S", "W"][int(data.get("chang", 0) or 0)],
                "kyoku": int(data.get("ju", 0) or 0) + 1,
                "honba": int(data.get("ben", 0) or 0),
                "kyotaku": int(data.get("liqibang", 0) or 0),
                "scores": [int(s) for s in (data.get("scores") or [0, 0, 0, 0])],
                "dora_marker": doras[0] if doras else "1m",
                "n_doras_init": len(doras),
                "left": data.get("left_tile_count"),
            }
            raw = data.get("tiles") or []
            self._my_hand_raw = [int(t) for t in raw if tile136_to_mjai(t)]
            self._my_extra = Counter(self._my_hand_raw[13:])
            if getattr(state, "my_seat", None) is not None:
                self._my_seat = state.my_seat
                self._flush_start()
            return

        if self._meta is None:
            return                      # trames hors manche (lobby...)

        if "operation" in data and self._my_seat is None \
                and data.get("seat") is not None:
            # meme regle que le sniffer : operation = decisions LOCALES
            self._my_seat = int(data.get("seat"))
            self._flush_start()

        seat = data.get("seat")

        if action_name == "ActionDealTile":
            tile = data.get("tile")
            mj = tile136_to_mjai(tile)
            if seat is not None and mj is not None:
                self._last_draw[int(seat)] = int(tile)
                if self._flushed:
                    if int(seat) == self._my_seat and \
                            self._my_extra.get(int(tile), 0) > 0:
                        # tuile deja couverte par le tsumo du start_kyoku
                        self._my_extra[int(tile)] -= 1
                    else:
                        self._feed({"type": "tsumo", "actor": int(seat),
                                    "pai": mj})
            elif seat is not None and tile is None:
                self._feed({"type": "tsumo", "actor": int(seat), "pai": "?"})

        elif action_name == "ActionDiscardTile":
            mj = tile136_to_mjai(data.get("tile"))
            if seat is not None and mj is not None:
                seat = int(seat)
                evs = []
                if data.get("is_liqi"):
                    evs.append({"type": "reach", "actor": seat})
                moqie = data.get("moqie")
                if moqie is None:
                    moqie = (self._last_draw.get(seat) == data.get("tile"))
                evs.append({"type": "dahai", "actor": seat, "pai": mj,
                            "tsumogiri": bool(moqie)})
                self._feed(evs)
                self._last_dahai = (seat, mj)
                self._last_draw[seat] = None

        elif action_name == "ActionChiPengGang":
            raw = data.get("tiles") or []
            mj = [tile136_to_mjai(t) for t in raw]
            mj = [x for x in mj if x]
            if seat is not None and mj:
                seat = int(seat)
                # classification comme le sniffer : 3 identiques = pon,
                # suite = chi, 4 identiques = daiminkan (ids 16/52/88 ->
                # type via //4)
                vals = sorted(int(t) // 4 for t in raw)
                if len(mj) == 3 and vals[0] == vals[1] == vals[2]:
                    kind = "pon"
                elif (len(mj) == 3 and vals[1] == vals[0] + 1
                        and vals[2] == vals[1] + 1
                        and vals[0] < 27):
                    kind = "chi"
                else:
                    kind = "daiminkan"
                consumed = mj[1:]
                if kind == "chi":
                    # canonique : consommees trie par type croissant
                    consumed = sorted(consumed, key=mjai_type)
                target = self._last_dahai[0] if self._last_dahai else 0
                pai = self._last_dahai[1] if self._last_dahai else mj[0]
                self._feed({"type": kind, "actor": seat, "target": target,
                            "pai": pai, "consumed": consumed})
                self._last_draw[seat] = None

        elif action_name == "ActionAnGangAddGang":
            raw = data.get("tiles") or []
            if not raw and data.get("tile") is not None:
                raw = [data.get("tile")]
            mj = [tile136_to_mjai(t) for t in raw]
            mj = [x for x in mj if x]
            if seat is not None and mj:
                seat = int(seat)
                gt = str(data.get("type") or "").strip().lower()
                if gt in ("1", "kan", "ankan", "closed", "closed_kan") or \
                        (len(mj) == 4 and gt not in ("2", "add_gang", "kakan",
                                                     "shouminkan", "added",
                                                     "added_kan")):
                    self._feed({"type": "ankan", "actor": seat,
                                "consumed": mj})
                else:
                    # kakan : la tuile ajoutee = la derniere piochee si
                    # elle est dans le meld, sinon la premiere liste
                    added = tile136_to_mjai(self._last_draw.get(seat))
                    if added not in mj:
                        added = mj[0]
                    consumed = [x for x in mj if x != added] or mj[1:]
                    self._feed({"type": "kakan", "actor": seat,
                                "pai": added, "consumed": consumed[:3]})
                self._last_draw[seat] = None

        elif action_name == "ActionHule":
            who = int(data.get("who", 0) or 0)
            frm = data.get("fromWho", who)
            self._feed({"type": "hora", "actor": who, "from_whom": int(frm),
                        "pai": tile136_to_mjai(data.get("tile")) or "?"})
            self._feed({"type": "end_kyoku"})

        elif action_name in ("ActionLiuJu", "ActionNoTile"):
            self._feed({"type": "ryukyoku"})
            self._feed({"type": "end_kyoku"})

        # nouveaux indicateurs dora (kan revele) : liste complete sur la frame
        doras = data.get("doras") or []
        while self._flushed and len(doras) > self._doras_emitted:
            mj = tile136_to_mjai(doras[self._doras_emitted])
            if mj:
                self._feed({"type": "dora", "dora_marker": mj})
            self._doras_emitted += 1

    # ------------------------------------------------------------ session
    def _flush_start(self):
        """Construit start_kyoku des que my_seat est connu, rejoue l'attente."""
        if self._flushed or self._my_seat is None:
            return
        me = self._my_hand_raw
        if not me:
            return
        self._flushed = True
        tehais = [["?"] * 13 for _ in range(4)]
        tehais[self._my_seat] = [tile136_to_mjai(t) for t in me[:13]]
        start = {
            "type": "start_kyoku",
            "bakaze": self._meta["bakaze"],
            "kyoku": self._meta["kyoku"],
            "honba": self._meta["honba"],
            "kyotaku": self._meta["kyotaku"],
            "oya": self._meta["kyoku"] - 1,
            "scores": self._meta["scores"],
            "dora_marker": self._meta["dora_marker"],
            "tehais": tehais,
        }
        self._doras_emitted = self._meta["n_doras_init"]
        self._sess = self._handle.new_mjai_session(
            seat=self._my_seat, bot=MIAI_BOT, east_only=False,
            top_k=MIAI_TOPK)
        self._feed(start, _replay=True)
        for t in me[13:]:
            self._feed({"type": "tsumo", "actor": self._my_seat,
                        "pai": tile136_to_mjai(t)}, _replay=True)
        for ev in self._pending:
            self._feed(ev, _replay=True)
        self._pending = []

    def _feed(self, ev, _replay=False):
        if not self._flushed:
            if isinstance(ev, list):
                self._pending.extend(ev)
            else:
                self._pending.append(ev)
            return
        evs = ev if isinstance(ev, list) else [ev]
        for e in evs:
            try:
                r = self._sess.feed(e, with_outcome=True)
            except Exception:
                if _replay:
                    raise
                raise _FeedError(e) from None
            self._events.append(e)
            if not _replay:
                self._check_turn(e)
            if r.get("acted"):
                self._capture(e, r)

    def _check_turn(self, ev):
        """Diagnostic tour (warn only) : verifie tsumo/dahai contre la
        progression attendue ; les autres evenements (reach, dora, appels,
        fin de manche) ne sont pas verifies mais mettent a jour l'etat."""
        t, a = ev.get("type"), ev.get("actor")
        if self._expect is not None and t in ("tsumo", "dahai"):
            exp_t, exp_a = self._expect
            if (t, a) != (exp_t, exp_a):
                self._say(f"[MIAI] WARN tour inattendu : recu {t}/{a}, "
                          f"attendu {exp_t}/{exp_a} (frame Majsoul "
                          f"manquee ?) — options possiblement decalees")
        if t == "start_kyoku":
            self._expect = ("tsumo", ev.get("oya"))
        elif t == "tsumo":
            self._expect = ("dahai", a)
        elif t in ("reach", "pon", "chi", "daiminkan"):
            self._expect = ("dahai", a)
        elif t in ("ankan", "kakan"):
            self._expect = ("tsumo", a)          # pioche rinshan
        elif t == "dahai":
            if a is not None:
                self._expect = ("tsumo", (a + 1) % 4)
        # dora / hora / ryukyoku / end_kyoku : attente inchangee

    def _resync(self):
        """Reconstruit la session et rejoue TOUTE la manche (cache KV inclus)."""
        if self._sess is not None:
            self._sess.close()
            self._sess = None
        me = self._my_seat
        self._sess = self._handle.new_mjai_session(
            seat=me, bot=MIAI_BOT, east_only=False, top_k=MIAI_TOPK)
        self._expect = None
        for ev in self._events:
            self._sess.feed(ev, with_outcome=True)

    def _capture(self, trigger, result):
        ev = trigger if not isinstance(trigger, list) else trigger[-1]
        if ev.get("type") == "tsumo" and ev.get("actor") == self._my_seat:
            phase = "DISCARD"
        elif ev.get("type") == "dahai" and ev.get("actor") != self._my_seat:
            phase = "CALL"
        else:
            return                    # reach/echo : pas une nouvelle decision
        self.last_analysis = {
            "phase": phase,
            "top_k": result.get("top_k") or [],
            "danger": _danger_of(result.get("tile_danger")),
            "reply": result.get("reply"),
        }

    # ------------------------------------------------------------- rendu
    def render(self, state, phase):
        """Affiche les options MIAI au moment de la decision du sniffer."""
        if not self.enabled or not self._loaded:
            return
        an = self.last_analysis
        self.last_analysis = None
        if an is None or an["phase"] != phase:
            if phase == "CALL":
                self._say("[MIAI] aucune option d'appel (passe silencieux)")
            return
        rows = an["top_k"]
        if not rows:
            return
        self._say("[MIAI] options Mikiri :")
        for i, c in enumerate(rows[:MIAI_TOPK], 1):
            prob = c.get("prob", 0.0)
            mjai = c.get("mjai") or {}
            extra = ""
            if mjai.get("type") in ("dahai", "reach_dahai"):
                extra = f" -> {mjai.get('pai')}"
                extra += " (tsumogiri)" if mjai.get("tsumogiri") else ""
            elif mjai.get("type") in ("pon", "chi", "daiminkan", "kakan"):
                extra = (f" -> {mjai.get('pai')}+"
                         f"{','.join(mjai.get('consumed') or [])}")
            elif mjai.get("type") == "ankan":
                extra = f" -> {''.join(mjai.get('consumed') or [])}"
            self._say(f"[MIAI]   {i}. {c.get('label', '?')} "
                      f"{prob * 100:5.1f}%{extra}")
        if MIAI_DANGER and phase == "DISCARD" and an["danger"] is not None:
            risk = an["danger"]
            counts = getattr(state, "hand_counts", None)
            tiles = [t for t in range(34)
                     if counts is not None and counts[t] > 0]
            if not tiles:
                return
            ranked = sorted(tiles, key=lambda t: -risk[t])
            parts = [f"{_t34_str(t)} {risk[t]:.2f}" for t in ranked[:8]]
            self._say("[MIAI] risque deal-in main (1-P0, moy. adv) : "
                      + " | ".join(parts))


_engine = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = MiaiEngine()
    return _engine


def miai_warmup(say):
    if MIAI_ENABLE:
        get_engine().warmup(say)


def miai_on_frame(action_name, data, state):
    if MIAI_ENABLE:
        get_engine().on_frame(action_name, data, state)


def miai_render(state, phase):
    if MIAI_ENABLE:
        try:
            get_engine().render(state, phase)
        except Exception as e:
            print(f"[MIAI] erreur rendu : {e}", flush=True)
