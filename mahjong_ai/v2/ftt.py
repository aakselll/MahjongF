"""Field-Time Transformer (FTT) adapté au riichi mahjong.

Réimplémentation fidèle de Fan & Farina, « Field-Time Transformers:
Universal Model Architecture for Imperfect-Information Games by Structured
Attention » (arXiv 2611.35759), §3 :

  * champs LOCAUX + champ GLOBAL : chaque pas de décision t donne un vecteur
    par champ — somme des embeddings des tokens du champ (eq. 3.1) + ancrage
    de champ p_k ;
  * L blocs, chacun : attention TEMPORIELLE causale fenêtrée (W derniers pas
    du même champ, RoPE) -> attention de CHAMP (tous les champs du pas t) ->
    FFN SwiGLU par champ ; RMSNorm en pré-norme ;
  * cache KV par sous-couche temporelle -> inférence incrémentale pas à pas
    au coût d'un LSTM (le papier le garantit, les tests le vérifient) ;
  * lecture d'action par champ (eq. 3.5) : les 34 défausses lisent le champ
    MAIN, les 4 appels lisent le champ GLOBAL (méta).

Champs riichi (K=11) :
  0 main          1 rivière soi     2-4 rivières P1-P3 (relatif)
  5 melds soi     6-8 melds P1-P3   9 dora    10 méta (global)

Tokenisation : event × tuile × drapeaux (event ∈ {0..10}, tuile 0..33,
aka, tsumogiri/flag) -> vocab 11×37×4. Le FieldRecorder transforme une
trace d'événements en grille (T, K, S) — voir aussi features.V2State pour
l'alimentation depuis le moteur.

Entraînement : le papier utilise VRPO (clip 0.2 + pénalité KL inverse
κ=0.02, λ=0.95, récompense terminale non escomptée, Muon+Adam, EMA 0.999)
sur des fragments qui démarrent au milieu d'un épisode avec la mémoire
portée, sans gradient dans la mémoire, jamais d'attention à travers la
frontière d'épisode — la boucle rl3 est compatible (fragments = updates,
cache reconstruit par manche). Voir LISEZMOI_V2.md.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------------ champs -- #
F_HAND, F_RSELF = 0, 1
F_RP1, F_RP2, F_RP3 = 2, 3, 4
F_MSELF, F_MP1, F_MP2, F_MP3 = 5, 6, 7, 8
F_DORA, F_META = 9, 10
K_FIELDS = 11
GLOBAL_FIELD = F_META

E_NONE, E_DAHI, E_TSUMO, E_CHI, E_PON, E_KAN, E_RIICHI, E_DORA, \
    E_SCORE, E_WIND, E_HONBA = range(11)
N_EVENTS = 11
N_TILES = 34
VOCAB = N_EVENTS * (N_TILES + 3) * 4      # tuile + none + fin ; 2 drapeaux


def tok(event: int, tile: int, aka: bool = False, flag: bool = False) -> int:
    return ((event * (N_TILES + 3) + tile) * 2 + int(aka)) * 2 + int(flag)


TOK_NONE = tok(E_NONE, N_TILES)

_CACHE_NEG = -(1 << 40)        # pos sentinelle : toujours hors fenêtre


class FieldRecorder:
    """Construit la grille (T, K, S_max) de tokens : `begin_step()` ouvre le
    pas, `add(field, event, tile, aka, flag)` empile un slot, `end_step()`
    le clôt. Les champs sans slot reçoivent TOK_NONE."""
    def __init__(self):
        self.rows: list[list[list[int]]] = []

    def begin_step(self) -> None:
        self.rows.append([[] for _ in range(K_FIELDS)])

    def add(self, field: int, event: int, tile: int,
            aka: bool = False, flag: bool = False) -> None:
        self.rows[-1][field].append(tok(event, tile, aka, flag))

    def end_step(self) -> None:
        pass

    def grid(self):
        """(tokens int64 (T, K, S), slot_mask (T, K, S)) numpy."""
        import numpy as np
        T = len(self.rows)
        S = max(1, max((len(sl) for row in self.rows for sl in row),
                       default=1))
        tk = np.full((T, K_FIELDS, S), TOK_NONE, np.int64)
        mk = np.zeros((T, K_FIELDS, S), np.float32)
        for t, row in enumerate(self.rows):
            for k, sl in enumerate(row):
                for j, id_ in enumerate(sl):
                    tk[t, k, j] = id_
                    mk[t, k, j] = 1.0
        return tk, mk


# --------------------------------------------------------------- attention -- #
_ROPE_INV: dict = {}           # cache (dh, device) -> inv  [fix ringvec v1]


def _rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """RoPE : x (..., T, dh) ; pos indices absolus, 1-D (T,) OU de forme
    broadcastable vers x[..., T] (ex. (B,1,1) pour un pas par ligne).
    Rotation par paires sur la dernière dimension, cos/sin broadcastés sur
    les dims de tête."""
    dh = x.shape[-1]
    key = (dh, str(x.device))
    inv = _ROPE_INV.get(key)
    if inv is None:
        inv = 1.0 / (10000 ** (torch.arange(0, dh, 2, device=x.device,
                                            dtype=torch.float32) / dh))
        _ROPE_INV[key] = inv
    ang = pos.to(x.device, torch.float32).unsqueeze(-1) * inv
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


class TemporalAttention(nn.Module):
    """Attention causale fenêtrée le long du temps, par champ, avec RoPE.
    Entrée (B, T, K, d) — le temps est la séquence, les champs sont batch."""
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def _split(self, x: torch.Tensor):
        """(B, T, K, d) -> (B, K, h, T, dh)."""
        B, T, K, d = x.shape
        return x.view(B, T, K, self.h, self.dh).permute(0, 2, 3, 1, 4)

    def _merge(self, y: torch.Tensor):
        """(B, K, h, T, dh) -> (B, T, K, d)."""
        B, K, h, T, dh = y.shape
        return y.permute(0, 3, 1, 2, 4).reshape(B, T, K, h * dh)

    def forward(self, x, window: int):               # (B, T, K, d)
        B, T, K, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        pos = torch.arange(T, device=x.device)
        q = _rope(self._split(q), pos)               # (B,K,h,T,dh)
        k = _rope(self._split(k), pos)
        v = self._split(v)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)
        t_ = torch.arange(T, device=x.device)
        caus = (t_.view(T, 1) >= t_.view(1, T))
        wind = (t_.view(T, 1) - t_.view(1, T)) < window
        att = att.masked_fill(~(caus & wind).view(1, 1, 1, T, T), -1e4)
        att = att.softmax(-1)
        return self.out(self._merge(att @ v))


class FieldAttention(nn.Module):
    """Self-attention entre les K champs, à chaque pas."""
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor):          # (B, T, K, d)
        B, T, K, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B * T, K, self.h, self.dh).transpose(1, 2)
        k = k.view(B * T, K, self.h, self.dh).transpose(1, 2)
        v = v.view(B * T, K, self.h, self.dh).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v)
        y = att.transpose(1, 2).reshape(B, T, K, d)
        return self.out(y)


class SwiGLU(nn.Module):
    def __init__(self, d: int, dff: int):
        super().__init__()
        self.w1 = nn.Linear(d, dff, bias=False)
        self.w3 = nn.Linear(d, dff, bias=False)
        self.w2 = nn.Linear(dff, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class FTTBlock(nn.Module):
    def __init__(self, d, heads, dff, window):
        super().__init__()
        self.window = window
        self.n1, self.n2, self.n3 = nn.ModuleList(_RMS() for _ in range(3))
        self.att_t = TemporalAttention(d, heads)
        self.att_f = FieldAttention(d, heads)
        self.ffn = SwiGLU(d, dff)

    def forward(self, x):                         # (B, T, K, d)
        x = x + self.att_t(self.n1(x), self.window)
        x = x + self.att_f(self.n2(x))
        x = x + self.ffn(self.n3(x))
        return x


class _RMS(nn.Module):
    def __init__(self):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True).clamp_min(1e-6)) * self.g


# ------------------------------------------------------------------ modèle -- #
class FTTConfig:
    def __init__(self, d=256, layers=8, heads=8, window=48, dff=512,
                 readout_discard=34, readout_calls=4):
        self.d, self.layers, self.heads = d, layers, heads
        self.window, self.dff = window, dff
        self.readout_discard, self.readout_calls = readout_discard, readout_calls


class FTTPolicy(nn.Module):
    """FTT complet : grille (B, T, K, S) -> logits défausse + appels."""
    def __init__(self, cfg: FTTConfig | None = None):
        super().__init__()
        cfg = cfg or FTTConfig()
        self.cfg = cfg
        self.emb = nn.Embedding(VOCAB, cfg.d)
        self.field_emb = nn.Embedding(K_FIELDS, cfg.d)
        self.blocks = nn.ModuleList(FTTBlock(cfg.d, cfg.heads, cfg.dff,
                                             cfg.window)
                                    for _ in range(cfg.layers))
        self.norm = _RMS()
        self.head_discard = nn.Linear(cfg.d, cfg.readout_discard, bias=True)
        self.head_calls = nn.Linear(cfg.d, cfg.readout_calls, bias=True)

    def _embed(self, tokens: torch.Tensor, slot_mask: torch.Tensor):
        e = self.emb(tokens)                          # (B,T,K,S,d)
        m = slot_mask.unsqueeze(-1)
        x = (e * m).sum(dim=3)                        # somme des slots (eq. 3.1)
        pos_ids = torch.arange(K_FIELDS, device=tokens.device)
        return x + self.field_emb(pos_ids).view(1, 1, K_FIELDS, -1)

    def forward(self, tokens, slot_mask):
        """tokens (B,T,K,S) int64 ; slot_mask (B,T,K,S) {0,1}."""
        x = self._embed(tokens, slot_mask)            # (B,T,K,d)
        for b in self.blocks:
            x = b(x)
        x = self.norm(x)
        h_hand = x[:, :, F_HAND]
        h_meta = x[:, :, GLOBAL_FIELD]
        return {'discard': self.head_discard(h_hand),       # (B,T,34)
                'calls': self.head_calls(h_meta)}           # (B,T,4)

    # ---- inférence incrémentale (cache KV) -------------------------------- #
    @torch.no_grad()
    def init_cache(self, batch: int = 1, device='cpu'):
        dh = self.cfg.d // self.cfg.heads
        self._cache = [
            [{'k': torch.zeros(batch, self.cfg.heads, 0, dh, device=device),
              'v': torch.zeros(batch, self.cfg.heads, 0, dh, device=device),
              'pos': torch.zeros(batch, 0, device=device, dtype=torch.long)}
             for _ in range(K_FIELDS)]
            for _ in range(self.cfg.layers)]
        self._t = 0

    @torch.no_grad()
    def step(self, tokens, slot_mask):
        """Un pas : tokens (B,K,S), slot_mask (B,K,S) -> mêmes sorties au
        pas t que forward (vérifié par test_v2_ftt.py, test T2)."""
        B = tokens.shape[0]
        dh = self.cfg.d // self.cfg.heads
        e = self.emb(tokens) * slot_mask.unsqueeze(-1)
        x = e.sum(dim=2)                              # (B,K,d)
        pos_ids = torch.arange(K_FIELDS, device=tokens.device)
        x = x + self.field_emb(pos_ids).view(1, K_FIELDS, -1)
        t_cur = torch.full((B, 1, 1), self._t, device=tokens.device,
                           dtype=torch.long)
        for li, blk in enumerate(self.blocks):
            h = blk.n1(x).unsqueeze(1)                # (B,1,K,d)
            q, k, v = blk.att_t.qkv(h).chunk(3, dim=-1)
            q_s = blk.att_t._split(q)                 # (B,K,h,1,dh)
            k_s = blk.att_t._split(k)
            v_s = blk.att_t._split(v)
            W = blk.window
            for kk in range(K_FIELDS):
                c = self._cache[li][kk]
                qk = _rope(q_s[:, kk], torch.tensor([self._t]))   # (B,h,1,dh)
                kc = _rope(k_s[:, kk], torch.tensor([self._t]))
                ck = torch.cat([c['k'], kc], dim=2)   # (B,h,Tc+1,dh)
                cv = torch.cat([c['v'], v_s[:, kk]], dim=2)
                cp = torch.cat([c['pos'], t_cur[:, 0]], dim=1)
                rel = self._t - cp                    # (B,Tc+1)
                att = (qk @ ck.transpose(-2, -1)) / math.sqrt(dh)
                att = att.masked_fill(((rel < 0) | (rel >= W)).view(B, 1, 1, -1),
                                      -1e4).softmax(-1)
                y = (att @ cv).transpose(1, 2).reshape(B, -1)   # (B,d)
                x[:, kk] = x[:, kk] + blk.att_t.out(y)
                # fenêtre glissante : garder les W-1 derniers + le courant
                n = cp.shape[1]
                keep = slice(max(0, n - (W - 1)), None)
                c['k'] = ck[:, :, keep]
                c['v'] = cv[:, :, keep]
                c['pos'] = cp[:, keep]
            x = x + blk.att_f(blk.n2(x.unsqueeze(1))).squeeze(1)
            x = x + blk.ffn(blk.n3(x.unsqueeze(1))).squeeze(1)
        self._t += 1
        x = self.norm(x)
        return {'discard': self.head_discard(x[:, F_HAND]),
                'calls': self.head_calls(x[:, GLOBAL_FIELD])}

    # ---- inférence incrémentale batchée (anneau KV, multi-sièges) --------- #
    # Cache à capacité fixe W par ligne : le slot j = t % W est réécrit à
    # chaque pas ; les slots périmés gardent un pos tel que rel >= W (ou la
    # sentinelle) -> masqués par la MÊME règle que step(). L'ensemble des
    # clés attendues est donc identique à step() : la variante batchée est
    # exactement équivalente (test d'équivalence dédié).

    @torch.no_grad()
    def init_cache_ring(self, batch: int, device='cpu') -> None:
        dh = self.cfg.d // self.cfg.heads
        L = self.cfg.layers
        self._ring = {
            'k': torch.zeros(L, K_FIELDS, batch, self.cfg.heads,
                             self.cfg.window, dh, device=device),
            'v': torch.zeros(L, K_FIELDS, batch, self.cfg.heads,
                             self.cfg.window, dh, device=device),
            'pos': torch.full((batch, self.cfg.window), _CACHE_NEG,
                              device=device, dtype=torch.long)}
        self._ring_batch = batch

    @torch.no_grad()
    def reset_ring_rows(self, rows: torch.Tensor) -> None:
        """Nouvelle manche pour les lignes données : pos -> sentinelle
        (jamais d'attention à travers la frontière d'épisode)."""
        self._ring['pos'][rows] = _CACHE_NEG

    @torch.no_grad()
    def step_ring(self, tokens: torch.Tensor, slot_mask: torch.Tensor,
                  rows: torch.Tensor, t_rows: torch.Tensor,
                  t_full: torch.Tensor):
        """Pas incrémental batché sur TOUTES les lignes du cache anneau.

        tokens/slot_mask : (B_all,K,S) — les lignes sans requête portent
        TOK_NONE / masque nul (sortie ignorée) ; rows : (Breq,) indices des
        lignes à avancer ; t_rows : (Breq,) positions absolues de ces
        lignes ; t_full : (B_all,) positions de toutes les lignes (RoPE et
        masque ; sortie ignorée hors requêtes).

        Écriture du k/v courant AVANT l'attention : le slot réécrit
        (t % W) ne peut contenir qu'un pos périmé (rel >= W) ou la
        sentinelle — l'ensemble des clés attendues reste identique à
        step(). Renvoie {'discard' (Breq,34), 'calls' (Breq,4)}.

        [fix ringvec v1] version vectorisée : les boucles par champ (11
        écritures + 11 attentions par couche) sont remplacées par UNE
        écriture d'anneau et UNE attention einsum tous champs confondus
        par couche ; pos/masque de fenêtre calculés une fois par pas.
        Mathématiquement identique (test_ftt_ring.py : PASS) — environ
        10x moins de lancements de kernels, ce qui domine le coût d'un
        pas batché sur GPU Windows."""
        B = tokens.shape[0]
        dh = self.cfg.d // self.cfg.heads
        e = self.emb(tokens) * slot_mask.unsqueeze(-1)
        x = e.sum(dim=2)                              # (B,K,d)
        pos_ids = torch.arange(K_FIELDS, device=tokens.device)
        x = x + self.field_emb(pos_ids).view(1, K_FIELDS, -1)
        W = self.cfg.window
        slot_cur = (t_rows % W)                       # (Breq,)
        ring = self._ring
        # pos écrit UNE fois pour toutes les couches : le masque de
        # fenêtre (rel < 0 | rel >= W) est identique d'une couche à
        # l'autre ; les écritures k/v ne consultent jamais pos.
        ring['pos'][rows, slot_cur] = t_rows
        rel = t_full.view(B, 1) - ring['pos']         # (B,W)
        bad = ((rel < 0) | (rel >= W)).view(1, B, 1, -1)   # (1,B,1,W)
        for li, blk in enumerate(self.blocks):
            h = blk.n1(x).unsqueeze(1)                # (B,1,K,d)
            q, k, v = blk.att_t.qkv(h).chunk(3, dim=-1)
            q_s = blk.att_t._split(q)                 # (B,K,h,1,dh)
            k_s = blk.att_t._split(k)
            v_s = blk.att_t._split(v)
            # 1. écriture anneau vectorisée : (Breq,K,h,dh) d'un coup
            #    (indexation avancée dims 1,3 -> résultat (Breq,K,h,dh))
            kc = _rope(k_s[:, :, :, 0, :], t_full.view(B, 1, 1))  # (B,K,h,dh)
            ring['k'][li][:, rows, :, slot_cur] = kc[rows]
            ring['v'][li][:, rows, :, slot_cur] = v_s[rows, :, :, 0, :]
            # 2. attention q sur l'anneau, TOUS les champs d'un coup :
            #    att[k,b,h,w] = q[b,k,h]·k_ring[k,b,h,w] / sqrt(dh)
            qk = _rope(q_s[:, :, :, 0, :], t_full.view(B, 1, 1))  # (B,K,h,dh)
            att = torch.einsum('bkhd,kbhwd->kbhw', qk, ring['k'][li]) \
                / math.sqrt(dh)                       # (K,B,h,W)
            att = att.masked_fill(bad, -1e4).softmax(-1)
            y = torch.einsum('kbhw,kbhwd->bkhd', att, ring['v'][li])
            # (B,K,h,dh) -> (B,K,d) ordre h-major, out partagé entre champs
            x = x + blk.att_t.out(y.reshape(B, K_FIELDS, -1))
            x = x + blk.att_f(blk.n2(x.unsqueeze(1))).squeeze(1)
            x = x + blk.ffn(blk.n3(x.unsqueeze(1))).squeeze(1)
        x = self.norm(x)[rows]                        # (Breq,K,d)
        return {'discard': self.head_discard(x[:, F_HAND]),
                'calls': self.head_calls(x[:, GLOBAL_FIELD])}
