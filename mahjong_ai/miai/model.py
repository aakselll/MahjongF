"""Modèles MIAI : agent FTT (politique) + critiqueur central Q.

Architecture réseau : Field-Time Transformer (mahjong_ai.v2.ftt,
réimplémentation fidèle de Fan & Farina, arXiv 2611.35759) :

  * agent  : FTT -> lecture défausse par le champ MAIN (34 logits) et
    appels par le champ GLOBAL (4 logits : pass/opt1/opt2/opt3) ;
  * critiqueur : FTT séparé (comme marvel CentralCritic, output_mode
    'qvalue') -> Q(s,a,p) pour chaque candidat a et chaque joueur p
    (paiement futur attendu de p) : Q défausse (34,4) lu sur le champ MAIN,
    Q appels (4,4) lu sur le champ GLOBAL.

Conventions d'actions (alignées sur le moteur GameEnv, envs/multi_agent) :

  HEAD_DISCARD=0 : candidats = 34 tuiles (slots 0..33 du vecteur paddé A=34)
  HEAD_RIICHI=1  : (pass, yes)  -> slots 0..1 de head_calls
  HEAD_CHOW=2    : (pass, lower, mid, upper) -> slots 0..3 de head_calls
  HEAD_PONG=3    : (pass, yes) -> slots 0..1
  HEAD_KONG=4    : (pass, yes) -> slots 0..1
  RON            : toujours oui, jamais de ligne de décision.

Tout le pipeline RL travaille sur le vecteur paddé A=34 : les lignes
d'appel copient leurs 0..3 candidats dans les slots 0..3 et masquent le
reste — les pertes PG/KL et le GAE de marvel s'appliquent alors verbatim.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from mahjong_ai.v2.ftt import (FTTConfig, FTTPolicy, FTTBlock, _RMS,
                               K_FIELDS, F_HAND, GLOBAL_FIELD, TOK_NONE)

A_MAX = 34                       # taille paddée de l'espace d'action
N_CALL_CAND = 4                  # candidats max d'une décision d'appel

HEAD_DISCARD, HEAD_RIICHI, HEAD_CHOW, HEAD_PONG, HEAD_KONG = 0, 1, 2, 3, 4
N_HEADS = 5
N_PLAYERS = 4

# logit head_calls par type de décision : index des candidats utilisés
CALL_CAND_N = {HEAD_RIICHI: 2, HEAD_CHOW: 4, HEAD_PONG: 2, HEAD_KONG: 2}


# ------------------------------------------------------------------ config -- #
@dataclass
class MIAIConfig:
    """Hyperparamètres = défauts du papier FTT (Appendix C) recette marvel
    (marvel/config.py), adaptés au riichi. mikiri : « recipe similar to the
    default hyperparameters in the FTT paper »."""

    # ---- modèle FTT (défauts v2/ftt.py, papier Table 2 Hanabi-ish) ----
    d: int = 256
    layers: int = 8
    heads: int = 8
    window: int = 48
    dff: int = 512
    critic_layers: int = 0          # 0 = même profondeur que l'agent

    # ---- VRPO (marvel TrainConfig/PPOConfig/VRPOConfig + papier) ----
    base_lr: float = 4.0e-4
    gae_lambda: float = 0.95
    discount_gamma: float = 1.0     # récompense terminale non escomptée
    clip_coef: float = 0.2          # papier FTT (clip PPO)
    reg_coef: float = 0.02          # kappa : pénalité KL inverse (KL(pi||u))
    policy_epochs: int = 4          # agent_epoch
    critic_epochs: int = 4          # aux_epoch
    mini_batches: int = 4
    replay_buffer_scale: int = 16   # marvel: 64 (A100) ; 16 = GPU 8-12 Go
    replay_device: str = 'cuda'
    qvalue_huber_delta: float = 10.0

    # ---- optimiseur (marvel OptimizerConfig) ----
    use_muon: bool = True
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    muon_momentum: float = 0.95
    weight_decay: float = 1e-2
    grad_max_norm: float = 1.0

    # ---- schedules (marvel ScheduleConfig) ----
    lr_stable_iterations: int = 500
    reg_stable_iterations: int = 500
    agent_lr_decay_power: float = 1.0
    critic_lr_decay_power: float = 0.5
    clip_decay_power: float = 1.0
    reg_decay_power: float = 0.5

    # ---- fusion EMA (papier : 0.999 ; 0.0 = copie, défaut doudizhu) ----
    ema_beta: float = 0.999

    # ---- rollout self-play ----
    games_per_iteration: int = 64
    workers: int = 0                # 0 = cpu_count()-1 borné [1,8]
    temperature: float = 1.0
    seed: int = 0

    # ---- récompenses ----
    reward_mode: str = 'round'      # 'round' (paiements + uma) | 'place'
    payment_scale: float = 1.0      # raw_round_rewards déjà /1000 moteur
    uma: tuple = (0.045, 0.015, -0.015, -0.045)   # profil mikiri_b (pt)
    uma_scale: float = 1.0

    # ---- évaluation ----
    eval_games: int = 64
    eval_interval: int = 50
    checkpoint_interval: int = 50

    def critic_depth(self) -> int:
        return self.critic_layers if self.critic_layers > 0 else self.layers


def stable_decay_scale(*, stable_iterations: int, iteration: int,
                       decay_power: float) -> float:
    """Schedule marvel : min(stable/iter, 1) ** power (trainer.py)."""
    if iteration <= 0:
        raise ValueError(f"iteration doit être positive ; {iteration}")
    if stable_iterations < 0:
        raise ValueError(f"stable_iterations doit être >= 0 ; {stable_iterations}")
    if decay_power < 0.0:
        raise ValueError(f"decay_power doit être >= 0 ; {decay_power}")
    return min(stable_iterations / iteration, 1.0) ** decay_power


def compute_schedule(cfg: MIAIConfig, iteration: int) -> dict:
    """Schedules par itération (marvel trainer.py::_compute_agent_schedule)."""
    lr_s = stable_decay_scale(stable_iterations=cfg.lr_stable_iterations,
                              iteration=iteration,
                              decay_power=cfg.agent_lr_decay_power)
    cr_s = stable_decay_scale(stable_iterations=cfg.lr_stable_iterations,
                              iteration=iteration,
                              decay_power=cfg.critic_lr_decay_power)
    cl_s = stable_decay_scale(stable_iterations=cfg.lr_stable_iterations,
                              iteration=iteration,
                              decay_power=cfg.clip_decay_power)
    rg_s = stable_decay_scale(stable_iterations=cfg.reg_stable_iterations,
                              iteration=iteration,
                              decay_power=cfg.reg_decay_power)
    return {'agent_lr': cfg.base_lr * lr_s,
            'critic_lr': cfg.base_lr * cr_s,
            'clip_coef': cfg.clip_coef * cl_s,
            'reg_coef': cfg.reg_coef * rg_s,
            'lr_scale': lr_s, 'critic_lr_scale': cr_s,
            'clip_scale': cl_s, 'reg_scale': rg_s}


# ------------------------------------------------------------------- init -- #
def _orthogonal_init(module: nn.Module, std: float = 1.0) -> nn.Module:
    """Init marvel (model/trainable.py::_init_module) : embedding normal,
    poids >=2D orthogonaux, biais nuls."""
    if isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=std)
    else:
        w = getattr(module, 'weight', None)
        if w is not None:
            if w.ndim >= 2:
                nn.init.orthogonal_(w, gain=std)
            else:
                nn.init.normal_(w, mean=0.0, std=std)
        if getattr(module, 'bias', None) is not None:
            nn.init.zeros_(module.bias)
    return module


def _group_params_for_wd(module: nn.Module):
    """Split Muon / AdamW (marvel model/trainable.py) : Muon = matrices,
    hors embeddings/normes/biais et hors paramètres marqués no_wd."""
    wd_params, no_wd_params = [], []
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        lower = name.lower()
        use_wd = (not getattr(param, '_no_weight_decay', False)
                  and param.dim() >= 2
                  and not name.endswith('bias')
                  and 'norm' not in lower
                  and 'embed' not in lower
                  and 'field_emb' not in lower)
        (wd_params if use_wd else no_wd_params).append(param)
    return wd_params, no_wd_params


def configure_optimizer(module: nn.Module, *, lr: float,
                        cfg: MIAIConfig):
    """Muon (matrices) + AdamW (embeddings/têtes/biais/normes), marvel."""
    from mahjong_ai.miai.optim import Muon, MultiOptimizer
    wd_params, no_wd_params = _group_params_for_wd(module)
    if cfg.use_muon and wd_params:
        muon = Muon(wd_params, lr=lr, momentum=cfg.muon_momentum,
                    weight_decay=cfg.weight_decay,
                    adamw_beta1_for_rms_match=cfg.adam_beta1)
        if not no_wd_params:
            return muon
        adamw = torch.optim.AdamW([{'params': no_wd_params,
                                    'weight_decay': 0.0}],
                                  lr=lr, betas=(cfg.adam_beta1,
                                                cfg.adam_beta2))
        return MultiOptimizer({'muon': muon, 'adamw': adamw})
    return torch.optim.AdamW(
        [{'params': wd_params, 'weight_decay': cfg.weight_decay},
         {'params': no_wd_params, 'weight_decay': 0.0}],
        lr=lr, betas=(cfg.adam_beta1, cfg.adam_beta2))


# ------------------------------------------------------------------ agent -- #
class MIAIAgent(nn.Module):
    """Politique FTT + utilitaires rollout (cache KV par siège) et
    construction des probabilités paddées A=34.

    Poids réseau = mahjong_ai.v2.ftt.FTTPolicy (testé, inférence
    incrémentale vérifiée par test_v2_ftt.py)."""

    def __init__(self, cfg: MIAIConfig | None = None):
        super().__init__()
        cfg = cfg or MIAIConfig()
        self.cfg = cfg
        fcfg = FTTConfig(d=cfg.d, layers=cfg.layers, heads=cfg.heads,
                         window=cfg.window, dff=cfg.dff,
                         readout_discard=A_MAX, readout_calls=N_CALL_CAND)
        self.net = FTTPolicy(fcfg)
        for m in self.net.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                _orthogonal_init(m)          # gain 1.0, recette marvel
        # têtes de sortie : gain faible (marvel _build_output_proj std 0.01)
        _orthogonal_init(self.net.head_discard, std=0.01)
        _orthogonal_init(self.net.head_calls, std=0.01)
        self._caches: list | None = None

    # ---- entraînement : séquences complètes --------------------------------
    def forward_grid(self, tokens: torch.Tensor, slot_mask: torch.Tensor):
        """tokens (B,T,K,S) int64, slot_mask (B,T,K,S) -> logits paddés.
        Renvoie (logits_discard (B,T,34), logits_calls (B,T,4))."""
        out = self.net(tokens, slot_mask)
        return out['discard'], out['calls']

    @staticmethod
    def probs_padded(logits_discard: torch.Tensor, logits_calls: torch.Tensor,
                     head_ids: torch.Tensor, avail_weights: torch.Tensor,
                     temperature: float = 1.0) -> torch.Tensor:
        """Probabilités paddées A=34 par ligne.

        logits_discard (B,T,34), logits_calls (B,T,4), head_ids (B,T),
        avail_weights (B,T,34) 0/1 (légalité, paddée). Lignes discard :
        softmax 34 tuiles ; lignes d'appel : softmax des N candidats du
        type (2 ou 4) placés dans les slots 0..N-1, zéro ailleurs."""
        NEG = -1e4
        B, T = head_ids.shape
        probs = torch.zeros(B, T, A_MAX, device=logits_discard.device,
                            dtype=torch.float32)
        is_disc = (head_ids == HEAD_DISCARD)
        # ---- défausses ----
        ld = logits_discard / temperature
        ld = ld.masked_fill(avail_weights <= 0, NEG)
        pd = torch.softmax(ld.float(), dim=-1)
        probs = torch.where(is_disc.unsqueeze(-1), pd, probs)
        # ---- appels : logits 4 -> paddés A=34, candidats du type ----
        type_n = torch.zeros(B, T, device=logits_calls.device)
        for h, n in CALL_CAND_N.items():
            type_n = torch.where((head_ids == h).to(type_n.device),
                                 torch.full_like(type_n, float(n)), type_n)
        lc_pad = torch.full((B, T, A_MAX), NEG,
                            device=logits_calls.device,
                            dtype=logits_calls.dtype)
        lc_pad[:, :, :N_CALL_CAND] = logits_calls / temperature
        cand = torch.arange(A_MAX, device=lc_pad.device).view(1, 1, -1)
        lc_pad = lc_pad.masked_fill(
            (cand >= type_n.unsqueeze(-1)) | (avail_weights <= 0), NEG)
        pc = torch.softmax(lc_pad.float(), dim=-1)
        probs = torch.where((~is_disc).unsqueeze(-1), pc, probs)
        # légalité stricte : zéro hors slots légaux (sécurité)
        probs = probs * avail_weights.float()
        return probs

    # ---- rollout : cache KV par siège ---------------------------------------
    def init_rollout(self, n_seats: int = 4, device: str = 'cpu') -> None:
        """Un cache KV indépendant par siège (fragments = manches :
        réinitialisés à chaque nouvelle manche par reset_rollout)."""
        self._caches = []
        self._seat_pos = [0] * n_seats
        for _ in range(n_seats):
            self.net.init_cache(batch=1, device=device)
            self._caches.append(self.net._cache)
            self.net._cache = None

    def reset_rollout(self) -> None:
        """Nouvelle manche : vide tous les caches (frontière d'épisode —
        jamais d'attention à travers la frontière)."""
        if not self._caches:
            return
        n = len(self._caches)
        dev = self._caches[0][0][0]['k'].device
        self.init_rollout(n, device=dev)

    @torch.no_grad()
    def step_seat(self, seat: int, tokens: torch.Tensor,
                  slot_mask: torch.Tensor, temperature: float = 1.0):
        """Un pas de décision pour `seat` : tokens (K,S) int64, slot_mask
        (K,S). Renvoie (logits_discard (34,), logits_calls (4,)) numpy —
        le collector masque/sample selon le type de requête."""
        if not torch.is_tensor(tokens):
            tokens = torch.as_tensor(np.asarray(tokens),
                                     dtype=torch.long)
            slot_mask = torch.as_tensor(np.asarray(slot_mask),
                                        dtype=torch.float32)
        if tokens.ndim == 2:
            tokens = tokens.unsqueeze(0)          # (1,K,S)
            slot_mask = slot_mask.unsqueeze(0)
        self.net._cache = self._caches[seat]
        self.net._t = self._seat_pos[seat]
        out = self.net.step(tokens, slot_mask)
        self._seat_pos[seat] = self.net._t
        return (out['discard'][0].float().cpu().numpy(),
                out['calls'][0].float().cpu().numpy())

    # ---- rollout batché (anneau KV partagé, serveur d'inférence) -----------
    def init_rollout_batch(self, n_seats: int, device: str = 'cpu') -> None:
        """Cache anneau batché pour `n_seats` lignes (serveur d'inférence
        centralisé). Les lignes remplacent les caches per-seat : NE PAS
        mélanger avec init_rollout/step_seat."""
        self.net.init_cache_ring(int(n_seats), device=device)
        self._ring_n = int(n_seats)
        self._seat_pos = [0] * int(n_seats)

    def reset_rollout_batch(self, seats=None) -> None:
        """Nouvelle manche pour les lignes données (toutes par défaut) :
        pos -> sentinelle, compteurs de pas à zéro."""
        n = getattr(self, '_ring_n', 0)
        if not n:
            return
        rows = list(range(n)) if seats is None else [int(s) for s in seats]
        dev = self.net._ring['pos'].device
        self.net.reset_ring_rows(torch.tensor(rows, device=dev))
        for r in rows:
            self._seat_pos[r] = 0

    @torch.no_grad()
    def step_batch(self, requests):
        """Un pas batché pour plusieurs sièges (équivalent exact de
        step_seat par requête, vérifié par test d'équivalence).

        requests : liste de (seat, tokens (K,S) np.int32, slot_mask
        (K,S) np.float32), sièges distincts. Renvoie [(logits_d (34,),
        logits_c (4,)), ...] numpy dans l'ordre des requêtes."""
        n = self._ring_n
        dev = self.net._ring['pos'].device
        seats = [int(r[0]) for r in requests]
        if len(set(seats)) != len(seats):
            raise ValueError("step_batch : sièges en double dans le lot")
        if not requests:
            return []
        tok0 = np.asarray(requests[0][1])
        S = int(tok0.shape[-1])
        tok_full = torch.full((n, K_FIELDS, S), TOK_NONE, dtype=torch.long,
                              device=dev)
        mk_full = torch.zeros((n, K_FIELDS, S), dtype=torch.float32,
                              device=dev)
        for seat, tk, mk in requests:
            tok_full[seat] = torch.as_tensor(np.asarray(tk),
                                             dtype=torch.long).to(dev)
            mk_full[seat] = torch.as_tensor(np.asarray(mk),
                                            dtype=torch.float32).to(dev)
        rows = torch.tensor(seats, dtype=torch.long, device=dev)
        t_rows = torch.tensor([self._seat_pos[s] for s in seats],
                              dtype=torch.long, device=dev)
        t_full = torch.tensor(self._seat_pos, dtype=torch.long, device=dev)
        out = self.net.step_ring(tok_full, mk_full, rows, t_rows, t_full)
        for s in seats:
            self._seat_pos[s] += 1
        ld = out['discard'].float().cpu().numpy()
        lc = out['calls'].float().cpu().numpy()
        return [(ld[i], lc[i]) for i in range(len(requests))]

    # ---- chargement ---------------------------------------------------------
    def state_dict_grid(self) -> dict:
        return self.net.state_dict()

    def load_grid_state(self, sd: dict, strict: bool = True) -> None:
        self.net.load_state_dict(sd, strict=strict)


# -------------------------------------------------------------- critiqueur -- #
class MIAICritic(nn.Module):
    """Critiqueur central Q (marvel CentralCritic, output_mode='qvalue') :
    FTT séparé -> Q(s,a,p) = paiement futur attendu du joueur p si le
    siège décideur prend l'action a. Lecture défausse sur le champ MAIN
    (34,4) et appels sur le champ GLOBAL (4,4)."""

    def __init__(self, cfg: MIAIConfig | None = None):
        super().__init__()
        cfg = cfg or MIAIConfig()
        self.cfg = cfg
        fcfg = FTTConfig(d=cfg.d, layers=cfg.critic_depth(),
                         heads=cfg.heads, window=cfg.window, dff=cfg.dff,
                         readout_discard=A_MAX * N_PLAYERS,
                         readout_calls=N_CALL_CAND * N_PLAYERS)
        self.net = FTTPolicy(fcfg)
        for m in self.net.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                _orthogonal_init(m)
        _orthogonal_init(self.net.head_discard, std=0.01)
        _orthogonal_init(self.net.head_calls, std=0.01)

    def qvalues(self, tokens: torch.Tensor, slot_mask: torch.Tensor,
                head_ids: torch.Tensor):
        """-> q_disc (B,T,34,4), q_call (B,T,4,4) float32."""
        out = self.net(tokens, slot_mask)
        B, T = head_ids.shape
        q_disc = out['discard'].float().view(B, T, A_MAX, N_PLAYERS)
        q_call = out['calls'].float().view(B, T, N_CALL_CAND, N_PLAYERS)
        return q_disc, q_call

    @staticmethod
    def q_padded(q_disc: torch.Tensor, q_call: torch.Tensor,
                 head_ids: torch.Tensor) -> torch.Tensor:
        """Q paddé (B,T,34,4) : lignes discard -> q_disc ; lignes d'appel ->
        q_call dans les slots 0..3, -1e4 ailleurs (hors candidats)."""
        is_disc = (head_ids == HEAD_DISCARD).unsqueeze(-1).unsqueeze(-1)
        q_pad = torch.where(is_disc, q_disc, torch.zeros_like(q_disc))
        is_call = (head_ids != HEAD_DISCARD).unsqueeze(-1).unsqueeze(-1)
        # q_call (B,T,4,4) -> (B,T,34,4) avec -1e4 sur les slots 4..33
        fill = torch.full_like(q_disc, -1e4)
        fill[:, :, :N_CALL_CAND, :] = q_call
        q_pad = torch.where(is_call, fill, q_pad)
        return q_pad


def save_checkpoint(path, *, cfg: MIAIConfig, agent: MIAIAgent,
                    critic: MIAICritic | None = None, extra: dict | None = None):
    """Checkpoint MIAI : config + poids agent (+ critiqueur)."""
    ck = {'format': 'miai_v1',
          'config': vars(cfg) if not isinstance(cfg, dict) else dict(cfg),
          'agent': agent.state_dict_grid()}
    if critic is not None:
        ck['critic'] = critic.net.state_dict()
    if extra:
        ck.update(extra)
    torch.save(ck, path)


def load_agent_checkpoint(path, device='cpu') -> tuple[MIAIConfig, MIAIAgent,
                                                       dict]:
    """Charge un checkpoint miai_v1 -> (cfg, agent, extra)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get('format') != 'miai_v1':
        raise SystemExit(f"{path}: checkpoint miai_v1 attendu "
                         f"(format={ck.get('format')})")
    cfg = MIAIConfig(**{k: v for k, v in ck['config'].items()
                        if k in MIAIConfig.__dataclass_fields__})
    agent = MIAIAgent(cfg)
    agent.load_grid_state(ck['agent'], strict=True)
    agent.to(device)
    return cfg, agent, {k: v for k, v in ck.items()
                        if k not in ('format', 'config', 'agent')}


__all__ = ["MIAIConfig", "MIAIAgent", "MIAICritic", "A_MAX", "N_CALL_CAND",
           "HEAD_DISCARD", "HEAD_RIICHI", "HEAD_CHOW", "HEAD_PONG",
           "HEAD_KONG", "N_HEADS", "N_PLAYERS", "CALL_CAND_N",
           "stable_decay_scale", "compute_schedule", "configure_optimizer",
           "save_checkpoint", "load_agent_checkpoint"]
