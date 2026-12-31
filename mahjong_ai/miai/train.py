"""Entraînement VRPO MIAI — port fidèle de marvel/training/vrpo.py
(référence du papier FTT arXiv 2611.35759 ; mikiri : « recipe similar to
the default hyperparameters in the FTT paper »).

Boucle par itération (marvel exact) :

  1. COLLECTE self-play (collector.rollout_games) — sur GPU, mode SERVEUR :
     workers moteur-seul + forwards FTT batchés sur cache anneau KV (une
     ligne par siège actif) ; repli local CPU automatique sinon ;
  2. Q de ROLLOUT : critiqueur central figé -> Q paddé (B,T,34,4) ;
  3. insertion dans le replay cyclique (échelle 16x) ;
  4. ÉPOQUES POLITIQUE (4) x mini-batchs (4) : recalcul des probs agent,
     GAE-Q (gamma=1, lambda=0.95), surrogate PPO clippé (0.2) + kappa x
     KL(pi||uniforme), grad clip 1.0, Muon+AdamW ;
  5. ÉPOQUES CRITIQUEUR (4) : 1re époque sur le rollout frais, suivantes
     échantillonnées du replay ; cibles Q_lambda (Huber 10) optimisées,
     Q_td1 journalisé ;
  6. fusion EMA (beta 0.999) pour évaluation/export ;
  7. schedules : min(stable/iter)^power sur lr/clip/reg (défauts marvel) ;
  8. ÉVAL 2v2 : EMA vs politique figée (--eval-vs, défaut = --init-agent)
     aux sièges réels alternés (0,1)/(2,3) ; rank_ema < 2.500 = progrès
     mesurable (le self-play 4 sièges identiques reste à 2.500 par
     construction, il ne mesure rien).

Usage (PowerShell, depuis D:\\MahjongF) :

    python -m mahjong_ai.miai.train --init-agent checkpoints\\miai_sl\\agent.pt ^
        --out-dir checkpoints\\miai_vrpo --iterations 2000 --games-per-iter 64 ^
        --workers 12 --device cuda

Performance (bundle) :
  * AMP fp16 sur CUDA (--no-amp pour désactiver) : activations ~2x plus
    légères -> micro-batchs auto doublés (grad=16/eval=64 sur 6 Go) ;
  * serveur d'inférence batché pendant la collecte : le GPU ne reste plus
    inactif ; pool de workers PERSISTANT (plus de respawn ni de
    rechargement de modèle à chaque itération) ;
  * instrumentation : ligne [miai] timings it N (collecte / q_rollout /
    politique / critiqueur) + stats du serveur de collecte.

Mémoire GPU : tous les forwards sur le rollout sont découpés en
micro-batchs de fragments (--micro-batch, 0 = auto selon la VRAM ; en
cas de CUDA OOM le micro-batch est divisé par 2 automatiquement et la
phase concernée reprend à zéro). Sur une GPU < ~8 Go le replay cyclique
bascule automatiquement sur la RAM CPU. Astuce anti-fragmentation
(PowerShell, avant le lancement) :

    $env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from mahjong_ai.miai.buffer import (FIELD_SPECS, TrajectoryBuffer,
                                    pad_trajectories)
from mahjong_ai.miai.collector import rollout_games, shutdown_pool
from mahjong_ai.miai.gae import compute_gae_from_qvalue
from mahjong_ai.miai.losses import compute_clipped_pg_loss, \
    compute_qvalue_loss
from mahjong_ai.miai.model import (A_MAX, N_PLAYERS, MIAIAgent, MIAICritic,
                                   MIAIConfig, compute_schedule,
                                   configure_optimizer, load_agent_checkpoint,
                                   save_checkpoint)
from mahjong_ai.miai.optim import (ExponentialMovingAverageUpdater,
                                   apply_learning_rate)

_REPLAY_KEYS = ('num_steps', 'tokens', 'slot_mask', 'head_ids',
                'avail_weights', 'avail_probs', 'action_taken', 'rewards',
                'player_ids')

# CUDA OOM : torch.OutOfMemoryError (torch >= 2.0) ; alias sinon
_TORCH_OOM = getattr(torch, 'OutOfMemoryError', None)
if _TORCH_OOM is None:
    _TORCH_OOM = torch.cuda.OutOfMemoryError

_GradScaler = getattr(torch.amp, 'GradScaler', None)
if _GradScaler is None:
    _GradScaler = torch.cuda.amp.GradScaler


def _replay_bytes_per_trajectory(horizon: int) -> int:
    """Octets d'une trajectoire stockée dans le replay (cf. FIELD_SPECS).
    Tolère les variantes (tail, dtype) et (tail, dtype, fill)."""
    n = 4                                   # num_steps int32
    for spec in FIELD_SPECS.values():
        tail, dtype = spec[0], spec[1]      # indexation : arity-agnostique
        width = 1
        for s in tail:
            width *= int(s)
        n += int(horizon) * width * torch.empty((), dtype=dtype).element_size()
    return n


def _auto_micro_batches(device: torch.device,
                        amp: bool = False) -> dict[str, int]:
    """Fragments par forward GPU (un fragment = T=48 pas x K=11 champs x
    S=32 slots) : ~17 Mo transitoires d'embedding + ~55-70 Mo d'activations
    sauvegardées si grad (d=256, 8 couches). Avec AMP fp16 les activations
    sont ~2x plus légères -> micro-batchs doublés. Valeurs volontairement
    conservatrices : l'adaptation OOM ne fait que réduire, jamais agrandir."""
    if device.type != 'cuda':
        return {'grad': 16, 'eval': 48}
    total = torch.cuda.get_device_properties(device).total_memory
    if total >= 24e9:
        mb = {'grad': 128, 'eval': 512} if amp else {'grad': 64, 'eval': 256}
    elif total >= 12e9:
        mb = {'grad': 64, 'eval': 256} if amp else {'grad': 32, 'eval': 128}
    elif total >= 8e9:
        mb = {'grad': 32, 'eval': 128} if amp else {'grad': 16, 'eval': 64}
    else:
        mb = {'grad': 16, 'eval': 64} if amp else {'grad': 8, 'eval': 32}
    return mb


def _subset(rollout: dict[str, torch.Tensor],
            idx: torch.Tensor) -> dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in rollout.items()}


class VRPOTrainer:
    def __init__(self, cfg: MIAIConfig, *, out_dir: str, init_agent=None,
                 init_critic=None, resume: bool = True, device: str = 'auto',
                 horizon: int = 48, log_every: int = 1, micro_batch: int = 0,
                 replay_device: str | None = None, use_amp: bool = True,
                 timings: bool = True, eval_vs: str | None = None):
        self.cfg = cfg
        self.out_dir = out_dir
        self.horizon = int(horizon)
        self.log_every = int(log_every)
        self.timings = bool(timings)
        os.makedirs(out_dir, exist_ok=True)
        self.device = torch.device(
            device if device != 'auto'
            else ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.use_amp = bool(use_amp) and self.device.type == 'cuda'
        self.replay_device = torch.device(
            cfg.replay_device if torch.cuda.is_available()
            or cfg.replay_device == 'cpu' else 'cpu')

        # ---------- modèles ----------
        self.agent = MIAIAgent(cfg).to(self.device)
        self.agent_ema = MIAIAgent(cfg).to(self.device)
        self.critic = MIAICritic(cfg).to(self.device)
        if init_agent:
            _c, a, _x = load_agent_checkpoint(init_agent, device='cpu')
            self.agent.load_grid_state(a.state_dict_grid(), strict=True)
            print(f"[miai] agent initialisé depuis {init_agent}")
        if init_critic:
            ck = torch.load(init_critic, map_location='cpu',
                            weights_only=False)
            if 'critic' in ck:
                self.critic.net.load_state_dict(ck['critic'], strict=True)
                print(f"[miai] critiqueur initialisé depuis {init_critic}")

        # ---------- éval 2v2 (progrès mesurable) ----------
        # Défaut : la politique adverse = l'ancre SL (--init-agent). Le
        # rank EMA (2 sièges réels alternés vs 2 sièges de la référence)
        # descend sous 2.500 si l'agent progresse ; le self-play 4 sièges
        # identiques reste structurallement à 2.500 quel que soit le niveau.
        if eval_vs is None or eval_vs == 'auto':
            eval_vs = init_agent
        elif eval_vs in ('', 'off', 'none'):
            eval_vs = None
        self.eval_vs = eval_vs
        if self.eval_vs:
            ref = os.path.basename(self.eval_vs.replace('\\', '/'))
            print(f"[miai] eval 2v2 : EMA vs {ref} "
                  "(rank_ema < 2.500 = progrès)")

        self.agent_ema.load_grid_state(self.agent.state_dict_grid())
        for p in self.agent_ema.parameters():
            p.requires_grad_(False)
        self.ema = ExponentialMovingAverageUpdater(
            model=self.agent, merged_model=self.agent_ema,
            beta=cfg.ema_beta)

        self.agent_opt = configure_optimizer(self.agent, lr=cfg.base_lr,
                                             cfg=cfg)
        self.critic_opt = configure_optimizer(self.critic, lr=cfg.base_lr,
                                              cfg=cfg)

        self.collect_batch = 4 * cfg.games_per_iteration   # 4 fragments/manche
        # fragments réels par itération ≈ 4 sièges x ~5 manches (+ enchousen)
        self.collect_batch_estimate = cfg.games_per_iteration * 24
        if replay_device is not None:
            cfg.replay_device = replay_device
        replay_capacity = max(1, cfg.replay_buffer_scale
                              * self.collect_batch_estimate)
        if (self.replay_device.type == 'cuda' and self.device.type == 'cuda'):
            rb = replay_capacity * _replay_bytes_per_trajectory(self.horizon)
            if rb > 0.25 * torch.cuda.get_device_properties(
                    self.device).total_memory:
                print(f"[miai] replay ({rb / 2**30:.1f} Go) trop gros pour "
                      "la VRAM : buffer cyclique sur RAM CPU", flush=True)
                self.replay_device = torch.device('cpu')
        self.replay = TrajectoryBuffer(capacity=replay_capacity,
                                       device=self.replay_device,
                                       horizon=self.horizon)

        # micro-batchs GPU (forwards par tranches de fragments) + AMP
        self._mb = _auto_micro_batches(self.device, self.use_amp)
        if micro_batch > 0:
            self._mb = {'grad': int(micro_batch), 'eval': int(micro_batch)}
        self.scaler_pg = _GradScaler('cuda', enabled=self.use_amp)
        self.scaler_qv = _GradScaler('cuda', enabled=self.use_amp)
        print(f"[miai] micro-batch GPU : grad={self._mb['grad']} "
              f"eval={self._mb['eval']} fragments "
              f"(replay sur {self.replay_device.type}, "
              f"AMP={'fp16' if self.use_amp else 'off'})", flush=True)

        self.iteration = 0
        self.resume_from_state = resume

    # ------------------------------------------------------------------ #
    def _save(self) -> None:
        state = {'iteration': self.iteration,
                 'agent': self.agent.state_dict_grid(),
                 'agent_ema': self.agent_ema.state_dict_grid(),
                 'critic': self.critic.net.state_dict(),
                 'agent_opt': self.agent_opt.state_dict(),
                 'critic_opt': self.critic_opt.state_dict(),
                 'ema_last_iteration': self.ema.last_iteration,
                 'ema_total_weight': self.ema.total_weight,
                 'horizon': self.horizon}
        torch.save(state, os.path.join(self.out_dir, 'train_state.pt'))
        save_checkpoint(os.path.join(self.out_dir, 'agent.pt'),
                        cfg=self.cfg, agent=self.agent)
        save_checkpoint(os.path.join(self.out_dir, 'agent_ema.pt'),
                        cfg=self.cfg, agent=self.agent_ema,
                        extra={'source_iteration': self.iteration})

    def _resume(self) -> None:
        path = os.path.join(self.out_dir, 'train_state.pt')
        if not (self.resume_from_state and os.path.exists(path)):
            return
        ck = torch.load(path, map_location='cpu', weights_only=False)
        self.agent.load_grid_state(ck['agent'])
        self.agent_ema.load_grid_state(ck['agent_ema'])
        self.critic.net.load_state_dict(ck['critic'])
        self.agent_opt.load_state_dict(ck['agent_opt'])
        self.critic_opt.load_state_dict(ck['critic_opt'])
        self.iteration = int(ck['iteration'])
        self.ema.set_reference_iteration(int(ck['ema_last_iteration']))
        self.ema.total_weight = float(ck['ema_total_weight'])
        print(f"[miai] reprise à l'itération {self.iteration} ({path})")

    def _rollout_policy_path(self) -> str:
        path = os.path.join(self.out_dir, 'rollout_policy.pt')
        save_checkpoint(path, cfg=self.cfg, agent=self.agent)
        return path

    # ------------------------------------------------------------------ #
    def _autocast(self):
        """Contexte AMP fp16 (no-op sur CPU ou si --no-amp)."""
        return torch.amp.autocast('cuda', dtype=torch.float16,
                                  enabled=self.use_amp)

    def _finish_step(self, opt, scaler, params, max_norm: float) -> None:
        """Fin d'un pas d'optimiseur : unscale AMP -> clip -> step ->
        mise à jour de l'échelle (no-op propre si AMP désactivé)."""
        if scaler.is_enabled():
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, max_norm)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(params, max_norm)
            opt.step()

    # ------------------------------------------------------------------ #
    def _foreach_chunk(self, rows: torch.Tensor, kind: str, step,
                       restart=None) -> None:
        """Applique `step(tranche)` à `rows` (tensor 1D d'indices) par
        tranches <= micro-batch `kind` ('grad' ou 'eval').

        Sur CUDA OOM : vide le cache, divise le micro-batch par 2 et
        REPREND LE PARCOURS AU DÉBUT — `restart` purge l'accumulation de
        gradients partielle (sinon les grads du chunk qui a échoué
        seraient comptés deux fois)."""
        rows = rows.reshape(-1)
        i = 0
        while i < rows.shape[0]:
            size = min(self._mb[kind], int(rows.shape[0] - i))
            try:
                step(rows[i:i + size])
            except _TORCH_OOM:
                if self._mb[kind] <= 1:
                    raise
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
                self._mb[kind] = max(1, self._mb[kind] // 2)
                print(f"[miai] CUDA OOM -> micro-batch {kind} réduit à "
                      f"{self._mb[kind]} fragments", flush=True)
                if restart is not None:
                    restart()
                i = 0
                continue
            i += size

    # ------------------------------------------------------------------ #
    def run(self, total_iterations: int) -> None:
        cfg = self.cfg
        self._resume()
        self._save()            # rollout policy pour les workers
        rng = np.random.default_rng(cfg.seed)

        try:
            self._run_loop(total_iterations, rng)
        finally:
            shutdown_pool()     # pool persistant de collecte
        self._save()
        print("[miai] entraînement terminé", flush=True)

    def _run_loop(self, total_iterations: int, rng) -> None:
        cfg = self.cfg
        for it in range(self.iteration + 1, total_iterations + 1):
            t0 = time.time()
            sched = compute_schedule(cfg, it)
            apply_learning_rate(self.agent_opt, sched['agent_lr'])
            apply_learning_rate(self.critic_opt, sched['critic_lr'])

            # 1. collecte self-play (serveur batché GPU si CUDA) ----------
            t_a = time.perf_counter()
            fragments, summaries = rollout_games(
                self._rollout_policy_path(), cfg.games_per_iteration,
                workers=cfg.workers if cfg.workers > 0 else
                min(8, max(1, (os.cpu_count() or 2) - 1)),
                seed=cfg.seed + it, temperature=cfg.temperature,
                horizon=self.horizon, reward_mode=cfg.reward_mode,
                payment_scale=cfg.payment_scale, uma=cfg.uma,
                uma_scale=cfg.uma_scale, infer_device=self.device)
            t_collect = time.perf_counter() - t_a
            rollout = pad_trajectories(fragments, self.horizon,
                                       device=self.device)
            rollout = {k: v.to(self.device) for k, v in rollout.items()}
            B = int(rollout['num_steps'].shape[0])
            steps = int(rollout['num_steps'].sum())
            mini_batch_size = max(1, math.ceil(B / cfg.mini_batches))

            # 2. Q de rollout (critiqueur figé) — par tranches (VRAM) -------
            T_pad = int(rollout['head_ids'].shape[1])
            roll_q_pad = torch.zeros(B, T_pad, A_MAX, N_PLAYERS,
                                     device=self.device)
            t_a = time.perf_counter()

            def _q_eval_step(rows: torch.Tensor) -> None:
                mb = _subset(rollout, rows)
                with torch.no_grad():
                    with self._autocast():
                        qd, qc = self.critic.qvalues(
                            mb['tokens'].long(), mb['slot_mask'].float(),
                            mb['head_ids'])
                    roll_q_pad[rows] = MIAICritic.q_padded(
                        qd.float(), qc.float(), mb['head_ids'])

            self._foreach_chunk(torch.arange(B, device=self.device),
                                'eval', _q_eval_step)
            t_qroll = time.perf_counter() - t_a

            # 3. replay (par tranches si l'itération dépasse la capacité) --
            B_eff = B
            step = max(1, self.replay.capacity)
            for start in range(0, B, step):
                self.replay.add(_subset(rollout,
                                        torch.arange(start, min(start + step,
                                                                B),
                                                     device=self.device)))

            # 4. époques politique (micro-batchs + accumulation de grads) ----
            # NB : la normalisation z-score de l'avantage se fait par
            # micro-lot au lieu du mini-batch (adaptation mémoire) — même
            # échelle ~N(0,1), écart négligeable.
            pg_stats = {}
            t_a = time.perf_counter()
            for epoch in range(cfg.policy_epochs):
                indices = torch.randperm(B, device=self.device)
                for start in range(0, B, mini_batch_size):
                    mb_idx = indices[start:start + mini_batch_size]
                    mb_len = int(mb_idx.shape[0])

                    def _pg_step(rows: torch.Tensor) -> None:
                        mb = _subset(rollout, rows)
                        with self._autocast():
                            logits_d, logits_c = self.agent.forward_grid(
                                mb['tokens'].long(),
                                mb['slot_mask'].float())
                        probs_new = MIAIAgent.probs_padded(
                            logits_d.float(), logits_c.float(),
                            mb['head_ids'],
                            mb['avail_weights'].float(), temperature=1.0)
                        mb_q = roll_q_pad[rows]
                        with torch.no_grad():
                            gae = compute_gae_from_qvalue(
                                mb, mb_q, avail_probs_new=probs_new,
                                discount_gamma=cfg.discount_gamma,
                                gae_lambda=cfg.gae_lambda)
                        pg = compute_clipped_pg_loss(
                            mb, clip_coef=sched['clip_coef'],
                            avail_probs_new=probs_new,
                            player_advantage=gae.player_advantage)
                        loss = pg.pg_loss_mean + sched['reg_coef'] \
                            * pg.kl_unif_mean
                        # accumulation : pondération = part du mini-batch
                        (self.scaler_pg.scale(loss)
                         * (int(rows.shape[0]) / mb_len)).backward()
                        pg_stats.update(
                            {'pg_loss': float(pg.pg_loss_mean.detach()),
                             'clip_frac': float(pg.clip_frac),
                             'kl_unif': float(pg.kl_unif_mean.detach()),
                             'kl_ref': float(pg.kl_ref_mean.detach()),
                             'adv_mean': float(pg.adv_mean.detach()),
                             'adv_std': float(pg.adv_std.detach())})

                    self.agent_opt.zero_grad()
                    self._foreach_chunk(mb_idx, 'grad', _pg_step,
                                        restart=self.agent_opt.zero_grad)
                    self._finish_step(self.agent_opt, self.scaler_pg,
                                      self.agent.parameters(),
                                      cfg.grad_max_norm)
            t_pg = time.perf_counter() - t_a

            # 5. époques critiqueur — 1re sur le rollout frais, suivantes
            #    échantillonnées du replay cyclique (recette marvel) ;
            #    micro-batchs + accumulation de grads.
            collect_batch = {k: rollout[k].to(self.device)
                             for k in _REPLAY_KEYS}
            qv_stats = {}
            t_a = time.perf_counter()
            for aux_ep in range(cfg.critic_epochs):
                if aux_ep > 0 and len(self.replay) >= mini_batch_size:
                    src = {k: v.to(self.device) for k, v in
                           self.replay.sample(mini_batch_size).items()}
                else:
                    src = collect_batch
                total_trajs = int(src['num_steps'].shape[0])
                if total_trajs == 0:
                    break
                perm = torch.randperm(total_trajs, device=self.device)
                for start in range(0, total_trajs, mini_batch_size):
                    mb_idx = perm[start:start + mini_batch_size]
                    mb_len = int(mb_idx.shape[0])

                    def _qv_step(rows: torch.Tensor) -> None:
                        mb = _subset(src, rows)
                        with torch.no_grad(), self._autocast():
                            ld, lc = self.agent.forward_grid(
                                mb['tokens'].long(),
                                mb['slot_mask'].float())
                        probs_agent = MIAIAgent.probs_padded(
                            ld.float(), lc.float(), mb['head_ids'],
                            mb['avail_weights'].float())
                        with self._autocast():
                            qd, qc = self.critic.qvalues(
                                mb['tokens'].long(),
                                mb['slot_mask'].float(), mb['head_ids'])
                        q_pad = MIAICritic.q_padded(qd.float(), qc.float(),
                                                    mb['head_ids'])
                        with torch.no_grad():
                            gae = compute_gae_from_qvalue(
                                mb, q_pad, avail_probs_new=probs_agent,
                                discount_gamma=cfg.discount_gamma,
                                gae_lambda=cfg.gae_lambda)
                        qv = compute_qvalue_loss(
                            mb, q_pad, qvalue_lbd_true=gae.qvalue_lbd_true,
                            qvalue_td1_true=gae.qvalue_td1_true,
                            huber_delta=cfg.qvalue_huber_delta)
                        (self.scaler_qv.scale(qv.qv_lbd_loss_mean)
                         * (int(rows.shape[0]) / mb_len)).backward()
                        qv_stats.update(
                            {'qv_lbd': float(qv.qv_lbd_loss_mean.detach()),
                             'qv_td1': float(qv.qv_td1_loss_mean.detach())})

                    self.critic_opt.zero_grad()
                    self._foreach_chunk(mb_idx, 'grad', _qv_step,
                                        restart=self.critic_opt.zero_grad)
                    self._finish_step(self.critic_opt, self.scaler_qv,
                                      self.critic.parameters(),
                                      cfg.grad_max_norm)
            t_qv = time.perf_counter() - t_a

            # 6. EMA ----------------------------------------------------------
            self.ema.step(iteration=it)
            self.iteration = it

            # 7. logs / checkpoint / éval ------------------------------------
            ranks = np.array([s['mean_rank'] for s in summaries])
            dt = time.time() - t0
            if self.log_every and (it % self.log_every == 0):
                print(f"[iter {it:5d}] {dt:6.1f}s steps={steps} "
                      f"rank={ranks.mean():.3f} "
                      f"pg={pg_stats.get('pg_loss', 0):+.4f} "
                      f"clip={pg_stats.get('clip_frac', 0):.3f} "
                      f"kl_u={pg_stats.get('kl_unif', 0):.4f} "
                      f"kl_r={pg_stats.get('kl_ref', 0):.4f} "
                      f"adv={pg_stats.get('adv_mean', 0):+.3f}"
                      f"/{pg_stats.get('adv_std', 0):.3f} "
                      f"qv={qv_stats.get('qv_lbd', 0):.3f}/"
                      f"{qv_stats.get('qv_td1', 0):.3f} "
                      f"lr={sched['agent_lr']:.2e} "
                      f"clip={sched['clip_coef']:.3f} "
                      f"reg={sched['reg_coef']:.4f} "
                      f"replay={len(self.replay)}", flush=True)
                if self.timings:
                    print(f"[miai] timings it {it}: collecte={t_collect:.1f}s "
                          f"q_rollout={t_qroll:.1f}s "
                          f"politique={t_pg:.1f}s critiqueur={t_qv:.1f}s",
                          flush=True)
            if it % max(1, cfg.checkpoint_interval) == 0:
                self._save()
                torch.save(self.agent.state_dict_grid(),
                           os.path.join(self.out_dir,
                                        f'agent_iter{it:06d}.pt'))
                print(f"[miai] checkpoint itération {it} sauvegardé",
                      flush=True)
            if it % max(1, cfg.eval_interval) == 0 and cfg.eval_games > 0:
                self._evaluate(cfg.eval_games)

    # ------------------------------------------------------------------ #
    def _evaluate(self, n_games: int) -> None:
        path = os.path.join(self.out_dir, 'eval_policy.pt')
        save_checkpoint(path, cfg=self.cfg, agent=self.agent_ema)
        opp = self.eval_vs
        if opp is not None and not os.path.exists(opp):
            print(f"[miai] eval 2v2 : opposant introuvable ({opp}) -> "
                  "self-play seule")
            self.eval_vs = opp = None
        _, summaries = rollout_games(
            path, n_games,
            workers=max(2, min(4, self.cfg.workers or 4)),
            seed=self.cfg.seed + 777_000 + self.iteration,
            temperature=1e-6, horizon=self.horizon,
            reward_mode='round', payment_scale=0.0,
            uma=self.cfg.uma, uma_scale=0.0,
            infer_device=self.device, opponent_path=opp)
        if opp is None:
            # self-play 4 sièges identiques : mean_rank = 2.500 et
            # mean_score = 0 STRUCTURELLEMENT (somme des rangs = 10 par
            # partie, somme des scores = 0) — smoke test uniquement.
            ranks = np.array([s['mean_rank'] for s in summaries])
            scores = np.array([np.mean(s['scores']) / 1000.0
                               for s in summaries])
            print(f"[EVAL {self.iteration:5d}] mean_rank={ranks.mean():.3f} "
                  f"mean_score={scores.mean():+.1f}k "
                  f"dist={np.bincount(np.concatenate([s['ranks'] for s in summaries]), minlength=5)[1:5].tolist()}",
                  flush=True)
            return
        # 2v2 : rangs/points des sièges de la politique EMA uniquement.
        # Convention collector : partie game_id paire -> sièges réels
        # (0,1) = EMA ; impaire -> (2,3) = EMA. rank 1 = meilleur.
        ema_r, ema_s = [], []
        for s in summaries:
            a = (0, 1) if s['game_id'] % 2 == 0 else (2, 3)
            ema_r.extend(int(s['ranks'][i]) for i in a)
            ema_s.extend(float(s['scores'][i]) for i in a)
        ema_r = np.array(ema_r)
        ema_s = np.array(ema_s) / 1000.0
        dist = np.bincount(ema_r, minlength=5)[1:5].tolist()
        ref = os.path.basename(opp.replace('\\', '/'))
        print(f"[EVAL {self.iteration:5d}] 2v2 vs {ref}: "
              f"rank_ema={ema_r.mean():.3f} "
              f"score_ema={ema_s.mean():+.2f}k dist_ema={dist} "
              f"({len(summaries)} parties)", flush=True)


# -------------------------------------------------------------------- CLI -- #
def build_config(args) -> MIAIConfig:
    cfg = MIAIConfig()
    for k in ('d', 'layers', 'heads', 'window', 'dff', 'critic_layers',
              'base_lr', 'gae_lambda', 'discount_gamma', 'clip_coef',
              'reg_coef', 'policy_epochs', 'critic_epochs', 'mini_batches',
              'replay_buffer_scale', 'replay_device', 'qvalue_huber_delta',
              'use_muon', 'weight_decay', 'grad_max_norm', 'ema_beta',
              'games_per_iteration', 'temperature', 'seed', 'reward_mode',
              'payment_scale', 'uma_scale', 'eval_games', 'eval_interval',
              'checkpoint_interval', 'lr_stable_iterations',
              'reg_stable_iterations'):
        v = getattr(args, k, None)
        if v is not None:
            setattr(cfg, k, v)
    cfg.muon_momentum = 0.95
    return cfg


def main() -> None:
    p = argparse.ArgumentParser(
        description='Pipeline RL MIAI : VRPO sur FTT (recette papier FTT/'
                    'marvel), warm-start SL recommandé.')
    p.add_argument('--out-dir', default='checkpoints\\miai_vrpo')
    p.add_argument('--init-agent', default=None,
                   help='checkpoint SL miai_v1 (sl_pretrain.py) — warm-start')
    p.add_argument('--init-critic', default=None)
    p.add_argument('--no-resume', action='store_true')
    p.add_argument('--device', default='auto')
    p.add_argument('--micro-batch', dest='micro_batch', type=int, default=0,
                   help='fragments par forward GPU (0 = auto selon VRAM, '
                        'réduction auto /2 sur CUDA OOM)')
    p.add_argument('--no-amp', dest='use_amp', action='store_false',
                   help='désactive AMP fp16 (par défaut activé sur CUDA)')
    p.add_argument('--no-timings', dest='timings', action='store_false',
                   help='désactive la ligne [miai] timings par itération')
    p.add_argument('--replay-device', dest='replay_device',
                   choices=('cpu', 'cuda'), default=None,
                   help='device du replay cyclique (défaut : auto, CPU si '
                        'la VRAM est limite)')
    p.add_argument('--horizon', type=int, default=48)
    p.add_argument('--iterations', type=int, default=2000)
    p.add_argument('--games-per-iter', dest='games_per_iteration',
                   type=int, default=64)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--lr', dest='base_lr', type=float, default=None)
    p.add_argument('--clip', dest='clip_coef', type=float, default=None)
    p.add_argument('--reg', dest='reg_coef', type=float, default=None)
    p.add_argument('--layers', type=int, default=None)
    p.add_argument('--critic-layers', dest='critic_layers', type=int,
                   default=None)
    p.add_argument('--d', type=int, default=None)
    p.add_argument('--window', type=int, default=None)
    p.add_argument('--replay-scale', dest='replay_buffer_scale', type=int,
                   default=None)
    p.add_argument('--ema-beta', dest='ema_beta', type=float, default=None)
    p.add_argument('--reward-mode', choices=('round', 'place'), default=None)
    p.add_argument('--payment-scale', dest='payment_scale', type=float,
                   default=None)
    p.add_argument('--uma-scale', dest='uma_scale', type=float, default=None)
    p.add_argument('--eval-games', dest='eval_games', type=int, default=None)
    p.add_argument('--eval-interval', dest='eval_interval', type=int,
                   default=None)
    p.add_argument('--eval-vs', dest='eval_vs', default=None,
                   help="politique adverse figée pour l'éval 2v2 — défaut : "
                        "--init-agent (l'ancre SL) ; 'off' pour garder le "
                        "self-play seul (rank 2.500 structurel, sans signal)")
    p.add_argument('--checkpoint-interval', dest='checkpoint_interval',
                   type=int, default=None)
    p.add_argument('--temperature', type=float, default=None)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--log-every', type=int, default=1)
    args = p.parse_args()

    cfg = build_config(args)
    trainer = VRPOTrainer(cfg, out_dir=args.out_dir,
                          init_agent=args.init_agent,
                          init_critic=args.init_critic,
                          resume=not args.no_resume,
                          device=args.device, horizon=args.horizon,
                          log_every=args.log_every,
                          micro_batch=args.micro_batch,
                          replay_device=args.replay_device,
                          use_amp=args.use_amp,
                          timings=args.timings,
                          eval_vs=args.eval_vs)
    with open(os.path.join(args.out_dir, 'config.json'), 'w',
              encoding='utf-8') as f:
        json.dump({k: (list(v) if isinstance(v, tuple) else v)
                   for k, v in vars(cfg).items()}, f, indent=2)
    trainer.run(args.iterations)


if __name__ == '__main__':
    main()
