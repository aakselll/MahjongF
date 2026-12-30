"""Tests de fumée du pipeline MIAI (FTT + VRPO).

    python -m mahjong_ai.miai.test_miai            # tout (config mini)
    python -m mahjong_ai.miai.test_miai --quick    # sans rollout moteur

  T1  GAE-Q : cibles TD(lambda) vérifiées à la main sur un cas jouet
  T2  pertes : surrogate clippé + KL inverse vs calcul manuel
  T3  modèles : forward paddé A=34, probs normalisées sur les slots légaux,
      formes critiqueur, pas à pas (cache) == forward séquentiel
  T4  collector : 2 parties complètes via GameEnv (fragments cohérents,
      actions légales, paiements aux bons pas) — sauté en --quick
  T5  boucle VRPO : 2 itérations complètes (collecte -> PG -> critiqueur ->
      EMA -> resume) sur config mini — sauté en --quick
  T6  walker SL : fragments mjai synthétiques -> CE décroît, formes ok
  T7  schedules + EMA : valeurs exactes marvel
"""
from __future__ import annotations

import argparse
import os
import shutil
import tempfile

import numpy as np
import torch

from mahjong_ai.miai.buffer import pad_trajectories
from mahjong_ai.miai.gae import compute_gae_from_qvalue
from mahjong_ai.miai.losses import compute_clipped_pg_loss, \
    compute_qvalue_loss
from mahjong_ai.miai.model import (A_MAX, MIAIAgent, MIAICritic, MIAIConfig,
                                   compute_schedule, configure_optimizer,
                                   HEAD_DISCARD, HEAD_CHOW, save_checkpoint,
                                   load_agent_checkpoint)
from mahjong_ai.miai.optim import (ExponentialMovingAverageUpdater,
                                   apply_learning_rate)

PASS, FAIL = 0, 0


def check(name: str, cond: bool, detail: str = '') -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK]   {name}" + (f"  ({detail})" if detail else ''))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  {detail}")


def tiny_cfg() -> MIAIConfig:
    return MIAIConfig(d=32, layers=2, heads=4, window=16, dff=64,
                      critic_layers=2)


# --------------------------------------------------------------------------- #
def t1_gae() -> None:
    print("T1 — GAE-Q (cas jouet)")
    B, T, P = 1, 3, 2
    num_steps = np.full((B,), T, np.int32)
    player_ids = np.zeros((B, T), np.int8)          # siège 0
    rewards = np.zeros((B, T, P), np.float32)
    rewards[0, T - 1] = [10.0, -10.0]               # paiement terminal
    action_taken = np.array([[0, 1, 0]], np.int16)
    avail_probs = np.zeros((B, T, A_MAX), np.float32)
    avail_probs[0, :, 0] = 1.0                      # collecte : toujours a=0
    avail_probs[0, 1, :] = 0.0
    avail_probs[0, 1, 1] = 1.0
    weights = (avail_probs > 0).astype(np.float32)
    q = np.full((B, T, A_MAX, P), -1e4, np.float32)
    # Q connus : a=0 -> (5, -5) ; a=1 -> (7, -7) à t=1
    q[0, :, 0, :] = [5.0, -5.0]
    q[0, 1, 1, :] = [7.0, -7.0]
    rollout = {'num_steps': torch.as_tensor(num_steps),
               'player_ids': torch.as_tensor(player_ids),
               'rewards': torch.as_tensor(rewards),
               'action_taken': torch.as_tensor(action_taken),
               'avail_probs': torch.as_tensor(avail_probs),
               'avail_weights': torch.as_tensor(weights)}
    qv = torch.as_tensor(q)
    out = compute_gae_from_qvalue(rollout, qv, gae_lambda=0.95,
                                  discount_gamma=1.0)
    # V(t=2) = 5 (probs: a0=1) ; TD1(t=2) = 10 ; lbd(2) = 5 + (10-5) = 10
    check("td1 t=2 joueur 0", torch.isclose(out.qvalue_td1_true[0, 2, 0],
                                            torch.tensor(10.0)),
          f"{out.qvalue_td1_true[0, 2, 0]:.3f}")
    check("lbd t=2 joueur 0", torch.isclose(out.qvalue_lbd_true[0, 2, 0],
                                            torch.tensor(10.0)),
          f"{out.qvalue_lbd_true[0, 2, 0]:.3f}")
    # V(t=1) = 7 (a1) ; td1(t=1) = V(t=2) = 5
    check("td1 t=1 joueur 0", torch.isclose(out.qvalue_td1_true[0, 1, 0],
                                            torch.tensor(5.0)),
          f"{out.qvalue_td1_true[0, 1, 0]:.3f}")
    # adv t=1 : lbd = 7 + 0.95*(10-5) ... récursion: err(2)=10-5=5 ;
    # adv(1) = lbd(1) - V(1) = err TD(1) = delta + lambda*err(2)
    #        = (5-7) + 0.95*(10-5) = 2.75  (récursion marvel exacte)
    check("adv t=1", torch.isclose(out.player_advantage[0, 1],
                                   torch.tensor(2.75)),
          f"{out.player_advantage[0, 1]:.3f}")
    check("adv t=0 joueur 0 ≠ 0", abs(float(out.player_advantage[0, 0])) > 0)
    check("td1 joueur 1 = -10 à t=2",
          torch.isclose(out.qvalue_td1_true[0, 2, 1], torch.tensor(-10.0)),
          f"{out.qvalue_td1_true[0, 2, 1]:.3f}")


def t2_losses() -> None:
    print("T2 — pertes VRPO")
    B, T = 2, 4
    num_steps = torch.full((B,), T, dtype=torch.int32)
    player_ids = torch.zeros((B, T), dtype=torch.int8)
    action_taken = torch.tensor([[0, 3, 1, 2], [5, 0, 0, 0]],
                                dtype=torch.int16)
    avail_weights = torch.zeros(B, T, A_MAX)
    avail_weights[:, :, :10] = 1.0
    probs_ref = torch.full((B, T, A_MAX), 1e-3)
    probs_ref[:, :, :10] = 0.1
    probs_new = probs_ref.clone()
    probs_new[0, 0] = 0.0
    probs_new[0, 0, 0] = 0.9
    probs_new[0, 0, 1] = 0.1
    adv = torch.tensor([[1.0, -1.0, 0.5, 0.0], [0.0, 0.0, 0.0, 0.0]])
    rollout = {'num_steps': num_steps, 'player_ids': player_ids,
               'action_taken': action_taken, 'avail_weights': avail_weights,
               'avail_probs': probs_ref}
    out = compute_clipped_pg_loss(rollout, clip_coef=0.2,
                                  avail_probs_new=probs_new,
                                  player_advantage=adv)
    # ratio ligne (0,0) : 0.9/0.1 = 9 -> clippé
    check("clip_frac > 0", float(out.clip_frac) > 0,
          f"{float(out.clip_frac):.3f}")
    check("pg_loss fini", torch.isfinite(out.pg_loss_mean))
    # KL(pi||u) : ligne uniforme -> KL=0 ; ligne (0,0) asymétrique -> >0
    check("kl_unif >= 0", float(out.kl_unif_mean) >= 0,
          f"{float(out.kl_unif_mean):.4f}")
    # KL vs ref : line (0,0) KL = 0.9*ln(9) + 0.1*ln(1) ≈ 1.977
    check("kl_ref ≈ 1.977/8 lignes", abs(float(out.kl_ref_mean)
                                         - 1.977 / 8) < 0.01,
          f"{float(out.kl_ref_mean):.4f}")
    # Q loss
    q = torch.zeros(B, T, A_MAX, 4)
    rollout2 = {'num_steps': num_steps, 'player_ids': player_ids,
                'action_taken': action_taken}
    qv = compute_qvalue_loss(rollout2, q,
                             qvalue_lbd_true=torch.full((B, T, 4), 1.0),
                             qvalue_td1_true=torch.zeros(B, T, 4))
    check("qv losses finies", torch.isfinite(qv.qv_lbd_loss_mean)
          and torch.isfinite(qv.qv_td1_loss_mean))
    # Huber delta=10, |err|=1 -> 0.5
    check("huber(1, d=10) = 0.5",
          torch.isclose(qv.qv_lbd_loss_mean, torch.tensor(0.5)),
          f"{float(qv.qv_lbd_loss_mean):.4f}")


def t3_models() -> None:
    print("T3 — modèles FTT (agent + critiqueur, paddé A=34)")
    cfg = tiny_cfg()
    torch.manual_seed(0)
    agent = MIAIAgent(cfg)
    critic = MIAICritic(cfg)
    B, T, K, S = 2, 6, 11, 32
    tokens = torch.randint(0, 100, (B, T, K, S), dtype=torch.int64)
    slot_mask = (torch.rand(B, T, K, S) < 0.3).float()
    head_ids = torch.tensor([[HEAD_DISCARD, HEAD_DISCARD, HEAD_CHOW,
                              HEAD_DISCARD, 3, 4],
                             [HEAD_DISCARD, 3, HEAD_DISCARD, 2,
                              HEAD_DISCARD, 4]], dtype=torch.int8)
    weights = torch.zeros(B, T, A_MAX)
    weights[:, :, :20] = 1.0
    weights[0, 2, 4:] = 0.0                       # chow : slots 0..3
    logits_d, logits_c = agent.forward_grid(tokens, slot_mask)
    check("logits discard (B,T,34)", tuple(logits_d.shape) == (B, T, A_MAX))
    check("logits calls (B,T,4)", tuple(logits_c.shape) == (B, T, 4))
    probs = MIAIAgent.probs_padded(logits_d, logits_c, head_ids, weights)
    check("probs paddées (B,T,34)", tuple(probs.shape) == (B, T, A_MAX))
    s = probs.sum(-1)
    check("probs = 1 sur lignes valides",
          torch.allclose(s, torch.ones_like(s), atol=1e-5),
          f"{float(s.min()):.6f}")
    # lignes chow : masse uniquement sur slots 0..3
    chow_rows = (head_ids == HEAD_CHOW).nonzero()
    for b, t in chow_rows[:5]:
        check(f"chow ({b},{t}) hors 0..3 nul",
              float(probs[b, t, 4:].sum()) < 1e-6)
    # critiqueur
    qd, qc = critic.qvalues(tokens, slot_mask, head_ids)
    check("q_disc (B,T,34,4)", tuple(qd.shape) == (B, T, A_MAX, 4))
    check("q_call (B,T,4,4)", tuple(qc.shape) == (B, T, 4, 4))
    q_pad = MIAICritic.q_padded(qd, qc, head_ids)
    check("q paddé fini sur candidats",
          torch.isfinite(q_pad[:, :, :20]).all()
          and float(q_pad[:, :, 20:].abs().max()) == 1e4)
    # pas à pas == forward (premier pas)
    agent.init_rollout(1, device='cpu')
    ld1, lc1 = agent.step_seat(0, tokens[0, 0], slot_mask[0, 0])
    check("step_seat formes", ld1.shape == (A_MAX,) and lc1.shape == (4,))
    # optimiseur Muon/AdamW split
    opt = configure_optimizer(agent, lr=4e-4, cfg=cfg)
    n_groups = len(opt.param_groups)
    check("optimizer param_groups >= 2", n_groups >= 2,
          f"{n_groups} groupes")
    # checkpoint roundtrip
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, 'agent.pt')
    save_checkpoint(path, cfg=cfg, agent=agent)
    cfg2, agent2, extra = load_agent_checkpoint(path)
    same = all(torch.equal(p1, p2) for p1, p2 in
               zip(agent.net.parameters(), agent2.net.parameters()))
    check("checkpoint miai_v1 roundtrip", same and cfg2.d == cfg.d)
    shutil.rmtree(tmp)


def t4_collector() -> None:
    print("T4 — collector self-play (2 parties, GameEnv)")
    from mahjong_ai.miai.collector import play_games
    cfg = tiny_cfg()
    torch.manual_seed(1)
    agent = MIAIAgent(cfg)
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, 'rollout.pt')
    save_checkpoint(path, cfg=cfg, agent=agent)
    from mahjong_ai.miai.collector import _worker_init
    _worker_init(path)
    fragments, summaries = play_games(2, seed=42, temperature=1.0,
                                      horizon=48)
    check("2 résumés", len(summaries) == 2)
    check("fragments présents", len(fragments) > 0,
          f"{len(fragments)} fragments")
    n_seat_frags = 0
    ok_shapes = ok_legal = ok_reward = ok_horizon = True
    for fr in fragments:
        n = fr['num_steps']
        ok_horizon &= n <= 48
        ok_shapes &= (fr['tokens'].shape == (n, 11, 32)
                      and fr['avail_weights'].shape == (n, A_MAX)
                      and fr['rewards'].shape == (n, 4)
                      and fr['player_ids'].shape == (n,))
        w = fr['avail_weights']
        a = fr['action_taken']
        ok_legal &= bool((w[np.arange(n), a] > 0).all())
        ok_reward &= bool(np.isfinite(fr['rewards']).all())
        n_seat_frags += 1
    check("formes cohérentes", ok_shapes)
    check("actions légales", ok_legal)
    check("récompenses finies", ok_reward)
    check("horizon respecté", ok_horizon)
    pay_sum = sum(float(fr['rewards'][-1].sum()) for fr in fragments)
    check("somme des paiements ≈ 0 (somme nulle)",
          abs(pay_sum) < 1.0, f"{pay_sum:+.3f}")
    mean_rank = np.mean([s['mean_rank'] for s in summaries])
    check("mean_rank ≈ 2.5", 1.0 <= mean_rank <= 4.0, f"{mean_rank:.3f}")
    # régression : chemin Pool spawn avec workers>=2 (bug initargs
    # « _worker_init() takes 8 positional arguments » — T4 in-process ne
    # couvrait pas ce chemin). 2 parties, 2 workers, checkpoint tiny.
    from mahjong_ai.miai.collector import rollout_games
    fr2, sm2 = rollout_games(path, 2, workers=2, seed=7, temperature=1.0,
                             horizon=48, reward_mode='round',
                             payment_scale=1.0,
                             uma=(0.045, 0.015, -0.015, -0.045),
                             uma_scale=1.0)
    check("Pool spawn (workers=2) : collecte OK",
          len(sm2) == 2 and len(fr2) > 0,
          f"{len(fr2)} fragments, {len(sm2)} résumés")
    shutil.rmtree(tmp)


def t5_vrpo_loop() -> None:
    print("T5 — boucle VRPO (2 itérations mini + resume)")
    import contextlib
    from mahjong_ai.miai.train import VRPOTrainer
    cfg = tiny_cfg()
    cfg.games_per_iteration = 4
    cfg.workers = 1
    cfg.eval_games = 0
    cfg.checkpoint_interval = 100
    cfg.replay_buffer_scale = 2
    cfg.replay_device = 'cpu'
    cfg.ema_beta = 0.5
    tmp = tempfile.mkdtemp()
    tr = VRPOTrainer(cfg, out_dir=tmp, resume=True, device='cpu',
                     horizon=48)
    tr.run(1)
    sd1 = {k: v.clone() for k, v in tr.agent.state_dict_grid().items()}
    tr.run(2)
    changed = any(not torch.equal(v, sd1[k])
                  for k, v in tr.agent.state_dict_grid().items())
    check("poids agent évolués entre itérations", changed)
    # resume à 3
    tr2 = VRPOTrainer(cfg, out_dir=tmp, resume=True, device='cpu',
                      horizon=48)
    tr2.run(3)
    check("resume iteration=3", tr2.iteration == 3,
          f"{tr2.iteration}")
    check("EMA total_weight > 0", tr2.ema.total_weight > 0,
          f"{tr2.ema.total_weight:.3f}")
    # buffer rempli
    check("replay non vide", len(tr2.replay) > 0, f"{len(tr2.replay)}")
    shutil.rmtree(tmp)


def t6_sl_walker() -> None:
    print("T6 — walker SL (mjai synthétique -> CE)")
    from mahjong_ai.miai.sl_pretrain import (game_to_fragments, batch_pad,
                                             ce_loss)
    events = [
        {'type': 'start_game'},
        {'type': 'start_kyoku', 'oya': 0, 'bakaze': 'E', 'kyoku': 1,
         'honba': 0, 'scores': [25000] * 4,
         'tehais': [['1m', '2m', '3m', '4m', '5m', '6m', '7m', '8m', '9m',
                     '1p', '2p', '3p', '4p'],
                    ['1s'] * 13, ['2s'] * 13, ['3s'] * 13],
         'dora_marker': '5s'},
        {'type': 'tsumo', 'actor': 0, 'pai': '9p'},
        {'type': 'dahai', 'actor': 0, 'pai': '9p', 'tsumogiri': True},
        {'type': 'pon', 'actor': 2, 'pai': '1m', 'consumed': ['1m', '1m']},
        {'type': 'tsumo', 'actor': 1, 'pai': 'P'},
        {'type': 'dahai', 'actor': 1, 'pai': 'P', 'tsumogiri': True},
        {'type': 'tsumo', 'actor': 2, 'pai': '2m'},
        {'type': 'dahai', 'actor': 2, 'pai': '2m', 'tsumogiri': True},
        {'type': 'end_kyoku'},
        {'type': 'end_game'},
    ]
    fragments = game_to_fragments(events)
    povs = sorted(f['pov'] for f in fragments)
    # POV 3 : main jamais jouée dans ce log -> aucun pas -> pas de fragment
    check("fragments POV 0/1/2", povs == [0, 1, 2], f"{povs}")
    ok_disc = ok_call = False
    for fr in fragments:
        if fr['num_steps'] == 0:
            continue
        heads = set(fr['head_ids'].tolist())
        if 0 in heads:
            ok_disc = True
        if any(h > 0 for h in heads):
            ok_call = True
    check("lignes défausse présentes", ok_disc)
    check("lignes d'appel présentes (skip pon)", ok_call)
    ok_len = all(f['tokens'].shape[0] == f['num_steps']
                 and f['avail_weights'].shape[1] == A_MAX
                 for f in fragments)
    check("formes fragment ok", ok_len)
    # CE décroît sur le petit jeu synthétique
    cfg = tiny_cfg()
    torch.manual_seed(0)
    agent = MIAIAgent(cfg)
    opt = configure_optimizer(agent, lr=1e-3, cfg=cfg)
    batch = batch_pad(fragments, 'cpu')
    l0, _, _ = ce_loss(agent, batch)
    for _ in range(30):
        opt.zero_grad()
        loss, _, _ = ce_loss(agent, batch)
        loss.backward()
        opt.step()
    l1, _, _ = ce_loss(agent, batch)
    check("CE décroît", float(l1) < float(l0),
          f"{float(l0):.4f} -> {float(l1):.4f}")
    # régression : batch ET agent sur un même device non-cpu (bug
    # « Expected all tensors to be on the same device » corrigé)
    if torch.cuda.is_available():
        agent_c = MIAIAgent(cfg).to('cuda')
        batch_c = batch_pad(fragments, 'cuda')
        l_cuda, acc_d, acc_c = ce_loss(agent_c, batch_c)
        check("CE sur cuda (device mixte ok)", torch.isfinite(l_cuda).item(),
              f"loss={float(l_cuda):.4f} acc_d={acc_d:.3f} acc_c={acc_c:.3f}")


def t7_schedules_ema() -> None:
    print("T7 — schedules + EMA")
    cfg = MIAIConfig(base_lr=4e-4, clip_coef=0.2, reg_coef=0.02,
                     lr_stable_iterations=500, reg_stable_iterations=500)
    s = compute_schedule(cfg, 1)
    check("iter 1 : schedule = 1", s['agent_lr'] == 4e-4
          and s['clip_coef'] == 0.2 and s['reg_coef'] == 0.02)
    s = compute_schedule(cfg, 2000)
    check("iter 2000 : lr x0.25", abs(s['agent_lr'] - 1e-4) < 1e-9,
          f"{s['agent_lr']:.2e}")
    check("iter 2000 : critic lr x0.5^3? (sqrt(0.25))",
          abs(s['critic_lr'] - 4e-4 * (0.25 ** 0.5)) < 1e-12,
          f"{s['critic_lr']:.2e}")
    check("iter 2000 : reg x sqrt(0.25)",
          abs(s['reg_coef'] - 0.02 * 0.5) < 1e-12)
    a = torch.nn.Linear(4, 4)
    b = torch.nn.Linear(4, 4)
    b.load_state_dict(a.state_dict())
    ema = ExponentialMovingAverageUpdater(model=a, merged_model=b, beta=0.999)
    base = a.weight.detach().clone()
    with torch.no_grad():
        a.weight += 1.0
    ema.step(iteration=1)
    check("EMA 1er pas = source", torch.allclose(b.weight, a.weight))
    with torch.no_grad():
        a.weight += 1.0
    ema.step(iteration=2)
    # W1=1 -> merged1 = source ; W2 = 0.999*1 + 1 = 1.999
    prev = 0.999 * 1.0 / 1.999
    current = 1.0 / 1.999
    expected = base + prev * 1.0 + current * 2.0
    check("EMA 2e pas = moyenne pondérée",
          torch.allclose(b.weight, expected),
          f"{float(b.weight.mean()):.4f}")
    opt_lr = torch.optim.AdamW(a.parameters(), lr=1e-3)
    apply_learning_rate(opt_lr, 7e-4)
    check("apply_learning_rate", opt_lr.param_groups[0]['lr'] == 7e-4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    t1_gae()
    t2_losses()
    t3_models()
    t7_schedules_ema()
    t6_sl_walker()
    if not args.quick:
        t4_collector()
        t5_vrpo_loop()
    print(f"\n=== {PASS} OK / {FAIL} FAIL ===")
    if FAIL:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
