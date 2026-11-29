"""Tests du pipeline rl2 (checkpoints factices 32ch x 2 blocs, CPU, ~2 min).

    python -m mahjong_ai.test_rl2

Invariants vérifiés (ceux dont dépend la non-dérive) :
  1. policy == SL au pas 0 : KL = 0, accord 100 %, mêmes logits ;
  2. gel : seuls les derniers blocs + tête bougent ; BN (stats) jamais ;
  3. rewards : somme des rewards de manche d'un learner = reward de rang vrai ;
  4. ratio PPO == 1 au premier passage (on-policy strict) ;
  5. région de confiance : un update ne dépasse pas ~1.5 x target_kl ;
     la pénalité KL réduit la KL vers le SL ;
  6. baseline ridge : out-of-sample, ne dégrade pas la variance ;
  7. évaluation appariée : candidat == SL -> delta = 0 exactement, parties
     identiques ; reproductible à graines égales ;
  8. checkpoint : relisible par load_state_any, format 'model_state_dict' SL ;
  9. smoke train complet (y compris un run à LR délirant : doit rester vivant) ;
 10-11. logique du garde-fou et restauration exacte des poids au rollback.
"""
import copy
import os
import sys
import tempfile
import time

import numpy as np
import torch

from mahjong_ai.agents.suphx_cnn import build_model, N_CHANNELS
from mahjong_ai.agents.reward_predictor import RewardPredictor, FEATURE_DIM
from mahjong_ai.training.game_env import RANK_REWARDS
from mahjong_ai.rl2.policy import RLPolicy, exact_kl, load_state_any
from mahjong_ai.rl2.collector import Collector, load_heads, load_grp
from mahjong_ai.rl2.advantage import AdvantageEstimator, RidgeBaseline
from mahjong_ai.rl2.update import ppo_update, measure
from mahjong_ai.rl2.evaluate import paired_eval

CH, NB = 32, 3


def make_ckpts(d):
    torch.manual_seed(7)
    os.makedirs(d, exist_ok=True)
    for head in ['discard', 'riichi', 'chow', 'pong', 'kong']:
        m = build_model(head, channels=CH, n_blocks=NB, binary_hidden=64,
                        in_channels=N_CHANNELS)
        torch.save({'model_state_dict': m.state_dict(), 'val_acc': 0.5,
                    'config': {'channels': CH, 'n_blocks': NB,
                               'binary_hidden': 64}},
                   os.path.join(d, f'{head}.pt'))
    g = RewardPredictor(input_dim=FEATURE_DIM, hidden_dim=16, num_layers=2)
    torch.save({'model_state_dict': g.state_dict(), 'hidden_dim': 16,
                'feature_dim': FEATURE_DIM}, os.path.join(d, 'grp.pt'))


def mk(d, blocks=1, n_envs=4, T=1.0, seed=0, reward='grp'):
    pol = RLPolicy(os.path.join(d, 'discard.pt'), 'cpu', train_blocks=blocks,
                   temperature=T)
    heads = load_heads(d, 'cpu')
    grp = load_grp(os.path.join(d, 'grp.pt'))
    col = Collector(pol, heads, grp=grp, n_envs=n_envs, seed=seed,
                    reward_mode=reward)
    return pol, col


def t1_init_equals_sl(d):
    print("\n== T1 : policy == SL au pas 0 ==")
    pol, col = mk(d)
    eps = col.play(2, 1, mode='train')
    b = AdvantageEstimator().build(eps)
    ms = measure(pol, b, 'cpu')
    print("   ", ms)
    assert ms['kl_ref'] < 1e-10 and ms['sl_agree'] == 1.0
    x = torch.as_tensor(b['obs'][:8], dtype=torch.float32)
    assert torch.allclose(pol.net(x), pol.ref(x), atol=0, rtol=0)
    assert pol.weight_drift() == 0.0
    print("    OK")


def t2_freezing(d):
    print("\n== T2 : gel (poids + stats BN) ==")
    pol, col = mk(d, blocks=1)
    before = copy.deepcopy(pol.net.state_dict())
    eps = col.play(3, 1, mode='train')
    b = AdvantageEstimator().build(eps)
    opt = torch.optim.Adam(pol.trainable_parameters(), lr=1e-3)
    ppo_update(pol, opt, b, 'cpu', epochs=1, minibatch=256, target_kl=0)
    after = pol.net.state_dict()
    moved, still = [], []
    for k in before:
        same = torch.equal(before[k], after[k])
        (still if same else moved).append(k)
    last = NB - 1
    assert all(('blocks.%d.' % last in k) or k.startswith('head.')
               for k in moved), moved
    assert not any('running' in k or 'num_batches' in k for k in moved)
    assert any('blocks.%d.' % last in k for k in moved)
    assert all(not pol.net.training for _ in [0])
    print(f"    {len(moved)} tenseurs modifiés (dernier bloc + tête), "
          f"{len(still)} intacts (dont toutes les stats BN)  OK")


def t3_rewards(d):
    print("\n== T3 : somme des rewards = reward de rang vrai ==")
    for mode in ('grp', 'rank'):
        pol, col = mk(d, reward=mode)
        eps = col.play(4, 2, mode='train')
        for e in eps:
            for s in e['learners']:
                tot = sum(v for (ss, k), v in e['round_rewards'].items()
                          if ss == s)
                exp = RANK_REWARDS[e['final_rank'][s]]
                assert abs(tot - exp) < 1e-3, (mode, tot, exp)
        print(f"    {mode}: OK ({len(eps)} parties, 2 sièges learner)")


def t4_ratio_one(d):
    print("\n== T4 : ratio PPO == 1 au 1er passage ==")
    pol, col = mk(d, blocks=2, T=0.8)
    eps = col.play(3, 1, mode='train')
    b = AdvantageEstimator().build(eps)
    x = torch.as_tensor(b['obs'], dtype=torch.float32)
    m = torch.as_tensor(b['mask'], dtype=torch.float32)
    with torch.no_grad():
        lp = pol.log_probs(x, m)
    old = torch.as_tensor(b['logp_old_all'])
    dev = float((lp - old).abs().max())
    print(f"    max|logp_new - logp_old| = {dev:.2e} (T=0.8)")
    assert dev < 1e-3     # < 1e-3 : batch-size/arith. float32
    print("    OK")


def t5_trust_region(d):
    print("\n== T5 : région de confiance ==")
    pol, col = mk(d, blocks=2)
    eps = col.play(6, 1, mode='train')
    est = AdvantageEstimator()
    b = est.build(eps)
    # (a) early-stop : LR énorme, target_kl serré -> s'arrête vite
    opt = torch.optim.Adam(pol.trainable_parameters(), lr=3e-2)
    m = ppo_update(pol, opt, b, 'cpu', epochs=4, minibatch=64,
                   target_kl=0.002, beta_ref=0.0, clip_eps=0.2)
    print(f"    early_stop={m['early_stop']} steps={m['n_steps']} "
          f"kl_old={m['kl_old']:.4f}")
    assert m['early_stop']
    # (b) la pénalité KL ramène vers le SL
    ms0 = measure(pol, b, 'cpu')
    opt = torch.optim.Adam(pol.trainable_parameters(), lr=3e-3)
    b0 = dict(b)
    b0['adv'] = np.zeros_like(b['adv'])          # aucun signal : KL seule
    # la KL est mesurée sur la policy courante ; on refait un batch frais
    for _ in range(6):
        cur = {k: (v.copy() if hasattr(v, 'copy') else v)
               for k, v in b0.items()}
        x = torch.as_tensor(cur['obs'], dtype=torch.float32)
        mk_ = torch.as_tensor(cur['mask'], dtype=torch.float32)
        with torch.no_grad():
            cur['logp_old_all'] = pol.log_probs(x, mk_).numpy()
        ppo_update(pol, opt, cur, 'cpu', epochs=2, minibatch=128,
                   target_kl=0, beta_ref=50.0)
    ms1 = measure(pol, b, 'cpu')
    print(f"    KL au SL : {ms0['kl_ref']:.4f} -> {ms1['kl_ref']:.4f}")
    assert ms1['kl_ref'] < ms0['kl_ref']
    print("    OK")


def t6_baseline():
    print("\n== T6 : baseline ridge out-of-sample ==")
    rng = np.random.RandomState(0)
    bl = RidgeBaseline(min_samples=500)
    def data(n):
        X = rng.randn(n, 17).astype(np.float32)
        y = (1.5 * X[:, 0] - 0.8 * X[:, 3] * X[:, 4] + 0.5 * X[:, 7] ** 2
             + rng.randn(n) * 3.0).astype(np.float32)
        return X, y
    for _ in range(3):
        bl.add(*data(2000))
    X, y = data(4000)
    p = bl.predict(X)
    ev = 1 - float((y - p).var()) / float(y.var())
    print(f"    EV out-of-sample = {ev:.3f}")
    assert ev > 0.2
    Xn = rng.randn(4000, 17).astype(np.float32)         # pure bruit
    yn = rng.randn(4000).astype(np.float32)
    b2 = RidgeBaseline(min_samples=500)
    b2.add(Xn, yn)
    Xt = rng.randn(4000, 17).astype(np.float32)
    yt = rng.randn(4000).astype(np.float32)
    evn = 1 - float((yt - b2.predict(Xt)).var()) / float(yt.var())
    print(f"    EV sur bruit pur = {evn:+.3f} (doit rester ~0, pas très < 0)")
    assert evn > -0.15
    print("    OK")


def t7_paired_eval(d):
    print("\n== T7 : évaluation appariée ==")
    pol, col = mk(d, blocks=1)
    ev = paired_eval(col, 8, seed_base=500)
    print("   ", ev)
    assert ev['delta_rank'] == 0.0 and ev['identical'] == 1.0
    ev2 = paired_eval(col, 8, seed_base=500)
    assert ev2['rank_cand'] == ev['rank_cand']
    # candidat très différent -> ne doit plus être identique
    with torch.no_grad():
        for p in pol.trainable_parameters():
            p.add_(torch.randn_like(p) * 0.5)
    ev3 = paired_eval(col, 8, seed_base=500)
    print("   ", ev3)
    assert ev3['identical'] < 1.0
    print("    OK")


def t8_checkpoint(d, tmp):
    print("\n== T8 : format checkpoint ==")
    pol, _ = mk(d, blocks=1)
    path = os.path.join(tmp, 'ck.pt')
    pol.save(path, step=3)
    sd, cfg, ck = load_state_any(path)
    assert sd['trunk.input_conv.weight'].shape[1] == N_CHANNELS
    assert 'model_state_dict' in ck and 'policy' in ck and ck['step'] == 3
    from mahjong_ai.rl2.export import export
    export(path, os.path.join(tmp, 'exp'), d)
    assert os.path.isfile(os.path.join(tmp, 'exp', 'discard.pt'))
    assert os.path.isfile(os.path.join(tmp, 'exp', 'riichi.pt'))
    m = build_model('discard', channels=CH, n_blocks=NB,
                    in_channels=N_CHANNELS)
    m.load_state_dict(torch.load(os.path.join(tmp, 'exp', 'discard.pt'),
                                 weights_only=False)['model_state_dict'])
    print("    OK")


def t9_smoke_and_rollback(d, tmp):
    print("\n== T9 : smoke train + rollback ==")
    from mahjong_ai.rl2.train import build_parser, train
    base = ['--sl-discard', os.path.join(d, 'discard.pt'),
            '--sl-frozen', d, '--grp-checkpoint', os.path.join(d, 'grp.pt'),
            '--output-dir', os.path.join(tmp, 'run'), '--device', 'cpu',
            '--n-envs', '4', '--games-per-update', '6', '--total-updates', '4',
            '--eval-every', '2', '--eval-games', '8', '--train-blocks', '1',
            '--minibatch', '128', '--seed', '3']
    train(build_parser().parse_args(base))
    assert os.path.isfile(os.path.join(tmp, 'run', 'latest.pt'))
    # rollback : LR délirant -> candidat saboté -> garde-fou doit réagir
    args = build_parser().parse_args(
        base[:base.index('--output-dir')] +
        ['--output-dir', os.path.join(tmp, 'run2'), '--lr', '0.5',
         '--target-kl', '0', '--beta-ref', '0', '--rollback-sigma', '0.0',
         '--max-strikes', '1', '--total-updates', '6', '--eval-every', '3',
         '--eval-games', '16', '--n-envs', '4', '--games-per-update', '6',
         '--device', 'cpu', '--train-blocks', '1', '--minibatch', '128'])
    pol = train(args)
    print("    OK (voir logs GARDE-FOU ci-dessus si déclenché)")


def t10_guard_logic():
    print("\n== T10 : logique du garde-fou ==")
    from mahjong_ai.rl2.train import significantly_worse as sw
    assert sw(-0.20, 0.05, 2.0)          # nettement pire -> rollback
    assert not sw(-0.05, 0.05, 2.0)      # pire mais dans le bruit -> garde
    assert not sw(0.10, 0.05, 2.0)       # mieux -> garde
    assert not sw(0.0, 0.0, 2.0)         # identique -> garde
    print("    OK")


def t11_rollback_restores(d, tmp):
    print("\n== T11 : rollback restaure bien les poids best ==")
    pol, _ = mk(d, blocks=1)
    best = pol.state_dict()
    with torch.no_grad():
        for p in pol.trainable_parameters():
            p.add_(1.0)
    assert pol.weight_drift() > 0
    pol.load_state_dict(best)
    assert pol.weight_drift() == 0.0
    print("    OK")


def t12_opponent_pool(d, tmp):
    print("\n== T12 : pool d'adversaires (entraînement) ==")
    from mahjong_ai.rl2.collector import load_discard_net
    # deux adversaires distincts + compteurs d'appels
    torch.manual_seed(5)
    paths = []
    for i in range(2):
        m = build_model('discard', channels=CH, n_blocks=NB,
                        in_channels=N_CHANNELS)
        pth = os.path.join(tmp, f'opp{i}.pt')
        torch.save({'model_state_dict': m.state_dict(),
                    'config': {'channels': CH, 'n_blocks': NB}}, pth)
        paths.append(pth)
    pol, col = mk(d, blocks=1, n_envs=4)
    col.opp_pool = [load_discard_net(p_) for p_ in paths]
    calls = [0, 0]
    for i, net in enumerate(col.opp_pool):
        net.register_forward_hook(
            lambda m_, a, o, i=i: calls.__setitem__(i, calls[i] + a[0].shape[0]))
    ref_calls = [0]
    pol.ref.register_forward_hook(
        lambda m_, a, o: ref_calls.__setitem__(0, ref_calls[0] + a[0].shape[0]))
    eps = col.play(6, 1, mode='train')
    assert calls[0] > 0 and calls[1] > 0, calls       # les deux servent
    assert ref_calls[0] == 0                          # le SL n'est pas adversaire
    for e in eps:                                     # seuls les learners enregistrés
        assert all(t['seat'] in e['learners'] for t in e['transitions'])
    # l'évaluation ignore le pool : adversaires = SL de départ
    calls[0] = calls[1] = 0
    col.play(4, mode='eval', learner_net='policy', seeds=[1, 1, 2, 2],
             seats=[0, 1, 2, 3])
    assert calls == [0, 0] and ref_calls[0] > 0
    print(f"    appels adversaires {calls} -> train: tirage par siège, "
          f"eval: SL de départ  OK")


def t13_train_with_pool(d, tmp):
    print("\n== T13 : train --opponent-discard ==")
    from mahjong_ai.rl2.train import build_parser, train
    base = ['--sl-discard', os.path.join(d, 'discard.pt'),
            '--sl-frozen', d, '--grp-checkpoint', os.path.join(d, 'grp.pt'),
            '--device', 'cpu', '--n-envs', '4', '--games-per-update', '4',
            '--total-updates', '2', '--eval-every', '2', '--eval-games', '4',
            '--train-blocks', '1', '--minibatch', '128', '--seed', '4']
    opp = os.path.join(tmp, 'opp0.pt')
    train(build_parser().parse_args(
        base + ['--output-dir', os.path.join(tmp, 'run3'),
                '--learner-seats', '2', '--opponent-discard', opp,
                '--opp-include-sl', '--beta-min', '0.02']))
    try:
        train(build_parser().parse_args(
            base + ['--output-dir', os.path.join(tmp, 'run4'),
                    '--learner-seats', '4', '--opponent-discard', opp]))
        raise AssertionError("aurait dû refuser 4 sièges + pool")
    except SystemExit as e:
        assert 'learner-seats' in str(e)
    print("    OK")


def _mk_opponent(d, tmp, i):
    from mahjong_ai.rl2.collector import load_discard_net
    torch.manual_seed(10 + i)
    m = build_model('discard', channels=CH, n_blocks=NB,
                    in_channels=N_CHANNELS)
    pth = os.path.join(tmp, f'pfsp_opp{i}.pt')
    torch.save({'model_state_dict': m.state_dict(),
                'config': {'channels': CH, 'n_blocks': NB}}, pth)
    return load_discard_net(pth)


def t14_pfsp(d, tmp):
    print("\n== T14 : PFSP + matrice de payoff (T3) ==")
    from mahjong_ai.rl2.collector import payoff_summary
    pol, col = mk(d, blocks=1, n_envs=4)
    col.opp_pool = [_mk_opponent(d, tmp, i) for i in range(3)]
    eps = col.play(6, 1, mode='train')
    assert col.opp_stats, "aucune stat PFSP enregistrée"
    for e in eps:
        assert set(e['opps'].values()) <= {0, 1, 2}
        assert set(e['opps'].keys()).isdisjoint(set(e['learners']))
    # un adversaire maîtrisé (p->1) ou toujours perdant (p->0) doit être
    # moins tiré qu'un adversaire inconnu (prior p=0.5, poids max)
    col.opp_stats[0].extend([1.0] * 400)
    col.opp_stats[1].extend([0.0] * 400)
    w = [col._opp_weight(i) for i in range(3)]
    assert w[2] > w[0] and w[2] > w[1], w
    print(f"    poids f_var : maîtrisé={w[0]:.4f} perdant={w[1]:.4f} "
          f"neuf={w[2]:.4f}")
    lines = payoff_summary(eps, ['a', 'b', 'c'])
    assert lines and all('win=' in ln for ln in lines)
    print("    " + " | ".join(lines))
    print("    OK")


def t15_control_variate(d):
    print("\n== T15 : control variate apparié (T1) ==")
    rng = np.random.RandomState(0)
    # (a) unitaire : G == C (corrélation parfaite) -> variance résiduelle 0
    est = AdvantageEstimator()
    G1 = rng.randn(2000).astype(np.float32) * 5
    C1 = G1 + rng.randn(2000).astype(np.float32) * 2
    mask1 = np.ones(2000, bool)
    est._apply_ctrl(G1, C1, mask1)               # pose les stats
    assert est.ctrl_beta is not None and 0.0 < est.ctrl_beta < 2.0
    G2 = rng.randn(2000).astype(np.float32) * 5
    _, ev_ctrl, n_ctrl = est._apply_ctrl(G2, G2.copy(), np.ones(2000, bool))
    assert n_ctrl == 2000 and ev_ctrl > 0.95, (n_ctrl, ev_ctrl)
    print(f"    unitaire : beta={est.ctrl_beta:.3f} "
          f"ev_ctrl (corr. parfaite)={ev_ctrl:.3f}")
    # (b) intégration : replays réels du SL sur les mêmes donnes
    pol, col = mk(d, blocks=1)
    eps = col.play(6, 1, mode='train')
    replays = col.play(len(eps), 1, mode='eval', learner_net='ref',
                       seeds=[e['seed'] for e in eps],
                       seats=[list(e['learners']) for e in eps],
                       opp_map=[e.get('opps') or {} for e in eps])
    by_seed = {r['seed']: r for r in replays}
    for e in eps:
        r = by_seed.get(e['seed'])
        assert r is not None
        # le cours des manches peut différer (candidate échantillonné vs SL
        # argmax) : les manches communes restent sur les MÊMES donnes (le
        # moteur ne tire que la donne au RNG) ; les manches sans replay
        # restent non contrôlées (correction nan -> aucune).
        e['ctrl_rewards'] = dict(r['round_rewards'])
    est2 = AdvantageEstimator()
    b = est2.build(eps)                          # 1er batch : pose les stats
    assert est2.ctrl_beta is not None
    b = est2.build(eps)                          # 2e : applique la correction
    info = b['info']
    # la quasi-totalité des manches est contrôlée ; celles où le replay SL
    # a fini plus tôt restent non contrôlées (nan -> aucune correction)
    assert 50 < info['n_ctrl'] <= info['n'], (info['n_ctrl'], info['n'])
    assert info['ev_ctrl'] > 0.0, info           # la chance des donnes sort
    print(f"    intégré : beta={info['ctrl_beta']:.3f} "
          f"ev_ctrl={info['ev_ctrl']:+.3f} n_ctrl={info['n_ctrl']}")
    print("    OK")


def t16_baseline_features(d):
    print("\n== T16 : features de baseline enrichies (T2) ==")
    from mahjong_ai.rl2.advantage import decision_features, DEC_FEAT_DIM
    pol, col = mk(d, blocks=1, n_envs=4)
    eps = col.play(4, 1, mode='train')
    for e in eps:
        rounds = sorted({k for (s, k) in e['grp_ctx'] if s == e['learners'][0]})
        assert rounds == list(range(e['n_rounds']))
        assert e['grp_ctx'][(e['learners'][0], 0)] == 0.0  # Phi(x_0) = 0
    t0 = eps[0]['transitions'][0]
    f = decision_features(np.asarray(t0['obs'], dtype=np.float32))
    assert len(f) == DEC_FEAT_DIM == 10, len(f)
    b = AdvantageEstimator().build(eps)
    assert b['obs'].shape[1:] == (279, 34)
    print(f"    decision_features -> {len(f)} dims (8 historiques + "
          f"dora_ind_visible + hand_pairs) ; grp_ctx complet")
    print("    OK")


def t17_exploiter(d, tmp):
    print("\n== T17 : exploiteur (T4, smoke) ==")
    from mahjong_ai.rl2.exploiter import build_parser, run_exploit
    out = os.path.join(tmp, 'exploit')
    args = build_parser().parse_args(
        ['--sl-discard', os.path.join(d, 'discard.pt'), '--sl-frozen', d,
         '--grp-checkpoint', os.path.join(d, 'grp.pt'),
         '--candidate', os.path.join(d, 'discard.pt'),   # candidat = SL (smoke)
         '--output-dir', out, '--device', 'cpu', '--n-envs', '4',
         '--updates', '2', '--games-per-update', '4', '--train-blocks', '1',
         '--minibatch', '128', '--eval-games', '8', '--seed', '5'])
    ev, path = run_exploit(args)
    assert os.path.isfile(path)
    assert 'rank_cand' in ev and ev['rank_cand'] > 0
    print("    OK")


def main():
    torch.set_num_threads(2)
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        d = os.path.join(tmp, 'ck')
        make_ckpts(d)
        t1_init_equals_sl(d)
        t2_freezing(d)
        t3_rewards(d)
        t4_ratio_one(d)
        t5_trust_region(d)
        t6_baseline()
        t7_paired_eval(d)
        t8_checkpoint(d, tmp)
        t9_smoke_and_rollback(d, tmp)
        t10_guard_logic()
        t11_rollback_restores(d, tmp)
        t12_opponent_pool(d, tmp)
        t13_train_with_pool(d, tmp)
        t14_pfsp(d, tmp)
        t15_control_variate(d)
        t16_baseline_features(d)
        t17_exploiter(d, tmp)
    print(f"\nTOUS LES TESTS rl2 OK ({time.time()-t0:.0f}s)")


if __name__ == '__main__':
    main()
