"""Tests du RL multi-têtes [RL3-calls] : riichi/chow/pong/kong entraînés.

    python -m mahjong_ai.test_rl3_calls          # tous (~5-8 min CPU)
    python -m mahjong_ai.test_rl3_calls tc1 tc4  # certains

Invariants vérifiés :
  tc1  policy d'appels == SL au pas 0 (net == ref exact, drift 0, gel du
       tronc, n_trainable augmenté) ;
  tc2  collecte : les décisions d'appels learner sont échantillonnées par
       les têtes RL et enregistrées ('head' tagué) ; les adversaires restent
       au SL figé sans transition ; sans --rl-calls, aucune transition
       'head' (bit à bit) ;
  tc3  batch : batch['calls'] par tête avec les bonnes largeurs (2 ou 4),
       ridge commune (mêmes features), info['n_calls'] cohérent ;
  tc4  PPO : gradients vers les têtes d'appels ET le discard, early-stop
       partagé, measure() = union pondérée + détail par famille ; une tête
       sous CALL_MIN_N est ignorée ;
  tc5  save/load : full_state_dict aller-retour, reprise init_from des
       poids d'appels, checkpoint sans calls -> appels au SL, routing des
       dicts de sync ;
  tc6  smoke train complet avec --rl-calls : checkpoint avec call_nets,
       reprise qui restaure les têtes, export des 4 têtes RL au format SL ;
       et sans --rl-calls : aucun call_nets (régression t8).
"""
import copy
import os
import sys
import tempfile

import numpy as np
import torch

from mahjong_ai.test_rl2 import make_ckpts
from mahjong_ai.envs.multi_agent import DISCARD
from mahjong_ai.rl2.policy import RLPolicy
from mahjong_ai.rl2.collector import Collector, load_heads
from mahjong_ai.rl2.advantage import AdvantageEstimator, CALL_MIN_N
from mahjong_ai.rl2.update import ppo_update, measure

OK = '    OK'


def _mk_calls(d, blocks=1, call_blocks=1, T=1.0, seed=0, n_envs=4,
              reward='grp'):
    pol = RLPolicy(os.path.join(d, 'discard.pt'), 'cpu', train_blocks=blocks,
                   temperature=T, sl_frozen=d, call_train_blocks=call_blocks)
    heads = load_heads(d, 'cpu')
    from mahjong_ai.rl2.collector import load_grp
    grp = load_grp(os.path.join(d, 'grp.pt'))
    col = Collector(pol, heads, grp=grp, n_envs=n_envs, seed=seed,
                    reward_mode=reward, call_policy=True)
    return pol, col


def _count_calls(eps):
    tot, per = 0, {}
    for e in eps:
        for t in e['transitions']:
            h = t.get('head')
            if h:
                tot += 1
                per[h] = per.get(h, 0) + 1
    return tot, per


def tc1_policy_equals_sl(d):
    print("\n== TC1 : têtes d'appels == SL au pas 0 ==")
    pol = RLPolicy(os.path.join(d, 'discard.pt'), 'cpu', train_blocks=1,
                   temperature=1.0, sl_frozen=d, call_train_blocks=1)
    assert set(pol.calls) == {'riichi', 'chow', 'pong', 'kong'}, pol.calls
    n0 = RLPolicy(os.path.join(d, 'discard.pt'), 'cpu', train_blocks=1,
                  temperature=1.0).n_trainable()
    for h, c in pol.calls.items():
        x = torch.randn(5, 279, 34)
        m = torch.ones(5, c['n_out'])
        assert torch.allclose(c['net'](x), c['ref'](x), atol=1e-6)
        lp = pol.call_log_probs(h, x, m)
        lq = pol.call_ref_log_probs(h, x, m)
        assert torch.allclose(lp, lq, atol=1e-6)
        nb = len(c['net'].trunk.blocks)
        tr = [n for n, p in c['net'].named_parameters() if p.requires_grad]
        assert any(n.startswith(f'trunk.blocks.{nb - 1}.') for n in tr), tr
        assert not any(n.startswith('trunk.blocks.0.') for n in tr)
        assert any(n.startswith('head.') for n in tr)
    assert pol.weight_drift() == 0.0
    assert pol.n_trainable() > n0, (pol.n_trainable(), n0)
    assert pol.state_dict() and not any(k.startswith('call_')
                                        for k in pol.state_dict())
    print(f"    4 têtes, n_trainable {n0:,} -> {pol.n_trainable():,}")
    print(OK)


def tc2_collection(d):
    print("\n== TC2 : collecte des appels (learner RL, adversaires SL) ==")
    pol, col = _mk_calls(d, n_envs=3, seed=11)
    eps = col.play(6, 1, mode='train')
    tot, per = _count_calls(eps)
    print(f"    transitions d'appels : {tot} {per}")
    assert tot >= 3, "aucun appel capturé sur 6 parties (stub) — test invalide"
    for e in eps:
        for t in e['transitions']:
            if 'head' in t:
                assert t['head'] in ('riichi', 'chow', 'pong', 'kong')
                assert t['mask'].shape[-1] == (4 if t['head'] == 'chow' else 2)
                assert len(t['logp_all']) == t['mask'].shape[-1]
                assert 'danger' not in t or t['danger'] is None
                a = int(t['action'])
                assert 0 <= a < t['mask'].shape[-1]
                assert float(t['mask'][a]) > 0.5
            else:
                assert 'danger' in t      # discard : features présentes
    # le discard est toujours enregistré avec masque 34
    n_disc = sum(1 for e in eps for t in e['transitions'] if 'head' not in t)
    assert n_disc > 0
    # éval : rien d'enregistré, appels du candidat en argmax RL
    ev = col.play(2, 1, mode='eval', learner_net='policy', seeds=[1, 2],
                  seats=[0, 1])
    assert all(not e['transitions'] for e in ev)
    # learner_net='ref' : appels du SL figé, aucune transition 'head'
    col_r = _mk_calls(d, n_envs=3, seed=12)[1]
    eps_r = col_r.play(4, 1, mode='eval', learner_net='ref', seeds=list(range(4)),
                       seats=[0, 1, 2, 3])
    assert all(not e['transitions'] for e in eps_r)
    # régression : sans --rl-calls, AUCUNE transition 'head'
    pol0 = RLPolicy(os.path.join(d, 'discard.pt'), 'cpu', train_blocks=1,
                    temperature=1.0)
    col0 = Collector(pol0, load_heads(d, 'cpu'), n_envs=3, seed=11,
                     reward_mode='grp')
    tot0, _ = _count_calls(col0.play(6, 1, mode='train'))
    assert tot0 == 0
    print(OK)


def tc3_batch(d):
    print("\n== TC3 : batch multi-têtes (ridge commune, largeurs) ==")
    pol, col = _mk_calls(d, n_envs=3, seed=21)
    eps = col.play(8, 1, mode='train')
    adv = AdvantageEstimator()
    adv.baseline.min_samples = 50      # stub : 8 parties < 3000 décisions
    b = adv.build(eps)
    assert b is not None
    calls_b = b['calls'] or {}
    print(f"    têtes retenues : {sorted(calls_b)} "
          f"(n_calls={b['info']['n_calls']}, ev_calls="
          f"{b['info']['ev_calls']:.3f})")
    assert b['info']['n_calls'] > 0
    tot = sum(cb['n'] for cb in calls_b.values())
    assert tot == b['info']['n_calls']
    for h, cb in calls_b.items():
        n_out = 4 if h == 'chow' else 2
        assert cb['obs'].shape[1:] == (279, 34)
        assert cb['mask'].shape[1] == n_out
        assert cb['logp_old_all'].shape[1] == n_out
        assert cb['adv'].shape == cb['action'].shape == (cb['n'],)
        assert np.isfinite(cb['adv']).all()
        assert cb['n'] >= CALL_MIN_N
    # ridge commune : fitée sur discard + appels (même largeur de features,
    # sinon np.concatenate aurait levé dans _fit) — 9 manche + 1 Phi + 10
    # decision_features + 2 danger = 22 sans priv/probe/seq
    assert adv.baseline.ready
    assert adv.baseline.mu.shape[0] == 22, adv.baseline.mu.shape
    # une tête trop rare est ignorée mais garde ses retours dans la ridge
    for h in ('riichi', 'chow', 'pong', 'kong'):
        if h not in calls_b:
            print(f"    (tête {h} sous CALL_MIN_N={CALL_MIN_N} cette fois)")
    print(OK)


def tc4_ppo(d):
    print("\n== TC4 : PPO multi-familles (grads, early-stop, mesure) ==")
    pol, col = _mk_calls(d, n_envs=3, seed=31, call_blocks=1)
    eps = col.play(8, 1, mode='train')
    b = AdvantageEstimator().build(eps)
    if not b.get('calls'):
        print("    (pas d'appels dans ce tirage : skip)")
        return
    opt = torch.optim.Adam(pol.trainable_parameters(), lr=1e-3)
    before = {h: copy.deepcopy(pol.calls[h]['net'].state_dict())
              for h in pol.calls}
    m = ppo_update(pol, opt, b, 'cpu', epochs=1, minibatch=64,
                   target_kl=0.0, beta_ref=0.05)
    assert m is not None and m['n_calls'] > 0
    print(f"    n={b['info']['n']} n_calls={m['n_calls']} "
          f"klSL={m['kl_ref']:.4f} klD={m['kl_ref_disc']:.4f} "
          f"klC={m['kl_ref_calls']:.4f}")
    moved = []
    for h, c in pol.calls.items():
        sd0, sd1 = before[h], c['net'].state_dict()
        mv = any(not torch.equal(sd0[k], sd1[k]) for k in sd0)
        moved.append((h, mv))
    assert any(mv for _, mv in moved), "aucune tête d'appel n'a bougé"
    # gradients arrivés aux DEUX familles au dernier pas
    assert pol.net.head.conv.weight.grad is not None
    assert pol.calls[sorted(pol.calls)[0]]['net'].head.fc[-1].weight.grad \
        is not None
    # mesure : union pondérée + détail
    ms = measure(pol, b, 'cpu')
    n_d, n_c = ms['n_disc'], ms['n_calls']
    assert ms['kl_ref_calls'] is not None and n_c > 0
    union = (n_d * ms['kl_ref_disc'] + n_c * ms['kl_ref_calls']) / (n_d + n_c)
    assert abs(ms['kl_ref'] - union) < 1e-6
    # têtes figées (calls=None) : la mesure ignore batch['calls'] et retombe
    # sur les métriques discard de la MÊME policy (poids copiés)
    pol0 = RLPolicy(os.path.join(d, 'discard.pt'), 'cpu', train_blocks=1,
                    temperature=1.0)
    pol0.load_state_dict(pol.state_dict())
    ms0 = measure(pol0, b, 'cpu')
    assert ms0['kl_ref_calls'] is None and ms0['n_calls'] == 0
    assert abs(ms0['kl_ref'] - ms['kl_ref_disc']) < 1e-6
    assert abs(ms0['sl_agree'] - ms['sl_agree_disc']) < 1e-6
    assert abs(ms0['entropy'] - ms['entropy_disc']) < 1e-6
    print(OK)


def tc5_save_load(d, tmp):
    print("\n== TC5 : save/reprise/routing des têtes d'appels ==")
    pol = RLPolicy(os.path.join(d, 'discard.pt'), 'cpu', train_blocks=1,
                   temperature=1.0, sl_frozen=d, call_train_blocks=1)
    # biais arbitraire pour distinguer les poids
    for h, c in pol.calls.items():
        with torch.no_grad():
            last = list(c['net'].head.fc.parameters())[-1]
            last += 0.3
    p = os.path.join(tmp, 'calls_ck.pt')
    pol.save(p, step=7)
    ck = torch.load(p, weights_only=False)
    assert 'call_nets' in ck and set(ck['call_nets']) == set(pol.calls)
    assert 'rl3_calls' in ck
    assert not any(k.startswith('call_') for k in ck['policy'])
    # reprise : mêmes poids d'appels
    pol2 = RLPolicy(os.path.join(d, 'discard.pt'), 'cpu', train_blocks=1,
                    temperature=1.0, sl_frozen=d, call_train_blocks=1,
                    init_from=p)
    for h, c in pol.calls.items():
        for (k, v), (_, w) in zip(c['net'].state_dict().items(),
                                  pol2.calls[h]['net'].state_dict().items()):
            assert torch.equal(v, w), (h, k)
    # full_state_dict -> load_state_dict : aller-retour exact
    fsd = pol.full_state_dict()
    assert any(k.startswith('call_riichi.') for k in fsd)
    pol2.load_state_dict(fsd)
    for h, c in pol.calls.items():
        for (k, v), (_, w) in zip(c['net'].state_dict().items(),
                                  pol2.calls[h]['net'].state_dict().items()):
            assert torch.equal(v, w), (h, k)
    # dict de sync (entraînables seuls) : routing correct
    pol3 = RLPolicy(os.path.join(d, 'discard.pt'), 'cpu', train_blocks=1,
                    temperature=1.0, sl_frozen=d, call_train_blocks=1)
    pol3.load_state_dict(pol.sync_state_dict())
    for h, c in pol.calls.items():
        for (k, v), (_, w) in zip(c['net'].state_dict().items(),
                                  pol3.calls[h]['net'].state_dict().items()):
            assert torch.equal(v, w), ('sync', h, k)
    # checkpoint SANS calls dans une policy AVEC : appels restent au SL
    pol4 = RLPolicy(os.path.join(d, 'discard.pt'), 'cpu', train_blocks=1,
                    temperature=1.0, sl_frozen=d, call_train_blocks=1,
                    init_from=os.path.join(d, 'discard.pt'))
    for h, c in pol4.calls.items():
        ref_sd = c['ref'].state_dict()
        for (k, v), (_, w) in zip(c['net'].state_dict().items(),
                                  ref_sd.items()):
            assert torch.equal(v, w), ('sl-init', h, k)
    # policy SANS calls charge un dict complet : clés call_ ignorées
    pol5 = RLPolicy(os.path.join(d, 'discard.pt'), 'cpu', train_blocks=1,
                    temperature=1.0)
    pol5.load_state_dict(fsd)
    print(OK)


def tc6_smoke_train(d, tmp):
    print("\n== TC6 : smoke train --rl-calls, reprise, export ==")
    from mahjong_ai.rl3.train import build_parser, train
    base = ['--sl-discard', os.path.join(d, 'discard.pt'),
            '--sl-frozen', d, '--grp-checkpoint', os.path.join(d, 'grp.pt'),
            '--device', 'cpu', '--n-envs', '4', '--games-per-update', '6',
            '--eval-every', '2', '--eval-games', '8', '--train-blocks', '1',
            '--minibatch', '128', '--seed', '3', '--rl-calls',
            '--call-train-blocks', '1', '--save-every', '1',
            '--export-every', '1']
    out = os.path.join(tmp, 'run_calls')
    train(build_parser().parse_args(
        base + ['--output-dir', out, '--total-updates', '2']))
    ck = torch.load(os.path.join(out, 'latest.pt'), weights_only=False)
    assert 'call_nets' in ck and len(ck['call_nets']) == 4, list(ck)
    assert ck['rl3_state']['calls_on'] is True
    # aperçu périodique --export-every : le dossier d'export contient le
    # discard ET les 4 têtes d'appels dès la sauvegarde du latest
    prev = os.path.join(out, 'export')
    for f in ('discard.pt', 'riichi.pt', 'chow.pt', 'pong.pt', 'kong.pt'):
        assert os.path.isfile(os.path.join(prev, f)), (prev, f)
    prev_h = load_heads(prev, 'cpu')
    assert set(prev_h) == {'riichi', 'chow', 'pong', 'kong'}
    for h in prev_h:
        for k, v in ck['call_nets'][h].items():
            assert torch.equal(v, prev_h[h].state_dict()[k]), ('prev', h, k)
    # reprise : restaure les têtes (upd continue)
    out2 = os.path.join(tmp, 'run_calls2')
    train(build_parser().parse_args(
        base + ['--output-dir', out2, '--total-updates', '3', '--resume',
                os.path.join(out, 'latest.pt')]))
    ck2 = torch.load(os.path.join(out2, 'latest.pt'), weights_only=False)
    assert ck2['rl3_state']['upd'] >= 3
    assert ck2['rl3_state']['calls_on'] is True
    assert set(ck2['call_nets']) == set(ck['call_nets'])
    # export : les 4 têtes RL au format SL, chargeables par load_heads
    from mahjong_ai.rl2.export import export
    exp = os.path.join(tmp, 'exp_calls')
    export(os.path.join(out, 'latest.pt'), exp, d)
    heads = load_heads(exp, 'cpu')
    assert set(heads) == {'riichi', 'chow', 'pong', 'kong'}
    for h in heads:
        for k, v in ck['call_nets'][h].items():
            assert torch.equal(v, heads[h].state_dict()[k]), ('export', h, k)
    # export avec un chemin de FICHIER : fichiers posés dans son dossier
    # parent (pas de dossier nommé 'discard.pt')
    exp_f = os.path.join(tmp, 'exp_file', 'discard.pt')
    export(os.path.join(out, 'latest.pt'), exp_f, d)
    assert os.path.isfile(exp_f), exp_f
    assert os.path.isfile(os.path.join(tmp, 'exp_file', 'riichi.pt'))
    assert not os.path.isdir(os.path.join(tmp, 'exp_file', 'discard.pt'))
    # régression : SANS --rl-calls, aucun call_nets
    out3 = os.path.join(tmp, 'run_nocalls')
    train(build_parser().parse_args(
        ['--sl-discard', os.path.join(d, 'discard.pt'),
         '--sl-frozen', d, '--grp-checkpoint', os.path.join(d, 'grp.pt'),
         '--device', 'cpu', '--n-envs', '4', '--games-per-update', '6',
         '--eval-every', '2', '--eval-games', '8', '--train-blocks', '1',
         '--minibatch', '128', '--seed', '3',
         '--output-dir', out3, '--total-updates', '2']))
    ck3 = torch.load(os.path.join(out3, 'latest.pt'), weights_only=False)
    assert 'call_nets' not in ck3
    assert ck3['rl3_state']['calls_on'] is False
    print(OK)


def tc7_parallel(d, tmp):
    print("\n== TC7 : pool parallèle (collecte, éval, ctrl, watchdog) ==")
    from mahjong_ai.rl3.train import build_parser
    from mahjong_ai.rl3.parallel import ParallelPool
    args = build_parser().parse_args(
        ['--sl-discard', os.path.join(d, 'discard.pt'),
         '--sl-frozen', d, '--grp-checkpoint', os.path.join(d, 'grp.pt'),
         '--device', 'cpu', '--worker-device', 'cpu', '--n-envs', '2',
         '--games-per-update', '4', '--train-blocks', '1',
         '--rl-calls', '--call-train-blocks', '1', '--collect-workers', '2',
         '--output-dir', os.path.join(tmp, 'par')])
    pol = RLPolicy(os.path.join(d, 'discard.pt'), 'cpu', train_blocks=1,
                   temperature=1.0, sl_frozen=d, call_train_blocks=1)
    pool = ParallelPool(args, 2)
    try:
        pool.sync(pol)                       # discard + appels entraînables
        eps = pool.play(4, 1, seed=123)
        assert len(eps) == 4, len(eps)
        ev = pool.paired_eval(8, seed_base=10_000_000)
        assert ev['n'] == 8 and np.isfinite(ev['delta_rank']), ev
        pool.control_replays(eps, 0.5, 1, seed=7)
        # watchdog : un worker tué est détecté AVANT l'envoi (SystemExit
        # clair, jamais de recv() bloquant sans fin)
        pool.procs[0].terminate()
        pool.procs[0].join(timeout=10)
        try:
            pool.play(2, 1, seed=456)
            raise AssertionError('worker mort non détecté')
        except SystemExit as e:
            assert 'est mort' in str(e), e
    finally:
        pool.close()
    print(OK)


if __name__ == '__main__':
    wanted = [a.lower() for a in sys.argv[1:]]
    tmp = tempfile.mkdtemp()
    d = os.path.join(tmp, 'ck')
    make_ckpts(d)
    run = lambda name: not wanted or name in wanted
    if run('tc1'): tc1_policy_equals_sl(d)
    if run('tc2'): tc2_collection(d)
    if run('tc3'): tc3_batch(d)
    if run('tc4'): tc4_ppo(d)
    if run('tc5'): tc5_save_load(d, tmp)
    if run('tc6'): tc6_smoke_train(d, tmp)
    if run('tc7'): tc7_parallel(d, tmp)
    print("\nTOUT OK")
