"""Tests de la couche RL3 (signaux privilégiés + tâches auxiliaires).

    python -m mahjong_ai.test_rl3            # tous (~5 min CPU)
    python -m mahjong_ai.test_rl3 t1 t4      # certains

Invariants vérifiés :
  t1  extraction privilégiée == _danger_labels du moteur, sans muter l'état ;
  t2  capturer les labels ne change PAS la partie jouée (même graine = mêmes
      actions) et n'ajoute rien quand le drapeau est off ;
  t3  baseline informée : sur des retours qui dépendent d'un signal caché, la
      baseline avec features privilégiées bat la baseline sans (hors-échantillon)
      et reste ~0 sur du bruit pur (pas de fuite) ;
  t4  isolation des gradients : PPO ne touche pas les blocs rep ; l'étape rep
      ne touche NI les blocs PPO, NI la tête, NI le préfixe, NI les stats BN ;
  t5  la métrique de gain est honnête : ~0 sur labels aléatoires, > 0 quand les
      labels sont une fonction de l'observation ;
  t6  distillation : la KL de préservation reste sous le plafond ;
  t7  smoke train complet (priv + aux + rep) -> checkpoint 'aux', reprise,
      export lisible en SuphxModel standard ;
  t8  drapeaux off : train inchangé (pas de clé aux, pas de features en plus).
"""
import copy
import os
import sys
import tempfile

import numpy as np
import torch

from mahjong_ai.test_rl2 import make_ckpts, mk
from mahjong_ai.envs.multi_agent import MultiAgentMahjongEnv, DISCARD
from mahjong_ai.rl2.priv import extract, PRIV_DIM
from mahjong_ai.rl2.advantage import AdvantageEstimator, RidgeBaseline
from mahjong_ai.rl2.update import ppo_update
from mahjong_ai.rl2.auxiliary import (AuxHeads, rep_update, measure_aux,
                                parse_weights, TASKS)

OK = '    OK'


def play_rounds(n_games, seed=0):
    """Décisions DISCARD réelles du moteur (joueur aléatoire)."""
    rng = np.random.RandomState(seed)
    out = []
    for g in range(n_games):
        env = MultiAgentMahjongEnv(seed=seed * 100 + g)
        req = env.reset_round()
        steps = 0
        while req is not None and steps < 400:
            steps += 1
            mask = np.asarray(req['mask'], dtype=np.float32)
            if req['action_type'] == DISCARD:
                out.append((env, req['seat'], mask.copy()))
                yield env, req['seat'], mask.copy()
            legal = np.nonzero(mask > 0.5)[0]
            a = int(rng.choice(legal)) if len(legal) else 0
            res = env.step(a)
            req = res['next_request'] if not res['round_done'] else None


def t1_extract_matches_engine():
    print("\n== T1 : extraction privilégiée == moteur ==")
    n = 0
    for env, seat, mask in play_rounds(4, seed=1):
        h0 = [h.copy() for h in env.hands]
        priv, aux = extract(env, seat, mask)
        assert np.array_equal(aux['wt'].astype(np.float32),
                              env._danger_labels(seat)), "attentes != moteur"
        assert all(np.array_equal(a, b) for a, b in zip(h0, env.hands)), \
            "extract a muté l'état"
        for i, o in enumerate(env._others(seat)):
            assert np.array_equal(aux['oh'][i], env.hands[o])
        assert priv.shape == (PRIV_DIM,) and np.isfinite(priv).all()
        assert 0.0 <= priv.min() and priv.max() <= 1.0 + 1e-6
        p2, _ = extract(env, seat, mask)
        assert np.array_equal(priv, p2), "non déterministe"
        n += 1
    print(f"    {n} décisions vérifiées")
    print(OK)


def t2_collection_unchanged(d):
    print("\n== T2 : capturer les labels ne change pas la partie ==")
    def run(priv):
        torch.manual_seed(0)      # le collecteur échantillonne via le RNG global
        pol, col = mk(d, blocks=1, n_envs=2, seed=11)
        col.collect_priv = priv
        eps = col.play(2, 1, mode='train')
        return [(t['seat'], t['action']) for e in eps for t in e['transitions']], eps
    a_off, eps_off = run(False)
    a_on, eps_on = run(True)
    assert a_off == a_on and len(a_on) > 50, "la capture a modifié le jeu"
    assert all('priv' not in t for e in eps_off for t in e['transitions'])
    ts = [t for e in eps_on for t in e['transitions']]
    assert all(t['priv'].shape == (PRIV_DIM,) and t['aux']['oh'].shape == (3, 34)
               and t['aux']['wt'].shape == (34,) and t['aux']['tp'].shape == (3,)
               for t in ts)
    print(f"    {len(ts)} transitions identiques avec/sans capture")
    print(OK)


def _ev(y, p):
    return 1.0 - np.var(y - p) / max(np.var(y), 1e-12)


def t3_informed_baseline():
    print("\n== T3 : baseline informée (hors-échantillon) ==")
    rng = np.random.RandomState(0)
    d_obs = 24

    def data(n, signal):
        X = rng.randn(n, d_obs).astype(np.float32)
        z = rng.rand(n, PRIV_DIM).astype(np.float32)           # signaux cachés
        y = 0.2 * X[:, 0] + (3.0 * (z[:, 0] - 0.5) * z[:, 7] * 4 if signal
                             else 0.0) + 2.0 * rng.randn(n)
        return X, z, y.astype(np.float32)

    for signal in (True, False):
        Xs, zs, ys = data(20000, signal)
        Xt, zt, yt = data(5000, signal)
        b0, b1 = RidgeBaseline(min_samples=500), RidgeBaseline(min_samples=500)
        for s in range(0, 20000, 2000):
            b0.add(Xs[s:s + 2000], ys[s:s + 2000])
            b1.add(np.concatenate([Xs, zs], 1)[s:s + 2000], ys[s:s + 2000])
        e0 = _ev(yt, b0.predict(Xt))
        e1 = _ev(yt, b1.predict(np.concatenate([Xt, zt], 1)))
        print(f"    signal caché={signal!s:5}  EV sans={e0:+.3f}  avec={e1:+.3f}")
        if signal:
            assert e1 > e0 + 0.05, "la baseline informée n'aide pas"
        else:
            assert e1 > e0 - 0.02, "fuite/dégradation sur bruit pur"
    print(OK)


def _batch(d, n_games=3, seed=0):
    pol, col = mk(d, blocks=1, n_envs=3, seed=seed)
    col.collect_priv = True
    eps = col.play(n_games, 1, mode='train')
    return pol, AdvantageEstimator(priv=True).build(eps)


def t4_gradient_isolation(d):
    print("\n== T4 : isolation des gradients PPO / rep ==")
    from mahjong_ai.rl2.policy import RLPolicy
    from mahjong_ai.rl2.collector import Collector, load_heads, load_grp
    pol = RLPolicy(os.path.join(d, 'discard.pt'), 'cpu', train_blocks=1,
                   rep_blocks=1, temperature=1.0)
    col = Collector(pol, load_heads(d, 'cpu'), grp=load_grp(os.path.join(d, 'grp.pt')),
                    n_envs=3, seed=0, reward_mode='grp')
    col.collect_priv = True
    batch = AdvantageEstimator(priv=True).build(col.play(3, 1, mode='train'))
    assert pol.first_rep == pol.first_trainable - 1
    nb = len(pol.net.trunk.blocks)
    snap = copy.deepcopy(pol.net.state_dict())

    def moved(before):
        after = pol.net.state_dict()
        return [k for k in before if not torch.equal(before[k], after[k])]

    # PPO seul : ne touche JAMAIS les blocs rep
    opt = torch.optim.Adam(pol.trainable_parameters(), lr=1e-3)
    ppo_update(pol, opt, batch, 'cpu', epochs=1, minibatch=128, target_kl=0)
    m = moved(snap)
    rep_key = f"trunk.blocks.{pol.first_rep}."
    assert m and not any(k.startswith(rep_key) for k in m), m
    assert not any('running' in k or 'num_batches' in k for k in m)

    # étape rep seule : ne touche que les blocs rep
    snap2 = copy.deepcopy(pol.net.state_dict())
    aux = AuxHeads(pol.arch['channels'], 64)
    ow = {k: 1.0 for k in TASKS}
    opt_rep = torch.optim.Adam([
        {'params': list(aux.parameters()), 'lr': 1e-3},
        {'params': pol.rep_parameters(), 'lr': 1e-3}])
    r = rep_update(pol, aux, opt_rep, batch, 'cpu', ow, epochs=1,
                   minibatch=128, kl_max=10.0)
    m2 = moved(snap2)
    assert m2 and all(k.startswith(rep_key) for k in m2), m2
    assert not any('running' in k or 'num_batches' in k for k in m2)
    assert all(not p.requires_grad for p in pol.rep_parameters())
    assert pol.rep_drift() > 0
    # têtes seules (échauffement) : le réseau est intact au bit près
    snap3 = copy.deepcopy(pol.net.state_dict())
    rep_update(pol, aux, opt_rep, batch, 'cpu', ow, epochs=1, minibatch=128,
               heads_only=True)
    assert not moved(snap3), "heads_only a modifié le réseau"
    print(f"    PPO touche {len(m)} tenseurs (hors rep) ; rep touche {len(m2)} "
          f"(tous dans {rep_key}*) ; heads_only: 0")
    print(OK)


def t5_gain_is_honest(d):
    print("\n== T5 : le gain mesure vraiment de l'information ==")
    pol, batch = _batch(d, n_games=4, seed=2)
    A = batch['aux']
    n = len(A['valid'])
    ow = {k: 1.0 for k in TASKS}
    aux = AuxHeads(pol.arch['channels'], 64)
    opt = torch.optim.Adam(aux.parameters(), lr=3e-3)

    # (a) labels ALÉATOIRES : le gain doit rester <= ~0 (pas de gain gratuit)
    rng = np.random.RandomState(0)
    rand = {'oh': rng.randint(0, 3, (n, 3, 34)).astype(np.uint8),
            'wt': rng.randint(0, 2, (n, 34)).astype(np.uint8),
            'tp': rng.randint(0, 2, (n, 3)).astype(np.uint8),
            'rk': rng.randint(0, 4, n), 'valid': A['valid']}
    b_rand = dict(batch, aux=rand)
    for _ in range(25):
        rep_update(pol, aux, opt, b_rand, 'cpu', ow, minibatch=64,
                   heads_only=True)
    fresh = {'oh': rng.randint(0, 3, (n, 3, 34)).astype(np.uint8),
             'wt': rng.randint(0, 2, (n, 34)).astype(np.uint8),
             'tp': rng.randint(0, 2, (n, 3)).astype(np.uint8),
             'rk': rng.randint(0, 4, n), 'valid': A['valid']}
    g_rand = measure_aux(pol, aux, dict(batch, aux=fresh), 'cpu', list(TASKS))
    print("    gain sur labels aléatoires (frais) :",
          {k: round(v, 3) for k, v in g_rand.items()})
    assert max(g_rand.values()) < 0.05, "gain fantôme sur du bruit"

    # (b) labels = FONCTION de l'observation : le gain doit devenir net
    aux2 = AuxHeads(pol.arch['channels'], 64)
    opt2 = torch.optim.Adam(aux2.parameters(), lr=3e-3)
    obs = batch['obs'].astype(np.float32)
    f = (obs[:, 0, :] > 0).astype(np.uint8)            # canal 0 : 1 tuile/type
    lab = {'oh': np.repeat(f[:, None, :], 3, 1), 'wt': f,
           'tp': np.zeros((n, 3), np.uint8), 'rk': np.zeros(n, np.int64),
           'valid': A['valid']}
    b_fn = dict(batch, aux=lab)
    tasks = ['oh', 'wt']
    for _ in range(60):
        rep_update(pol, aux2, opt2, b_fn, 'cpu', {k: 1.0 for k in tasks},
                   minibatch=64, heads_only=True)
    g_fn = measure_aux(pol, aux2, b_fn, 'cpu', tasks)
    print("    gain sur labels fonction de l'obs :",
          {k: round(v, 3) for k, v in g_fn.items()})
    assert min(g_fn.values()) > 0.2, g_fn

    # (c) évènement rare ABSENT du batch : gain non défini (NaN), pas d'explosion
    none = {'oh': np.zeros((n, 3, 34), np.uint8), 'wt': np.zeros((n, 34), np.uint8),
            'tp': np.zeros((n, 3), np.uint8), 'rk': np.zeros(n, np.int64),
            'valid': A['valid']}
    g0 = measure_aux(pol, aux, dict(batch, aux=none), 'cpu', list(TASKS))
    print("    batch sans aucun positif :",
          {k: ('n/a' if v != v else round(v, 3)) for k, v in g0.items()})
    assert all(g0[k] != g0[k] for k in ('oh', 'wt', 'tp')), g0
    print(OK)


def t11_prior_init(d):
    print("\n== T11 : tête auxiliaire initialisée au taux de base ==")
    pol, batch = _batch(d, n_games=3, seed=6)
    n = len(batch['aux']['valid'])
    rng = np.random.RandomState(1)
    rare = {'oh': (rng.rand(n, 3, 34) < 0.03).astype(np.uint8),
            'wt': (rng.rand(n, 34) < 0.02).astype(np.uint8),
            'tp': (rng.rand(n, 3) < 0.05).astype(np.uint8),
            'rk': rng.randint(0, 4, n), 'valid': batch['aux']['valid']}
    b = dict(batch, aux=rare)
    aux = AuxHeads(pol.arch['channels'], 64)
    g = measure_aux(pol, aux, b, 'cpu', list(TASKS))
    print("    gain à l'étape 0 (labels rares, tête neuve) :",
          {k: round(v, 3) for k, v in g.items()})
    assert min(g.values()) > -0.5, g           # sans init : ~ -20 a -100
    print(OK)


def t6_distillation(d):
    print("\n== T6 : la distillation préserve le comportement ==")
    from mahjong_ai.rl2.policy import RLPolicy, exact_kl, masked_logits
    from mahjong_ai.rl2.collector import Collector, load_heads, load_grp
    pol = RLPolicy(os.path.join(d, 'discard.pt'), 'cpu', train_blocks=1,
                   rep_blocks=1, temperature=1.0)
    col = Collector(pol, load_heads(d, 'cpu'), grp=load_grp(os.path.join(d, 'grp.pt')),
                    n_envs=3, seed=4, reward_mode='grp')
    col.collect_priv = True
    batch = AdvantageEstimator(priv=True).build(col.play(3, 1, mode='train'))
    aux = AuxHeads(pol.arch['channels'], 64)
    opt = torch.optim.Adam([{'params': list(aux.parameters()), 'lr': 3e-3},
                            {'params': pol.rep_parameters(), 'lr': 3e-3}])
    x = torch.as_tensor(batch['obs'][:256]).float()
    m = torch.as_tensor(batch['mask'][:256]).float()

    def lp():
        with torch.no_grad():
            return torch.log_softmax(masked_logits(pol.net(x), m, 1.0), -1)

    before = lp()
    for _ in range(3):
        r = rep_update(pol, aux, opt, batch, 'cpu', {k: 1.0 for k in TASKS},
                       aux_weight=5.0, kl_weight=20.0, kl_max=0.002,
                       epochs=2, minibatch=128)
    kl = float(exact_kl(before, lp()).mean())
    print(f"    KL cumulée après 3 étapes rep (aux_weight=5) : {kl:.5f}  "
          f"dernier kl_t={r['kl_t']:.5f} arrêt={r['stopped']}")
    assert kl < 0.05, kl
    # sans distillation et avec fort poids aux, la dérive est strictement plus grande
    pol2 = RLPolicy(os.path.join(d, 'discard.pt'), 'cpu', train_blocks=1,
                    rep_blocks=1, temperature=1.0)
    aux2 = AuxHeads(pol2.arch['channels'], 64)
    opt2 = torch.optim.Adam([{'params': list(aux2.parameters()), 'lr': 3e-3},
                             {'params': pol2.rep_parameters(), 'lr': 3e-3}])
    with torch.no_grad():
        b2 = torch.log_softmax(masked_logits(pol2.net(x), m, 1.0), -1)
    for _ in range(3):
        rep_update(pol2, aux2, opt2, batch, 'cpu', {k: 1.0 for k in TASKS},
                   aux_weight=5.0, kl_weight=0.0, kl_max=1e9, epochs=2,
                   minibatch=128)
    with torch.no_grad():
        kl2 = float(exact_kl(b2, torch.log_softmax(
            masked_logits(pol2.net(x), m, 1.0), -1)).mean())
    print(f"    KL sans distillation : {kl2:.5f}")
    assert kl2 > kl, "la distillation ne protège pas"
    print(OK)


def t7_smoke_train(d, tmp):
    print("\n== T7 : smoke train priv+aux+rep, reprise, export ==")
    from mahjong_ai.rl2.train import build_parser, train
    base = ['--sl-discard', os.path.join(d, 'discard.pt'),
            '--sl-frozen', d, '--grp-checkpoint', os.path.join(d, 'grp.pt'),
            '--device', 'cpu', '--n-envs', '4', '--games-per-update', '6',
            '--eval-every', '2', '--eval-games', '8', '--train-blocks', '1',
            '--minibatch', '128', '--seed', '3', '--priv-baseline',
            '--aux-weight', '1.0', '--aux-warmup', '1', '--rep-blocks', '1',
            '--rep-lr', '1e-4', '--aux-hidden', '64']
    out = os.path.join(tmp, 'run_rl3')
    train(build_parser().parse_args(
        base + ['--output-dir', out, '--total-updates', '3']))
    ck = torch.load(os.path.join(out, 'latest.pt'), weights_only=False)
    assert 'aux' in ck and 'aux_cfg' in ck, list(ck)
    # reprise : charge poids + têtes
    out2 = os.path.join(tmp, 'run_rl3b')
    train(build_parser().parse_args(
        base + ['--output-dir', out2, '--total-updates', '2', '--resume',
                os.path.join(out, 'latest.pt')]))
    # export : un SuphxModel standard, sans clé auxiliaire
    from mahjong_ai.agents.suphx_cnn import build_model, N_CHANNELS
    from mahjong_ai.rl2.export import export
    exp = os.path.join(tmp, 'exp')
    export(os.path.join(out, 'latest.pt'), exp, d)
    e = torch.load(os.path.join(exp, 'discard.pt'), weights_only=False)
    cfg = e['config']
    m = build_model('discard', channels=cfg['channels'],
                    n_blocks=cfg['n_blocks'], in_channels=N_CHANNELS)
    m.load_state_dict(e['model_state_dict'])
    print(OK)


def t9_dist_sync_includes_rep(d):
    print("\n== T9 : la synchro distribuée envoie aussi les blocs rep ==")
    from mahjong_ai.rl2.policy import RLPolicy
    from mahjong_ai.rl2 import dist
    pol = RLPolicy(os.path.join(d, 'discard.pt'), 'cpu', train_blocks=1,
                   rep_blocks=1, temperature=1.0)
    sent = []

    class Hub:
        def sync(self, b):
            sent.append(b)

    rc = object.__new__(dist.RemoteCollector)
    rc.hub, rc._synced = Hub(), True
    rc.sync(pol)
    keys = set(dist.bytes_to_tensors(sent[0]).keys())
    rep_key = f"trunk.blocks.{pol.first_rep}."
    assert any(k.startswith(rep_key) for k in keys), sorted(keys)
    assert any(k.startswith('head.') for k in keys)
    # sans rep_blocks : comportement historique (aucun bloc rep)
    pol0 = RLPolicy(os.path.join(d, 'discard.pt'), 'cpu', train_blocks=1,
                    temperature=1.0)
    rc.sync(pol0)
    keys0 = set(dist.bytes_to_tensors(sent[1]).keys())
    assert not any(k.startswith(rep_key) for k in keys0)
    print(f"    {len(keys)} tenseurs envoyés (dont le bloc rep) ; "
          f"{len(keys0)} sans rep_blocks")
    print(OK)


def t8_flags_off(d):
    print("\n== T8 : drapeaux off = comportement rl2 ==")
    pol, col = mk(d, blocks=1, n_envs=2, seed=5)
    assert col.collect_priv is False
    eps = col.play(2, 1, mode='train')
    adv = AdvantageEstimator()
    b = adv.build(eps)
    assert b['aux'] is None and adv.priv is False
    n_off = adv.baseline.mu.shape[0] if getattr(adv.baseline, 'mu', None) is not None else None
    col2 = mk(d, blocks=1, n_envs=2, seed=5)[1]
    col2.collect_priv = True
    adv2 = AdvantageEstimator(priv=True)
    adv2.build(col2.play(2, 1, mode='train'))
    if n_off is not None and getattr(adv2.baseline, 'mu', None) is not None:
        assert adv2.baseline.mu.shape[0] == n_off + PRIV_DIM
    print(OK)


def t10_dist_labels_flow(d, tmp, port=58731):
    """Les labels privilégiés traversent les workers et le batch les contient."""
    print("\n== T10 : train distribué avec priv+aux+rep ==")
    from mahjong_ai.rl2.train import build_parser, train
    out = os.path.join(tmp, 'dist_rl3')
    args = build_parser().parse_args([
        '--sl-discard', os.path.join(d, 'discard.pt'), '--sl-frozen', d,
        '--grp-checkpoint', os.path.join(d, 'grp.pt'),
        '--output-dir', out, '--device', 'cpu', '--games-per-update', '8',
        '--total-updates', '3', '--eval-every', '3', '--eval-games', '8',
        '--train-blocks', '1', '--minibatch', '128', '--seed', '5',
        '--serve', f'127.0.0.1:{port}', '--authkey', 'k10',
        '--local-workers', '2', '--worker-n-envs', '4', '--min-workers', '2',
        '--max-staleness', '0',
        '--priv-baseline', '--aux-weight', '1.0', '--aux-warmup', '1',
        '--rep-blocks', '1', '--rep-lr', '1e-4', '--aux-hidden', '64'])
    train(args)
    ck = torch.load(os.path.join(out, 'latest.pt'), weights_only=False)
    assert 'aux' in ck
    print(OK)


if __name__ == '__main__':
    wanted = [a.lower() for a in sys.argv[1:]]
    tmp = tempfile.mkdtemp()
    d = os.path.join(tmp, 'ck')
    make_ckpts(d)
    run = lambda name: not wanted or name in wanted
    if run('t1'): t1_extract_matches_engine()
    if run('t2'): t2_collection_unchanged(d)
    if run('t3'): t3_informed_baseline()
    if run('t4'): t4_gradient_isolation(d)
    if run('t5'): t5_gain_is_honest(d)
    if run('t6'): t6_distillation(d)
    if run('t7'): t7_smoke_train(d, tmp)
    if run('t8'): t8_flags_off(d)
    if run('t9'): t9_dist_sync_includes_rep(d)
    if run('t10'): t10_dist_labels_flow(d, tmp)
    if run('t11'): t11_prior_init(d)
    print("\nTous les tests RL3 demandés passent.")
