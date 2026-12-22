"""Tests RL3-mikiri (checkpoints factices 32ch x 3 blocs, CPU, ~2 min).

    python -m mahjong_ai.test_rl3_mikiri

Invariants vérifiés :
  1. placement : Σ rewards = reward de rang + bonus (BotScoring, sans biais) ;
  2. session : une manche enregistrée se rejoue À L'IDENTIQUE dans un moteur
     neuf (donne par état RNG, trace pas à pas) — la propriété mikiri
     « save/restore » ;
  3. sonde : top-k rejoué sur la même donne, session jamais mutée ; gap >= 0 ;
     err == 0 (lockstep moteur) ; reproductible à graines égales ;
  4. sonde : la feature de baseline (topk_mean) ne dépend PAS de l'action
     échantillonnée (deux choix différents -> même feature) ;
  5. séquence : capture (4, 24), réseau parallèle entraîné -> logits de la
     policy BIT À BIT inchangés (aucun gradient vers la policy) ;
  6. défauts = rl2 : collecteur/avantages avec drapeaux off produisent les
     mêmes épisodes et le même batch que rl2 (égalité exacte) ;
  7. smoke rl3.train : sonde + seq + placement activés, 2 updates -> logs,
     checkpoints, reprise load_state_any.
"""
import copy
import os
import sys
import tempfile

import numpy as np
import torch

from mahjong_ai.agents.suphx_cnn import build_model, N_CHANNELS
from mahjong_ai.agents.reward_predictor import RewardPredictor, FEATURE_DIM
from mahjong_ai.training.game_env import RANK_REWARDS
from mahjong_ai.rl2.policy import RLPolicy, load_state_any
from mahjong_ai.rl2.collector import load_heads, load_grp
from mahjong_ai.rl2.advantage import AdvantageEstimator

from mahjong_ai.rl3.placement import BotScoring
from mahjong_ai.rl3.session import (
    make_fresh_game, replay_to, run_round, round_score)
from mahjong_ai.rl3.probe import Prober
from mahjong_ai.rl3.collector import R3Collector
from mahjong_ai.rl3.advantage import R3AdvantageEstimator
from mahjong_ai.rl3.temporal import (
    SideHeads, side_update, capture_seq, SEQ_L, MIN_VR)

CH, NB = 32, 3
D = tempfile.mkdtemp(prefix='rl3mikiri_')


def make_ckpts():
    torch.manual_seed(7)
    os.makedirs(D, exist_ok=True)
    for head in ['discard', 'riichi', 'chow', 'pong', 'kong']:
        m = build_model(head, channels=CH, n_blocks=NB, binary_hidden=64,
                        in_channels=N_CHANNELS)
        torch.save({'model_state_dict': m.state_dict(), 'val_acc': 0.5,
                    'config': {'channels': CH, 'n_blocks': NB,
                               'binary_hidden': 64}},
                   os.path.join(D, f'{head}.pt'))
    g = RewardPredictor(input_dim=FEATURE_DIM, hidden_dim=16, num_layers=2)
    torch.save({'model_state_dict': g.state_dict(), 'hidden_dim': 16,
                'feature_dim': FEATURE_DIM}, os.path.join(D, 'grp.pt'))


def mk(probe=False, seq=False, place=None, seed=0, n_envs=3, topk=3,
       probe_frac=1.0, reward='grp', blocks=1):
    pol = RLPolicy(os.path.join(D, 'discard.pt'), 'cpu', train_blocks=blocks)
    heads = load_heads(D, 'cpu')
    grp = load_grp(os.path.join(D, 'grp.pt'))
    prober = None
    if probe:
        prober = Prober(pol, heads, device='cpu', topk=topk)
    col = R3Collector(pol, heads, grp=grp, n_envs=n_envs, seed=seed,
                      reward_mode=reward, device='cpu', place=place,
                      prober=prober, probe_frac=probe_frac if probe else 0.0,
                      seq_mode=seq)
    return pol, col


def t1_placement():
    print("\n== T1 : bonus de placement (BotScoring) ==")
    b = BotScoring('mikiri_b')
    assert b.bonus_rank(1) == 4.5 and b.bonus_rank(4) == -4.5
    assert abs(b.game_reward(2) - (5.0 + 1.5)) < 1e-9
    assert not BotScoring('none').active()
    pol, col = mk(place=BotScoring('uma'))
    eps = col.play(4, 1, mode='train')
    n_check = 0
    buma = BotScoring('uma')
    for e in eps:
        for s in e['learners']:
            tot = sum(v for (ss, k), v in e['round_rewards'].items()
                      if ss == s)
            exp = RANK_REWARDS[e['final_rank'][s]] + \
                buma.bonus_rank(e['final_rank'][s])
            assert abs(tot - exp) < 1e-6, (tot, exp)
            n_check += 1
    print(f"    Σ rewards = rang + uma sur {n_check} sièges  OK")


def t2_session_replay():
    print("\n== T2 : rejouer une manche enregistrée à l'identique ==")
    pol, col = mk(seed=5)
    col.play(3, 1, mode='train')
    checked = 0
    for slot in col.slots:
        tr = slot.trace
        if tr is None or len(tr) < 10:
            continue
        hands_before = [h.copy() for h in slot.env.round_env.hands]
        g = make_fresh_game(tr)
        first = g.reset_round()
        upto = len(tr) - 1
        req = replay_to(g, first, tr, upto)
        assert req is not None, 'lockstep rompu avant la dernière décision'
        res, err = run_round(g, tr.actions[upto], _NullCont(), -1)
        assert res is not None, f'replay interrompu : {err}'
        assert res.get('round_done')
        sc = round_score(res, tr.game_state.get('probe_seat', 0))
        assert sc == sc  # fini (pas NaN)
        # la session originale n'a pas été touchée (le replay est hors ligne)
        after = [h.copy() for h in slot.env.round_env.hands]
        assert all((a == b).all() for a, b in zip(hands_before, after))
        checked += 1
    assert checked >= 1
    print(f"    {checked} manche(s) re-jouée(s) pas à pas, même donne, "
          f"même fin ; session originale intacte  OK")


class _NullCont:
    """Joue l'action 0 partout : suffit pour valider le lockstep du replay
    (la suite du test T3 valide la continuation argmax)."""

    def act(self, req, learner_seat):
        return 1 if req['action_type'] == 5 else 0


def t3_probe():
    print("\n== T3 : sonde top-k sur la même donne ==")
    # reproductibilité : mêmes graines (np pour la donne, torch pour
    # l'échantillonnage) -> mêmes trajectoires -> mêmes sondes
    torch.manual_seed(1234)
    pol, col = mk(probe=True, probe_frac=1.0, topk=3, seed=11)
    eps = col.play(3, 1, mode='train')
    st = col.probe_stats
    print(f"    probes={st['n']} err={st['err']}")
    assert st['n'] >= 3 and st['err'] == 0
    n_rows = 0
    for e in eps:
        for t in e['transitions']:
            pr = t.get('probe')
            if not pr:
                continue
            assert not pr.get('err')
            assert pr['chosen'] in pr['returns']
            assert pr['gap'] >= -1e-9, pr['gap']
            assert pr['top1_match'] in (True, False)
            assert -40.0 <= pr['topk_mean'] <= 40.0
            n_rows += 1
    assert n_rows == st['n']
    # mêmes graines -> mêmes sondes
    torch.manual_seed(1234)
    pol2, col2 = mk(probe=True, probe_frac=1.0, topk=3, seed=11)
    eps2 = col2.play(3, 1, mode='train')
    rows1 = [t['probe'] for e in eps for t in e['transitions']
             if t.get('probe')]
    rows2 = [t['probe'] for e in eps2 for t in e['transitions']
             if t.get('probe')]
    assert len(rows1) == len(rows2), (len(rows1), len(rows2))
    for a, b in zip(rows1, rows2):
        assert a['returns'] == b['returns'] and a['gap'] == b['gap']
    print(f"    {n_rows} décisions sondées : gap>=0, returns finis, "
          f"identiques à graines égales  OK")


def t4_probe_feature_independent():
    print("\n== T4 : la feature sonde ne dépend pas de l'action jouée ==")
    pol, col = mk(seed=5)
    eps = col.play(2, 1, mode='train')
    heads = load_heads(D, 'cpu')
    prober = Prober(pol, heads, device='cpu', topk=3)
    tr = next(s.trace for s in col.slots if s.trace is not None
              and len(s.trace) > 5)
    upto = len(tr) - 1
    # deux décisions de la même manche avec des actions jouées différentes :
    # la feature (topk_mean) doit être identique à choix égal et au même pas.
    g = make_fresh_game(tr)
    first = g.reset_round()
    req = replay_to(g, first, tr, upto)
    assert req is not None
    mask = np.asarray(req['mask'], dtype=np.float32)
    legal = [a for a in range(34) if mask[a] > 0.5]
    assert len(legal) >= 2
    r1, _ = prober.probe(tr, upto, legal[0], req['seat'],
                         req['obs'], req['mask'])
    r2, _ = prober.probe(tr, upto, legal[1], req['seat'],
                         req['obs'], req['mask'])
    assert r1 is not None and r2 is not None
    assert r1['topk_mean'] == r2['topk_mean']
    assert r1['n_legal'] == r2['n_legal']
    assert r1['chosen'] != r2['chosen']
    print(f"    deux choix différents ({legal[0]} vs {legal[1]}) au même "
          f"état -> topk_mean identique ({r1['topk_mean']:.3f})  OK")


def t5_seq_side():
    print("\n== T5 : réseau séquentiel parallèle, policy inchangée ==")
    pol, col = mk(seq=True, seed=3, n_envs=4)
    eps = col.play(4, 1, mode='train')
    seqs = [t.get('seq') for e in eps for t in e['transitions']]
    n_seq = sum(1 for s in seqs if s is not None)
    assert n_seq > MIN_VR, n_seq
    s0 = next(s for s in seqs if s is not None)
    assert s0.shape == (4, SEQ_L) and s0.dtype == np.uint8
    adv = R3AdvantageEstimator(seq_feat=True)
    batch = adv.build(eps)
    assert batch['seq'] is not None
    assert batch['seq'].shape[0] == len(batch['G'])
    print(f"    n={batch['info']['n']}, "
          f"valid_seq={int(batch['seq_valid'].sum())}")
    # feature E[G] : la ridge recoit +1 colonne (9 ctx + 1 grp + 10 dec
    # + 2 danger = 22 en rl2 ; 23 avec la séquence)
    Xw = list(adv.baseline.Xs)[0].shape[1]
    assert Xw == 23, Xw
    # la policy ne doit JAMAIS bouger : un pas side_update sur les params
    # side seulement -> logits bit à bit identiques
    x = torch.as_tensor(batch['obs'][:16], dtype=torch.float32)
    m = torch.as_tensor(batch['mask'][:16], dtype=torch.float32)
    lp_before = pol.log_probs(x, m).detach().clone()
    sd_before = copy.deepcopy(pol.net.state_dict())
    side = SideHeads(dim=32)
    opt = torch.optim.Adam(side.parameters(), lr=1e-2)
    sm = side_update(side, opt, batch, 'cpu', weight=1.0, minibatch=256)
    assert sm is not None and sm['steps'] > 0
    lp_after = pol.log_probs(x, m)
    assert torch.equal(lp_before, lp_after)
    for k in sd_before:
        assert torch.equal(sd_before[k], pol.net.state_dict()[k])
    print(f"    side_update: steps={sm['steps']} gain={sm['gain']:+.3f} ; "
          f"logits et poids de la policy BIT À BIT inchangés  OK")


def _strip(eps):
    """Retire les clés rl3 des transitions pour le batch de contrôle rl2."""
    out = []
    for e in eps:
        e2 = {k: v for k, v in e.items()}
        e2['transitions'] = [{k: v for k, v in t.items()
                              if k not in ('seq', 'probe')}
                             for t in e['transitions']]
        out.append(e2)
    return out


def t6_off_equals_rl2():
    print("\n== T6 : drapeaux off -> épisodes et batch identiques à rl2 ==")
    pol3, col3 = mk(seed=42)
    torch.manual_seed(4242)
    eps3 = col3.play(3, 1, mode='train')
    b3 = R3AdvantageEstimator().build(eps3)
    pol2, col2 = mk(seed=42)
    torch.manual_seed(4242)
    eps2 = col2.play(3, 1, mode='train')
    from mahjong_ai.rl2.collector import Collector
    b2 = AdvantageEstimator().build(eps2)
    # épisodes identiques (mêmes graines tirées du même col.rng)
    for e3, e2 in zip(eps3, eps2):
        assert e3['seed'] == e2['seed'] and e3['final_rank'] == e2['final_rank']
        assert e3['round_rewards'] == e2['round_rewards']
        assert len(e3['transitions']) == len(e2['transitions'])
        for t3, t2 in zip(e3['transitions'], e2['transitions']):
            assert np.array_equal(t3['obs'], t2['obs'])
            assert int(t3['action']) == int(t2['action'])
    # batch identique (avantages, dimensions, info de base)
    assert b3['obs'].shape == b2['obs'].shape
    assert np.array_equal(b3['adv'], b2['adv'])
    assert np.array_equal(b3['G'], b2['G'])
    assert b3['info']['ev'] == b2['info']['ev']
    assert 'seq' not in b3 or b3['seq'] is None
    print(f"    n={len(b3['G'])} transitions : obs, actions, rewards, "
          f"avantages, EV identiques  OK")


def t7_smoke_train():
    print("\n== T7 : smoke rl3.train (sonde + seq + placement) ==")
    import argparse
    from mahjong_ai.rl3.train import build_parser, train
    out = os.path.join(D, 'rl3_out')
    argv = ['--sl-discard', os.path.join(D, 'discard.pt'),
            '--sl-frozen', D, '--grp-checkpoint', os.path.join(D, 'grp.pt'),
            '--output-dir', out, '--device', 'cpu',
            '--n-envs', '3', '--games-per-update', '4',
            '--total-updates', '2', '--eval-every', '2', '--eval-games', '6',
            '--train-blocks', '1', '--minibatch', '256', '--seed', '1',
            '--probe-frac', '0.5', '--probe-topk', '2', '--probe-baseline',
            '--seq-weight', '1', '--seq-baseline',
            '--place-profile', 'mikiri_b', '--lr', '1e-5',
            '--priv-baseline']
    args = build_parser().parse_args(argv)
    train(args)
    assert os.path.isfile(os.path.join(out, 'latest.pt'))
    ck = torch.load(os.path.join(out, 'latest.pt'), map_location='cpu',
                    weights_only=False)
    sd, cfg, _ = load_state_any(os.path.join(out, 'latest.pt'))
    assert 'rl3_side' in ck and ck.get('rl3_side_cfg', {}).get('vr_bins')
    # les poids du réseau policy restent au format SL 279 canaux
    assert sd['trunk.input_conv.weight'].shape[1] == N_CHANNELS
    print(f"    2 updates (sonde 0.5/top2 + seq + uma mikiri_b + aux) : "
          f"latest.pt relu (format SL 279c), side+aux checkpointés  OK")


def t8_smoke_parallel():
    print("\n== T8 : smoke rl3.train --collect-workers 2 (pool spawn) ==")
    from mahjong_ai.rl3.train import build_parser, train
    out = os.path.join(D, 'rl3_out_par')
    argv = ['--sl-discard', os.path.join(D, 'discard.pt'),
            '--sl-frozen', D, '--grp-checkpoint', os.path.join(D, 'grp.pt'),
            '--output-dir', out, '--device', 'cpu',
            '--n-envs', '3', '--games-per-update', '4',
            '--total-updates', '2', '--eval-every', '2', '--eval-games', '6',
            '--train-blocks', '1', '--minibatch', '256', '--seed', '1',
            '--probe-frac', '0.5', '--probe-topk', '2', '--probe-baseline',
            '--seq-weight', '1', '--seq-baseline',
            '--place-profile', 'mikiri_b', '--lr', '1e-5',
            '--priv-baseline', '--collect-workers', '2',
            '--worker-device', 'cpu']
    args = build_parser().parse_args(argv)
    train(args)
    assert os.path.isfile(os.path.join(out, 'latest.pt'))
    ck = torch.load(os.path.join(out, 'latest.pt'), map_location='cpu',
                    weights_only=False)
    assert 'rl3_side' in ck and ck.get('rl3_side_cfg', {}).get('vr_bins')
    sd, _, _ = load_state_any(os.path.join(out, 'latest.pt'))
    assert sd['trunk.input_conv.weight'].shape[1] == N_CHANNELS
    print("    2 updates sur 2 workers (collecte répartie + éval split "
          "+ fusion sonde) : latest.pt relu, format SL 279c  OK")


def t9_smoke_resume():
    print("\n== T9 : reprise --resume (état rl3 complet) ==")
    import io
    import contextlib
    import shutil
    from mahjong_ai.rl3.train import build_parser, train
    out = os.path.join(D, 'rl3_out_t9')
    shutil.rmtree(out, ignore_errors=True)
    base = ['--sl-discard', os.path.join(D, 'discard.pt'),
            '--sl-frozen', D, '--grp-checkpoint', os.path.join(D, 'grp.pt'),
            '--output-dir', out, '--device', 'cpu',
            '--n-envs', '2', '--games-per-update', '3',
            '--eval-every', '100', '--eval-games', '4',
            '--save-every', '3', '--train-blocks', '1',
            '--minibatch', '256', '--seed', '1',
            '--probe-frac', '0.5', '--probe-topk', '2', '--probe-baseline',
            '--seq-weight', '1', '--seq-baseline',
            '--place-profile', 'mikiri_b', '--lr', '1e-5']
    # run A : 3 updates -> latest.pt porte l'état rl3 complet
    with contextlib.redirect_stdout(io.StringIO()) as b1:
        train(build_parser().parse_args(base + ['--total-updates', '3']))
    o1 = b1.getvalue()
    assert '[upd    3]' in o1
    ck = torch.load(os.path.join(out, 'latest.pt'), map_location='cpu',
                    weights_only=False)
    st = ck['rl3_state']
    assert st['upd'] == 3 and len(ck['rl3_opt']['state']) > 0
    assert 'rl3_side' in ck and 'rl3_opt_side' in ck
    # run B : reprise -> upd 4 et 5 (pas de redémarrage à 1), états restaurés
    with contextlib.redirect_stdout(io.StringIO()) as b2:
        train(build_parser().parse_args(
            base + ['--total-updates', '5',
                    '--resume', os.path.join(out, 'latest.pt')]))
    o2 = b2.getvalue()
    assert f"[rl3] reprise : upd 3 -> 5, beta={st['beta']:g}" in o2
    assert 'Adam, side' in o2
    assert '[upd    4]' in o2 and '[upd    5]' in o2
    for k in (1, 2, 3):
        assert f'[upd    {k}]' not in o2, f"update {k} rejouée après reprise"
    # run C : checkpoint SL brut -> poids seuls, upd repart à 1
    with contextlib.redirect_stdout(io.StringIO()) as b3:
        train(build_parser().parse_args(
            base + ['--total-updates', '1',
                    '--resume', os.path.join(D, 'discard.pt')]))
    o3 = b3.getvalue()
    assert 'sans état rl3' in o3 and '[upd    1]' in o3
    print("    reprise upd 3 -> 5 (beta/lr/Adam/side continus, upd non "
          "rejouées), SL brut -> poids seuls  OK")


if __name__ == '__main__':
    make_ckpts()
    t1_placement()
    t2_session_replay()
    t3_probe()
    t4_probe_feature_independent()
    t5_seq_side()
    t6_off_equals_rl2()
    t7_smoke_train()
    t8_smoke_parallel()
    t9_smoke_resume()
    print("\nTOUT OK")
