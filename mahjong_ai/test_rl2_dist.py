"""Tests de l'entraînement distribué rl2 (localhost, vrais sous-processus).

    python -m mahjong_ai.test_rl2_dist        (~3-4 min, CPU, modèles factices)

  D1  évaluation distribuée == évaluation locale (déterministe, exact)
  D2  publication de poids : poids modifiés côté learner -> mêmes résultats
      qu'une évaluation locale de la policy modifiée
  D3  collecte train distribuée : n parties, seuls les learners enregistrés,
      versions respectées (on-policy strict)
  D4  worker tué en plein travail -> tâche remise en file, résultats complets
  D5  mauvaise clé d'authentification -> refusé
  D6  train.py --serve --local-workers (bout en bout, avec pool d'adversaires)
  D7  validate.py --serve == validate local
"""
import os
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import torch

from mahjong_ai.test_rl2 import make_ckpts, mk
from mahjong_ai.rl2.dist import (
    Hub, RemoteCollector, HEAD_NAMES, spawn_local_workers)
from mahjong_ai.rl2.evaluate import paired_eval

PORT0 = 47100


def mk_hub(d, port, key='k1', init=None, S=0, pool=None, eval_opp=None):
    files = {'sl_discard': os.path.join(d, 'discard.pt'),
             'grp': os.path.join(d, 'grp.pt'), 'init_policy': init}
    for h in HEAD_NAMES:
        files[h] = os.path.join(d, f'{h}.pt')
    cfg = {'train_blocks': 1, 'temperature': 1.0, 'reward_mode': 'grp',
           'pool': [], 'pool_include_sl': False, 'eval_opp': None}
    hub = Hub(files, cfg, host='127.0.0.1', port=port, authkey=key,
              max_staleness=S, base_seed=3)
    return hub, RemoteCollector(hub, 'grp')


def d1_d2(d, tmp):
    print("\n== D1/D2 : évaluation distribuée == locale ; poids publiés ==")
    pol, col = mk(d, blocks=1, n_envs=4)
    ev_local = paired_eval(col, 8, seed_base=500)
    hub, rc = mk_hub(d, PORT0)
    procs = spawn_local_workers(2, '127.0.0.1', PORT0, 'k1', 4)
    try:
        hub.wait_workers(2, 240)
        rc.sync(pol)                       # version 0 = initiaux
        ev_dist = paired_eval(rc, 8, seed_base=500)
        for k in ('rank_cand', 'rank_sl', 'delta_rank', 'identical'):
            assert ev_dist[k] == ev_local[k], (k, ev_dist, ev_local)
        print("    D1 OK :", {k: ev_dist[k] for k in
                              ('rank_cand', 'rank_sl', 'delta_rank')})
        # D2 : on modifie fortement la policy, on publie, on compare
        with torch.no_grad():
            for p in pol.trainable_parameters():
                p.add_(torch.randn_like(p) * 0.5)
        rc.sync(pol)
        ev_l2 = paired_eval(col, 8, seed_base=900)
        ev_d2 = paired_eval(rc, 8, seed_base=900)
        for k in ('rank_cand', 'rank_sl', 'delta_rank', 'identical'):
            assert ev_d2[k] == ev_l2[k], (k, ev_d2, ev_l2)
        assert ev_l2['identical'] < 1.0       # la modification change le jeu
        print("    D2 OK : poids publiés pris en compte", ev_d2['identical'])
        # D3 : collecte train distribuée
        eps = rc.play(6, 2, mode='train')
        assert len(eps) == 6
        for e in eps:
            assert len(e['learners']) == 2 and e['transitions']
            assert all(t['seat'] in e['learners'] for t in e['transitions'])
        print("    D3 OK : 6 parties train, 2 sièges learner")
    finally:
        hub.close()
        for p in procs:
            p.terminate()
    return pol


def d4_worker_killed(d):
    print("\n== D4 : worker tué en cours de route ==")
    pol, col = mk(d, blocks=1, n_envs=4)
    ev_local = paired_eval(col, 16, seed_base=1200)
    hub, rc = mk_hub(d, PORT0 + 1)
    procs = spawn_local_workers(2, '127.0.0.1', PORT0 + 1, 'k1', 4)
    try:
        hub.wait_workers(2, 240)
        rc.sync(pol)
        threading.Timer(4.0, procs[0].kill).start()    # coupe un worker
        ev = paired_eval(rc, 16, seed_base=1200)
        assert ev['delta_rank'] == ev_local['delta_rank']
        assert ev['rank_cand'] == ev_local['rank_cand']
        print("    OK : résultats complets malgré la perte d'un worker "
              f"(workers restants: {hub.n_workers()})")
    finally:
        hub.close()
        for p in procs:
            p.terminate()


def d5_bad_key(d):
    print("\n== D5 : mauvaise clé ==")
    hub, rc = mk_hub(d, PORT0 + 2, key='bonne')
    env = dict(os.environ, RL2_AUTHKEY='mauvaise')
    p = subprocess.Popen(
        [sys.executable, '-m', 'mahjong_ai.rl2.worker', '--host', '127.0.0.1',
         '--port', str(PORT0 + 2), '--n-envs', '2', '--give-up', '6'],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(5)
        assert hub.n_workers() == 0
        print("    OK : worker à mauvaise clé refusé")
    finally:
        p.terminate()
        hub.close()


def d6_train_e2e(d, tmp):
    print("\n== D6 : train --serve --local-workers (+ pool) ==")
    from mahjong_ai.rl2.train import build_parser, train
    from mahjong_ai.agents.suphx_cnn import build_model, N_CHANNELS
    torch.manual_seed(8)
    m = build_model('discard', channels=32, n_blocks=3, in_channels=N_CHANNELS)
    opp = os.path.join(tmp, 'opp.pt')
    torch.save({'model_state_dict': m.state_dict(),
                'config': {'channels': 32, 'n_blocks': 3}}, opp)
    for S in (0, 1):
        args = build_parser().parse_args([
            '--sl-discard', os.path.join(d, 'discard.pt'), '--sl-frozen', d,
            '--grp-checkpoint', os.path.join(d, 'grp.pt'),
            '--output-dir', os.path.join(tmp, f'dist_run{S}'),
            '--device', 'cpu', '--games-per-update', '8',
            '--total-updates', '3', '--eval-every', '3', '--eval-games', '8',
            '--train-blocks', '1', '--minibatch', '128', '--seed', '5',
            '--learner-seats', '2', '--opponent-discard', opp,
            '--opp-include-sl', '--serve', f'127.0.0.1:{PORT0 + 3 + S}',
            '--authkey', 'k6', '--local-workers', '2', '--worker-n-envs', '4',
            '--min-workers', '2', '--max-staleness', str(S)])
        train(args)
        assert os.path.isfile(os.path.join(tmp, f'dist_run{S}', 'latest.pt'))
        print(f"    OK (max-staleness {S})")


def d7_validate(d, tmp):
    print("\n== D7 : validate --serve == validate local ==")
    import io, contextlib
    pol, _ = mk(d, blocks=1)
    with torch.no_grad():
        for p in pol.trainable_parameters():
            p.add_(torch.randn_like(p) * 0.3)
    ck = os.path.join(tmp, 'cand.pt')
    pol.save(ck)
    base = ['v', '--sl-discard', os.path.join(d, 'discard.pt'),
            '--sl-frozen', d, '--checkpoint', ck, '--games', '16',
            '--block', '8', '--n-envs', '2', '--device', 'cpu']

    def run(extra):
        sys.argv = base + extra
        from mahjong_ai.rl2.validate import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main()
        return [l for l in buf.getvalue().splitlines()
                if l.startswith('RÉSULTAT')][0]
    r_loc = run([])
    r_dist = run(['--serve', f'127.0.0.1:{PORT0 + 6}', '--authkey', 'k7',
                  '--local-workers', '2', '--worker-n-envs', '4',
                  '--min-workers', '2'])
    assert r_loc == r_dist, (r_loc, r_dist)
    print("    OK :", r_loc[:70])


def d8_task_sizes(d):
    print("\n== D8 : découpage égal des tâches ==")
    hub, _ = mk_hub(d, PORT0 + 9)
    try:
        for i in range(6):
            hub.workers[i] = {'id': i, 'n_envs': 144, 'version': -2,
                              'host': 'x', 'pid': 0, 'device': 'cpu', 'games': 0}
        hub.train_batch, hub.train_want = 576, 576
        hub.version = 0
        sizes = []
        with hub.lock:
            for i in range(30):
                t = hub._next_task(hub.workers[i % 6])
                if t is None:
                    break
                sizes.append(len(t['seeds']))
        print("    tailles :", sizes)
        assert sizes == [96] * 6, sizes          # 1 tâche égale par worker
        # petit batch : jamais sous min_task_games (sauf si c'est tout ce qui reste)
        hub.train_inflight.clear(); hub.inflight_task.clear()
        hub.train_batch, hub.train_want = 40, 40
        sizes = []
        with hub.lock:
            for i in range(10):
                t = hub._next_task(hub.workers[i % 6])
                if t is None:
                    break
                sizes.append(len(t['seeds']))
        print("    petit batch :", sizes)
        assert sum(sizes) == 40 and min(sizes[:-1] or [16]) >= 16, sizes
        print("    OK")
    finally:
        hub.close()


def main():
    torch.set_num_threads(2)
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        d = os.path.join(tmp, 'ck')
        make_ckpts(d)
        d8_task_sizes(d)
        d1_d2(d, tmp)
        d4_worker_killed(d)
        d5_bad_key(d)
        d6_train_e2e(d, tmp)
        d7_validate(d, tmp)
    print(f"\nTOUS LES TESTS DISTRIBUÉS OK ({time.time()-t0:.0f}s)")


if __name__ == '__main__':
    main()
