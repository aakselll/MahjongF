"""Worker rl2 : se connecte au learner, joue des parties, renvoie les résultats.

    # sur chaque machine (cloud ou locale), une fois le code installé :
    export RL2_AUTHKEY=<clé affichée par le learner>        # Linux
    $env:RL2_AUTHKEY="<clé>"                                 # PowerShell
    python -m mahjong_ai.rl2.worker --host <IP-learner> --port 5555 \
        --procs 4 --n-envs 48

* Aucun fichier à copier : modèles SL, têtes, GRP, adversaires et poids
  initiaux sont téléchargés depuis le learner et mis en cache (par hash).
* --procs N : N processus worker sur la machine (le moteur de jeu est du Python
  mono-cœur ; un GPU partagé suffit pour plusieurs processus).
* Reconnexion automatique si le learner redémarre ; arrêt propre sur 'bye'.
"""
import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
import traceback
from multiprocessing.connection import Client

import numpy as np
import torch

from mahjong_ai.rl2.dist import (
    PROTO, HEAD_NAMES, bytes_to_tensors, pack, sha256_file, trim_episode)


class Runtime:
    """Collector + policy construits depuis les fichiers du learner."""

    def __init__(self, files, cfg, cache_dir, device, n_envs, seed):
        from mahjong_ai.rl2.collector import (
            Collector, load_heads, load_grp, load_discard_net)
        self.device = device
        fdir = os.path.join(cache_dir, 'files')
        path = {n: os.path.join(fdir, sha) for n, (sha, _) in files.items()}
        # dossier de travail avec les noms attendus par load_heads()
        sig = '_'.join(sorted(sha[:10] for sha, _ in files.values()))
        work = os.path.join(cache_dir, 'run_' + sig[:60])
        os.makedirs(work, exist_ok=True)
        for h in HEAD_NAMES:
            if h in path:
                dst = os.path.join(work, f'{h}.pt')
                if not os.path.isfile(dst):
                    shutil.copy2(path[h], dst)
        if cfg.get('oracle_rl2'):
            from mahjong_ai.rl2_oracle.collector import (
                DangerPredictor, OracleCollector,
            )
            from mahjong_ai.rl2_oracle.policy import OracleRLPolicy
            danger_channel = bool(cfg.get('danger_channel', False))
            if danger_channel and 'danger_head' not in path:
                raise SystemExit(
                    'cfg danger_channel=True sans fichier danger_head : '
                    'relancer le learner avec --danger-head')
            self.policy = OracleRLPolicy(
                path['sl_discard'], device,
                train_blocks=cfg['train_blocks'],
                temperature=cfg['temperature'],
                init_from=path.get('init_policy'),
                oracle_init=cfg.get('oracle_init', 'zero'),
                oracle_scale=cfg.get('oracle_init_scale', 0.25),
                danger_channel=danger_channel)
            collector_type = OracleCollector
        else:
            from mahjong_ai.rl2.policy import RLPolicy
            self.policy = RLPolicy(
                path['sl_discard'], device,
                train_blocks=cfg['train_blocks'],
                temperature=cfg['temperature'],
                init_from=path.get('init_policy'))
            collector_type = Collector
        heads = load_heads(work, device)
        grp = (load_grp(path['grp'], device)
               if cfg['reward_mode'] == 'grp' and 'grp' in path else None)
        self.col = collector_type(
            self.policy, heads, grp=grp, n_envs=n_envs,
            seed=seed, reward_mode=cfg['reward_mode'], device=device)
        # [plan C] tête danger du canal d'entrée (le worker joue la policy,
        # c'est lui qui compose l'observation 284 canaux).
        if cfg.get('oracle_rl2') and cfg.get('danger_channel'):
            from mahjong_ai.rl2_oracle.collector import DangerPredictor
            self.col.danger_predictor = DangerPredictor(
                path['danger_head'], self.policy.sl_net, device=device,
                expected_arch=self.policy.arch)
        pool = [load_discard_net(path[n], device) for n in cfg.get('pool', [])]
        if cfg.get('pool_include_sl'):
            pool.append(self.policy.ref)
        self.col.opp_pool = pool
        self.col.collect_priv = bool(cfg.get('priv_labels', False))  # [RL3]
        if cfg.get('eval_opp'):
            self.col.opp_net = load_discard_net(path[cfg['eval_opp']], device)
        self.version = None
        self.init_state = {k: v.detach().clone()
                           for k, v in self.policy.net.state_dict().items()}

    def reseed(self, seed):
        self.col.rng = np.random.RandomState(seed + 4242)
        torch.manual_seed(seed)

    def apply_weights(self, wbytes):
        state = bytes_to_tensors(wbytes, self.device)
        self.policy.net.load_state_dict(state, strict=False)
        self.policy.net.eval()

    def run(self, task):
        n = len(task['seeds'])
        if task['kind'] == 'train':
            if hasattr(self.col, 'set_oracle_gamma'):
                self.col.set_oracle_gamma(task.get('oracle_gamma', 1.0))
            eps = self.col.play(n, task['n_learner_seats'], mode='train',
                                seeds=task['seeds'])
            return eps
        if hasattr(self.col, 'set_eval_oracle_gamma'):
            self.col.set_eval_oracle_gamma(task.get('oracle_gamma', 0.0))
        # [v6.2b] plan D : θ du masque dur décode posé PAR TÂCHE sur l'
        # OracleCollector du worker (0 = désarmé) — chaque tâche d'éval
        # porte sa valeur, pas d'état résiduel entre tâches.
        if hasattr(self.col, 'set_danger_mask'):
            self.col.set_danger_mask(float(task.get('danger_mask', 0.0)))
        eps = self.col.play(n, mode='eval', learner_net=task['learner_net'],
                            seeds=task['seeds'], seats=task['seats'],
                            dealin_mask=bool(task.get('dealin_mask', False)))
        trimmed = [trim_episode(e, keep_rounds=task.get('keep_rounds', False))
                   for e in eps]
        # [v5c] remonte les compteurs du masque au learner (éval distribuée) :
        # attachés au 1er épisode de la tâche, agrégés par RemoteCollector.
        if task.get('dealin_mask') and trimmed:
            ms = getattr(self.col, '_mask_stats', None)
            if ms is not None:
                trimmed[0]['mask_stats'] = {
                    'decisions': int(ms['decisions']),
                    'applied': int(ms['applied'])}
        # [v6.2b] compteurs du masque plan D (tâches danger_mask > 0) :
        # même chemin de remontée que le masque v5.
        if task.get('danger_mask', 0.0) and trimmed:
            ds = getattr(self.col, '_dmask_stats', None)
            if ds is not None:
                trimmed[0]['dmask_stats'] = {
                    'decisions': int(ds['decisions']),
                    'applied': int(ds['applied'])}
        return trimmed


def _download(conn, manifest, cache_dir):
    fdir = os.path.join(cache_dir, 'files')
    os.makedirs(fdir, exist_ok=True)
    need = [n for n, (sha, _) in manifest.items()
            if not os.path.isfile(os.path.join(fdir, sha))]
    conn.send({'op': 'need', 'names': need})
    for n in need:
        sha, size = manifest[n]
        buf = conn.recv_bytes()
        tmp = os.path.join(fdir, sha + '.part')
        with open(tmp, 'wb') as f:
            f.write(buf)
        if sha256_file(tmp) != sha:
            os.remove(tmp)
            raise RuntimeError(f"fichier '{n}' corrompu (hash)")
        os.replace(tmp, os.path.join(fdir, sha))
        print(f"[worker] reçu {n} ({size/1e6:.1f} Mo)", flush=True)


def session(args, state):
    """Une connexion complète. Retourne True si le learner a dit 'bye'."""
    key = (args.authkey or os.environ.get('RL2_AUTHKEY') or '').encode()
    if not key:
        raise SystemExit("clé manquante : --authkey ou variable RL2_AUTHKEY")
    conn = Client((args.host, args.port), authkey=key)
    dev = args.device
    if dev == 'auto':
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    try:
        conn.send({'op': 'hello', 'proto': PROTO, 'n_envs': args.n_envs,
                   'device': dev, 'host': socket.gethostname(),
                   'pid': os.getpid(), 'py': sys.version.split()[0],
                   'torch': torch.__version__})
        m = conn.recv()
        if m.get('op') == 'refuse':
            raise SystemExit(f"learner refuse : {m.get('why')}")
        _download(conn, m['files'], args.cache_dir)
        sig = (tuple(sorted((n, s[0]) for n, s in m['files'].items())),
               repr(sorted(m['cfg'].items())))
        if state.get('sig') != sig:
            state['rt'] = Runtime(m['files'], m['cfg'], args.cache_dir, dev,
                                  args.n_envs, m['seed'])
            state['sig'] = sig
        rt = state['rt']
        rt.reseed(m['seed'])
        rt.policy.load_state_dict(rt.init_state)     # repart des poids initiaux
        rt.version = None
        print(f"[worker] prêt (id {m['worker_id']}, dev {dev}, "
              f"{args.n_envs} envs)", flush=True)
        while True:
            conn.send({'op': 'ready'})
            msg = conn.recv()
            op = msg['op']
            if op == 'bye':
                return True
            if op == 'idle':
                time.sleep(0.2)
                continue
            task = msg['task']
            try:
                if msg.get('weights') is not None:
                    rt.apply_weights(msg['weights'])
                rt.version = msg['version']
                t0 = time.time()
                out = rt.run(task)
                conn.send({'op': 'result', 'id': task['id'],
                           'payload': pack(out)})
                print(f"[worker] tâche {task['id']} {task['kind']} "
                      f"{len(task['seeds'])} parties v{msg['version']} "
                      f"en {time.time()-t0:.0f}s", flush=True)
            except (EOFError, OSError):
                raise
            except Exception:
                tb = traceback.format_exc()
                print(tb, flush=True)
                conn.send({'op': 'result', 'id': task['id'],
                           'error': tb[-800:]})
    finally:
        try:
            conn.close()
        except Exception:
            pass


def run_worker(args):
    state = {}
    t_fail = time.time()
    delay = 2.0
    while True:
        try:
            if session(args, state):
                print("[worker] arrêt demandé par le learner.", flush=True)
                return
            t_fail, delay = time.time(), 2.0
        except SystemExit:
            raise
        except Exception as e:
            print(f"[worker] connexion perdue/impossible "
                  f"({type(e).__name__}: {e}) -> nouvel essai dans "
                  f"{delay:.0f}s", flush=True)
            if time.time() - t_fail > args.give_up:
                print(f"[worker] learner injoignable depuis "
                      f"{args.give_up:.0f}s : abandon.", flush=True)
                return
            time.sleep(delay)
            delay = min(delay * 1.5, 30.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--host', required=True)
    p.add_argument('--port', type=int, default=5555)
    p.add_argument('--authkey', default=None,
                   help="sinon variable d'environnement RL2_AUTHKEY")
    p.add_argument('--n-envs', type=int, default=48)
    p.add_argument('--procs', type=int, default=1,
                   help="nombre de processus worker sur cette machine")
    p.add_argument('--device', default='auto')
    p.add_argument('--cache-dir',
                   default=os.path.join(os.path.expanduser('~'),
                                        '.rl2_worker_cache'))
    p.add_argument('--give-up', type=float, default=1800.0,
                   help="abandonne si le learner est injoignable si longtemps")
    args = p.parse_args()
    if args.procs > 1:
        env = dict(os.environ)
        if args.authkey:
            env['RL2_AUTHKEY'] = args.authkey
        cmd = [sys.executable, '-m', 'mahjong_ai.rl2.worker', '--host',
               args.host, '--port', str(args.port), '--procs', '1',
               '--n-envs', str(args.n_envs), '--device', args.device,
               '--cache-dir', args.cache_dir, '--give-up', str(args.give_up)]
        ps = [subprocess.Popen(cmd, env=env) for _ in range(args.procs)]
        try:
            for q in ps:
                q.wait()
        except KeyboardInterrupt:
            for q in ps:
                q.terminate()
        return
    run_worker(args)


if __name__ == '__main__':
    main()
