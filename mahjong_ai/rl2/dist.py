"""Entraînement / validation DISTRIBUÉS : 1 learner + N workers (TCP, stdlib).

Architecture (pull, type IMPALA/Ape-X, sans dépendance externe) :

    learner (train.py --serve / validate.py --serve)         workers (worker.py)
    ┌──────────────────────────────────────────┐             ┌──────────────────┐
    │ Hub : écoute sur un port, sert des       │◄── connect ─┤ jouent des parties│
    │ TÂCHES (collecte train / évaluation)     │── tâche ───►│ (moteur + réseau) │
    │ + publie les poids (paramètres           │◄─ résultat ─┤                  │
    │   entraînables seulement, ~3 Mo)         │             └──────────────────┘
    │ RemoteCollector : même interface que     │
    │ Collector.play() -> train/validate       │
    │ s'en servent sans rien changer           │
    └──────────────────────────────────────────┘

* Les workers se connectent AU learner (connexions sortantes : pas de port à
  ouvrir côté workers, compatible NAT / pare-feu cloud). Seul le learner
  expose un port.
* Les fichiers (SL, têtes, GRP, adversaires, poids initiaux) sont envoyés par
  le learner au premier branchement, puis mis en cache par hash : un worker
  cloud n'a besoin QUE du code.
* Tâche perdue (worker coupé, instance spot reprise) -> remise en file.
* Authentification HMAC (clé partagée) AVANT tout échange picklé. Le trafic
  n'est PAS chiffré : utilisez un réseau privé / VPN (Tailscale, WireGuard) /
  tunnel SSH, ou restreignez le port aux IP des workers (security group).
  Ne jamais exposer le port sur Internet sans cela (pickle + clé partagée).

Synchronisme : par défaut (--max-staleness 0) strictement on-policy : toutes les
parties d'un batch sont jouées avec les poids courants (les workers attendent
pendant l'update). Avec --max-staleness 1 les workers continuent à jouer
pendant l'update ; les parties produites avec les poids de la version
précédente (1 update de retard) sont acceptées (PPO tolère ce retard grâce au
clip et aux log-probs du comportement stockées), plus vieilles = jetées.
"""
import hashlib
import io
import os
import pickle
import secrets
import socket
import subprocess
import sys
import threading
import time
import zlib
from collections import deque
from multiprocessing.connection import (
    Listener, answer_challenge, deliver_challenge)

import numpy as np
import torch

PROTO = 1
HEAD_NAMES = ('riichi', 'chow', 'pong', 'kong')


# ----------------------------------------------------------------------- #
# utilitaires de sérialisation
# ----------------------------------------------------------------------- #
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def pack(obj, level=1):
    """pickle + zlib (les observations sont creuses : bon taux de compression)."""
    return zlib.compress(pickle.dumps(obj, protocol=4), level)


def unpack(buf):
    return pickle.loads(zlib.decompress(buf))


def tensors_to_bytes(state):
    bio = io.BytesIO()
    torch.save(state, bio)
    return bio.getvalue()


def bytes_to_tensors(buf, device='cpu'):
    return torch.load(io.BytesIO(buf), map_location=device,
                      weights_only=True)


def trim_episode(e, keep_rounds=False):
    """Épisode d'évaluation : pas de transitions (inutiles, lourdes).
    keep_rounds=True garde les rewards de manche (replays de contrôle [T1]
    distribués : le learner a besoin de G_sl par manche)."""
    keys = ('game_id', 'seed', 'learners', 'final_rank',
            'final_scores', 'n_rounds', 'outcomes')
    out = {k: e[k] for k in keys}
    if keep_rounds:
        out['round_rewards'] = e.get('round_rewards', {})
    if 'mask_stats' in e:            # [v5c] compteurs du masque (1er épisode)
        out['mask_stats'] = e['mask_stats']
    if 'dmask_stats' in e:           # [v6.2b] compteurs du masque plan D
        out['dmask_stats'] = e['dmask_stats']
    return out


# ----------------------------------------------------------------------- #
# arguments CLI partagés (train / validate)
# ----------------------------------------------------------------------- #
def add_dist_args(p):
    g = p.add_argument_group('distribué (learner)')
    g.add_argument('--serve', default=None, metavar='[HOTE:]PORT',
                   help="mode distribué : expose ce port et laisse des "
                        "workers (rl2.worker) jouer les parties")
    g.add_argument('--authkey', default=None,
                   help="clé partagée learner/workers (sinon variable "
                        "RL2_AUTHKEY, sinon générée et affichée)")
    g.add_argument('--min-workers', type=int, default=1,
                   help="attendre ce nombre de workers avant de démarrer")
    g.add_argument('--local-workers', type=int, default=0,
                   help="lance N workers sur CETTE machine (utile pour que le "
                        "learner participe aussi à la collecte)")
    g.add_argument('--worker-n-envs', type=int, default=48,
                   help="--n-envs des workers locaux")
    g.add_argument('--task-games', type=int, default=0,
                   help="parties par tâche (0 = auto : le batch est découpé en "
                        "parts ÉGALES, une par worker)")
    g.add_argument('--min-task-games', type=int, default=16,
                   help="taille minimale d'une tâche (évite la traîne de "
                        "minuscules tâches, ~8 s de surcoût fixe chacune)")
    g.add_argument('--max-staleness', type=int, default=0, choices=[0, 1, 2],
                   help="0 = on-policy strict ; 1-2 = accepte des parties "
                        "jouées avec des poids 1-2 updates plus vieux et garde "
                        "les workers occupés pendant l'update")
    g.add_argument('--worker-wait', type=float, default=900.0,
                   help="secondes d'attente max pour --min-workers")
    return p


# ----------------------------------------------------------------------- #
# Hub (côté learner)
# ----------------------------------------------------------------------- #
class Hub:
    def __init__(self, files, cfg, host='0.0.0.0', port=5555, authkey=None,
                 max_staleness=0, task_games=0, min_task_games=16,
                 task_timeout=3600.0,
                 base_seed=0, log=None):
        self.log = log or (lambda m: print(m, flush=True))
        key = authkey or os.environ.get('RL2_AUTHKEY') or secrets.token_hex(16)
        self.authkey_str = key
        self.authkey = key.encode()
        self.manifest = {}
        for name, path in files.items():
            if path is None or not os.path.isfile(path):
                continue
            self.manifest[name] = {'path': path, 'sha': sha256_file(path),
                                   'size': os.path.getsize(path)}
        self.cfg = dict(cfg)
        self.max_staleness = int(max_staleness)
        self.task_games = int(task_games)
        self.min_task_games = int(min_task_games)
        self.train_batch = 0            # taille d'un batch (pour le découpage égal)
        self.task_timeout = float(task_timeout)
        self.base_seed = int(base_seed)

        self.lock = threading.RLock()
        self.cv = threading.Condition(self.lock)
        self.stop = False
        self.fatal = None
        self.workers = {}               # id -> info
        self._wid = 0
        self._tid = 0
        self.rng = np.random.RandomState(base_seed + 99)

        self.version = -1
        self.weights = {}               # version -> bytes | None (None = init)
        self.n_learner_seats = 1
        self.oracle_gamma = 1.0

        self.eval_q = deque()
        self.eval_pending = set()
        self.eval_results = {}
        self.requeue = deque()          # tâches train reprises (priorité)
        self.train_want = 0
        self.train_inflight = {}        # id -> n parties
        self.train_buf = []             # [version, [épisodes]]
        self.inflight_task = {}         # id -> tâche (pour remise en file)
        self.retries = {}

        self.listener = Listener((host, int(port)), backlog=128)
        self.address = self.listener.address
        self._acc = threading.Thread(target=self._accept_loop, daemon=True)
        self._acc.start()
        self.log(f"[hub] écoute sur {self.address[0]}:{self.address[1]}  "
                 f"({len(self.manifest)} fichiers à distribuer)")

    # ---------------------------------------------------------- réseau --- #
    def _accept_loop(self):
        while not self.stop:
            try:
                conn = self.listener.accept()
            except Exception:
                if self.stop:
                    return
                time.sleep(0.2)
                continue
            threading.Thread(target=self._serve_conn, args=(conn,),
                             daemon=True).start()

    def _serve_conn(self, conn):
        wid, task = None, None
        timer = threading.Timer(20.0, conn.close)     # anti-connexion muette
        try:
            timer.start()
            deliver_challenge(conn, self.authkey)     # auth AVANT tout pickle
            answer_challenge(conn, self.authkey)
            timer.cancel()
            hello = conn.recv()
            if hello.get('proto') != PROTO:
                conn.send({'op': 'refuse', 'why': f"protocole {PROTO} requis"})
                return
            with self.lock:
                wid = self._wid
                self._wid += 1
                info = {'id': wid, 'n_envs': int(hello.get('n_envs', 8)),
                        'host': hello.get('host'), 'pid': hello.get('pid'),
                        'device': hello.get('device'), 'version': -2,
                        'games': 0, 'since': time.time()}
                self.workers[wid] = info
            conn.send({'op': 'manifest', 'worker_id': wid,
                       'seed': self.base_seed + 100003 * (wid + 1),
                       'cfg': self.cfg,
                       'files': {n: (m['sha'], m['size'])
                                 for n, m in self.manifest.items()}})
            need = conn.recv()
            for name in need['names']:
                with open(self.manifest[name]['path'], 'rb') as f:
                    conn.send_bytes(f.read())
            self.log(f"[hub] worker {wid} connecté : {info['host']} "
                     f"pid={info['pid']} dev={info['device']} "
                     f"n_envs={info['n_envs']}  ({len(self.workers)} actifs)")
            while not self.stop:
                msg = conn.recv()
                if msg.get('op') != 'ready':
                    break
                task = None
                with self.cv:
                    task = self._next_task(info)
                    if task is None:
                        self.cv.wait(0.5)
                        task = self._next_task(info)
                if task is None:
                    conn.send({'op': 'idle'})
                    continue
                ver = task['version']
                wbytes = None
                if info['version'] != ver:
                    wbytes = self.weights.get(ver)
                conn.send({'op': 'task', 'task': task, 'version': ver,
                           'weights': wbytes})
                info['version'] = ver
                if not conn.poll(self.task_timeout):
                    raise TimeoutError(f"tâche {task['id']} sans réponse")
                res = conn.recv()
                if res.get('error'):
                    self.log(f"[hub] worker {wid} erreur sur la tâche "
                             f"{task['id']} : {res['error']}")
                    self._requeue(task, fail=True)
                else:
                    self._complete(task, res['payload'])
                    info['games'] += len(task['seeds'])
                task = None
            if self.stop:
                try:
                    conn.send({'op': 'bye'})
                except Exception:
                    pass
        except Exception as e:                               # coupure, auth...
            if not self.stop:
                self.log(f"[hub] worker {wid if wid is not None else '?'} "
                         f"déconnecté ({type(e).__name__}: {e})")
        finally:
            timer.cancel()
            if task is not None:
                self._requeue(task)
            with self.cv:
                if wid is not None:
                    self.workers.pop(wid, None)
                self.cv.notify_all()
            try:
                conn.close()
            except Exception:
                pass

    # --------------------------------------------------------- tâches ---- #
    def n_workers(self):
        with self.lock:
            return len(self.workers)

    def _valid_buffered(self):
        lo = self.version - self.max_staleness
        return sum(len(eps) for v, eps in self.train_buf if v >= lo)

    def _size_for(self, info, remaining):
        """Part ÉGALE du batch par worker (et non 1/N du reste, qui donnait une
        suite décroissante 96, 80, 67 ... 4, 4, 4 : longue traîne de petites
        tâches peu efficaces et workers déséquilibrés)."""
        cap = self.task_games or 2 * info['n_envs']
        batch = self.train_batch or remaining
        share = int(np.ceil(batch / max(1, len(self.workers))))
        size = max(self.min_task_games, share)
        return max(1, min(cap, size, remaining))

    def _next_task(self, info):
        if self.eval_q:
            t = self.eval_q.popleft()
            t['version'] = self.version
            self.inflight_task[t['id']] = t
            return t
        if self.requeue:
            t = self.requeue.popleft()
            t['version'] = self.version
            self.inflight_task[t['id']] = t
            return t
        outstanding = sum(self.train_inflight.values()) + self._valid_buffered()
        missing = self.train_want - outstanding
        if missing <= 0:
            return None
        k = min(missing, self._size_for(info, missing))
        self._tid += 1
        t = {'id': self._tid, 'kind': 'train', 'version': self.version,
             'n_learner_seats': self.n_learner_seats,
             'oracle_gamma': self.oracle_gamma,
             'seeds': [int(x) for x in self.rng.randint(1, 2 ** 31 - 1, k)]}
        self.train_inflight[t['id']] = k
        self.inflight_task[t['id']] = t
        return t

    def _requeue(self, task, fail=False):
        with self.cv:
            self.inflight_task.pop(task['id'], None)
            if fail:
                n = self.retries.get(task['id'], 0) + 1
                self.retries[task['id']] = n
                if n >= 3:
                    self.fatal = (f"tâche {task['id']} échoue sur plusieurs "
                                  f"workers (voir les logs workers)")
                    self.cv.notify_all()
                    return
            if task['kind'] == 'train':
                self.requeue.append(task)
            else:
                self.eval_q.appendleft(task)
            self.cv.notify_all()

    def _complete(self, task, payload):
        eps = unpack(payload)
        with self.cv:
            self.inflight_task.pop(task['id'], None)
            if task['kind'] == 'train':
                self.train_inflight.pop(task['id'], None)
                self.train_buf.append([task['version'], eps])
            else:
                self.eval_results[task['id']] = eps
                self.eval_pending.discard(task['id'])
            self.cv.notify_all()

    def _check(self):
        if self.fatal:
            raise RuntimeError(f"[hub] {self.fatal}")

    # --------------------------------------------------------- API ------- #
    def wait_workers(self, n, timeout):
        t0, last = time.time(), 0.0
        with self.cv:
            while len(self.workers) < n:
                self._check()
                if time.time() - t0 > timeout:
                    raise TimeoutError(
                        f"seulement {len(self.workers)}/{n} workers après "
                        f"{timeout:.0f}s")
                if time.time() - last > 20:
                    self.log(f"[hub] en attente de workers "
                             f"({len(self.workers)}/{n}) ...")
                    last = time.time()
                self.cv.wait(1.0)

    def sync(self, state_bytes):
        """Publie une nouvelle version de poids (None = poids initiaux)."""
        with self.cv:
            self.version += 1
            self.weights[self.version] = state_bytes
            for v in [v for v in self.weights if v < self.version - 3]:
                del self.weights[v]
            self.cv.notify_all()
        return self.version

    def run_tasks(self, tasks):
        """Tâches d'évaluation : renvoie les résultats dans l'ordre."""
        ids = []
        with self.cv:
            for t in tasks:
                self._tid += 1
                t['id'] = self._tid
                t['kind'] = 'eval'
                t['version'] = self.version
                ids.append(t['id'])
                self.eval_pending.add(t['id'])
                self.eval_q.append(t)
            self.cv.notify_all()
            last = time.time()
            while self.eval_pending:
                self._check()
                if not self.workers and time.time() - last > 60:
                    self.log("[hub] aucun worker connecté, en attente ...")
                    last = time.time()
                self.cv.wait(1.0)
            return [self.eval_results.pop(i) for i in ids]

    def get_train_games(self, n):
        """Bloque jusqu'à n parties valides (version >= courante - retard)."""
        lag = self.max_staleness
        last = time.time()
        with self.cv:
            self.train_batch = n
            self.train_want = n * (2 if lag > 0 else 1)
            self.cv.notify_all()
            while True:
                self._check()
                lo = self.version - lag
                self.train_buf = [b for b in self.train_buf if b[0] >= lo]
                if self._valid_buffered() >= n:
                    break
                if not self.workers and time.time() - last > 60:
                    self.log("[hub] aucun worker connecté, en attente ...")
                    last = time.time()
                self.cv.wait(1.0)
            self.train_buf.sort(key=lambda b: b[0])        # plus vieux d'abord
            out, keep = [], []
            for ver, eps in self.train_buf:
                take = min(len(eps), n - len(out))
                out.extend(eps[:take])
                if take < len(eps):
                    keep.append([ver, eps[take:]])
            self.train_buf = keep
            self.train_want = n if lag > 0 else 0
            self.cv.notify_all()
            return out

    def stats(self):
        with self.lock:
            return {w['id']: (w['host'], w['games']) for w in
                    self.workers.values()}

    def close(self):
        self.stop = True
        with self.cv:
            self.cv.notify_all()
        try:
            self.listener.close()
        except Exception:
            pass
        time.sleep(0.6)             # laisse les handlers envoyer 'bye'


# ----------------------------------------------------------------------- #
# RemoteCollector : même interface que Collector.play()
# ----------------------------------------------------------------------- #
class RemoteCollector:
    def __init__(self, hub, reward_mode='grp'):
        self.hub = hub
        self.reward_mode = reward_mode
        self._synced = False
        self.opp_pool = []          # ignoré : le pool est dans la config worker
        self.opp_net = None
        self.oracle_gamma = 1.0
        self.eval_oracle_gamma = 0.0
        self._mask_stats = None     # [v5c] stats du masque agrégées des workers
        self.danger_mask = 0.0      # [v6.2b] plan D : θ du masque dur décode
        self._dmask_stats = None    # [v6.2b] stats plan D agrégées des workers

    def set_oracle_gamma(self, gamma):
        gamma = float(gamma)
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f'gamma must be in [0, 1], got {gamma}')
        self.oracle_gamma = gamma
        self.hub.oracle_gamma = gamma

    def set_eval_oracle_gamma(self, gamma):
        gamma = float(gamma)
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f'gamma must be in [0, 1], got {gamma}')
        self.eval_oracle_gamma = gamma

    def set_danger_mask(self, theta):
        """[v6.2b] plan D : arme le masque dur décode pour les prochaines
        tâches d'éval candidate distribuées — le θ part dans chaque tâche
        (champ 'danger_mask') et le worker le pose sur SON OracleCollector
        (set_danger_mask par tâche ; 0 = désarmé, pas d'état résiduel).
        Zéro apprentissage : n'armer qu'en --eval-only."""
        theta = float(theta)
        if not 0.0 <= theta <= 1.0:
            raise ValueError(f'theta must be in [0, 1], got {theta}')
        self.danger_mask = theta

    def sync(self, policy):
        """À appeler après chaque update / rollback. Le 1er appel = poids
        initiaux (déjà envoyés dans les fichiers : init_policy)."""
        if not self._synced:
            self.hub.sync(None)
            self._synced = True
            return
        # [RL3] les blocs "rep" (gradient auxiliaire) ne sont requires_grad
        # que dans rep_grad() : il faut les envoyer aussi, sinon les workers
        # jouent avec une politique périmée (off-policy silencieux).
        rep_ids = {id(p) for p in policy.rep_parameters()} \
            if hasattr(policy, 'rep_parameters') else set()
        state = {k: v.detach().cpu().clone()
                 for k, v in policy.net.named_parameters()
                 if v.requires_grad or id(v) in rep_ids}
        self.hub.sync(tensors_to_bytes(state))

    def play(self, n_games, n_learner_seats=1, mode='train',
             learner_net='policy', seeds=None, seats=None,
             sample_opponents=False, opp_map=None, keep_rounds=False,
             dealin_mask=False):
        hub = self.hub
        if mode == 'train':
            hub.n_learner_seats = n_learner_seats
            hub.oracle_gamma = self.oracle_gamma
            return hub.get_train_games(n_games)
        assert seeds is not None and seats is not None, \
            "évaluation distribuée : seeds et seats requis"
        n = len(seeds)
        nw = max(1, hub.n_workers())
        cap = hub.task_games or max(
            [w['n_envs'] for w in hub.workers.values()] or [8]) * 2
        size = max(4, min(cap, int(np.ceil(n / (2 * nw)))))
        # [v6.2b] plan D : θ posé dans les tâches candidate UNIQUEMENT —
        # la référence SL n'est jamais masquée (cf. _apply_danger_mask) et
        # ses compteurs ne doivent pas polluer l'agrégation du bras.
        armed = float(self.danger_mask) if learner_net == 'policy' else 0.0
        tasks = [{'learner_net': learner_net,
                  'seeds': [int(s) for s in seeds[i:i + size]],
                  'seats': [int(np.atleast_1d(s)[0]) if np.ndim(s) == 0 else
                            [int(x) for x in s] for s in seats[i:i + size]],
                  'oracle_gamma': self.eval_oracle_gamma,
                  'keep_rounds': bool(keep_rounds),
                  'dealin_mask': bool(dealin_mask),
                  'danger_mask': armed}
                 for i in range(0, n, size)]
        results = hub.run_tasks(tasks)
        eps = [e for r in results for e in r]
        # [v5c] agrège les compteurs du masque remontés par les workers ->
        # train.py peut afficher masque=N/D même en mode distribué.
        stats = {'decisions': 0, 'applied': 0}
        for e in eps:
            s = e.pop('mask_stats', None)
            if s:
                stats['decisions'] += int(s['decisions'])
                stats['applied'] += int(s['applied'])
        self._mask_stats = stats if dealin_mask else None
        # [v6.2b] compteurs du masque plan D remontés par les workers ->
        # train.py affiche masque=N/D pour les bras EVAL0-DMASK même en
        # mode distribué (uniquement bras candidate : les tâches ref
        # portent danger_mask=0, le worker ne remonte alors rien).
        dstats = {'decisions': 0, 'applied': 0}
        for e in eps:
            s = e.pop('dmask_stats', None)
            if s:
                dstats['decisions'] += int(s['decisions'])
                dstats['applied'] += int(s['applied'])
        self._dmask_stats = dstats if armed else None
        for gid, e in enumerate(eps):
            e['game_id'] = gid
        return eps


# ----------------------------------------------------------------------- #
# mise en place côté learner (partagée par train et validate)
# ----------------------------------------------------------------------- #
def launch_hub(args, files, cfg, reward_mode, base_seed=0):
    """Crée le Hub depuis les options --serve/--authkey/..., affiche la
    commande worker, lance les workers locaux, attend --min-workers."""
    host, _, port = args.serve.rpartition(':')
    host = host or '0.0.0.0'
    hub = Hub(files, cfg, host=host, port=int(port), authkey=args.authkey,
              max_staleness=args.max_staleness, task_games=args.task_games,
              min_task_games=args.min_task_games, base_seed=base_seed)
    ip = _guess_ip()
    print("\n[hub] === commande à lancer sur chaque machine worker ===\n"
          f"      set RL2_AUTHKEY={hub.authkey_str}      (PowerShell : "
          f"$env:RL2_AUTHKEY=\"{hub.authkey_str}\" ; Linux : export ...)\n"
          f"      python -m mahjong_ai.rl2.worker --host {ip} "
          f"--port {port} --procs 1 --n-envs 48\n", flush=True)
    procs = []
    try:
        procs = spawn_local_workers(args.local_workers, '127.0.0.1',
                                    int(port), hub.authkey_str,
                                    args.worker_n_envs)
        hub.wait_workers(max(1, args.min_workers), args.worker_wait)
    except BaseException:
        hub.close()
        stop_local_workers(procs)
        raise
    return hub, RemoteCollector(hub, reward_mode), procs


def _guess_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('10.255.255.255', 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return '<IP-DU-LEARNER>'


def spawn_local_workers(n, host, port, authkey, n_envs, extra=()):
    procs = []
    env = dict(os.environ, RL2_AUTHKEY=authkey)
    for _ in range(max(0, n)):
        procs.append(subprocess.Popen(
            [sys.executable, '-m', 'mahjong_ai.rl2.worker', '--host', host,
             '--port', str(port), '--procs', '1', '--n-envs', str(n_envs),
             *extra], env=env))
    return procs


def stop_local_workers(procs):
    for p in procs:
        try:
            p.wait(timeout=15)
        except Exception:
            p.terminate()
