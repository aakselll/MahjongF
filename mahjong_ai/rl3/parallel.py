"""Pool de workers locaux (multiprocessing spawn) pour rl3.

Chaque worker reconstruit la pile rl3 complète — policy, têtes, GRP,
placement, prober, collecteur R3 — via rl3.train.build_stack(args, dev) :
la collecte est BIT À BIT celle du mode série (un worker = un Collector
complet avec n-envs environnements ; --n-envs est donc PAR worker). Le
parent diffuse les poids de la policy à chaque update, découpe les parties
d'entraînement, les replays de contrôle [T1] et l'éval appariée entre
workers, puis fusionne (eps concaténés, stats d'éval recalculées avec la
même formule que rl2.evaluate.paired_eval).

La sonde, les séquences et le bonus de placement vivent dans le collecteur
de chaque worker : ils se parallélisent sans modification.

Protocole (tout est picklable ; spawn obligatoire sous Windows) :
    parent -> ('w', sd)                  poids policy (tenseurs cpu, clones)
           -> ('train', n, seed)         n parties train -> eps + stats sonde
           -> ('eval', seed_base, i0, n) tranche d'éval appariée -> records
           -> ('ctrl', jobs, seats)      replays de contrôle -> épisodes eval
           -> ('close',)
    worker -> ('ready' | 'eps' | 'eval', ...)

Choix de conception :
    * un processus par worker : le stepping est du Python pur (GIL par
      processus) ; torch.set_num_threads(1) côté worker, l'inférence reste
      sur le device partagé (la policy est petite) ;
    * l'éval appariée découpe le protocole rl2 (4 sièges par graine :
      seeds = seed_base + i//4, seats = i%4) en tranches indépendantes ;
      les workers renvoient (rang cand, rang SL, scores) par partie,
      sans transitions — l'agrégation parent est identique au mode série ;
    * les graines de collecte sont déterministes par (update, worker) :
      seed_w = seed_update + w*977.
"""
import atexit
import multiprocessing as mp
import os
import time

import numpy as np
import torch

from mahjong_ai.training.game_env import RANK_REWARDS


def _worker_main(args, conn):
    """Boucle d'un worker : reconstruit la pile, puis répond aux requêtes.

    Device : args.worker_device ('auto' = même que le parent) — mettre 'cpu'
    quand le GPU sature (chaque processus CUDA coûte son contexte + sa pile).
    Rapporte au parent : ('ready', (dev, libre, total)) après création du
    contexte CUDA, puis ('vram', (pile_allouée, libre)) après chargement
    des modèles — le parent en déduit un avis de saturation."""
    dev = ('cuda' if torch.cuda.is_available() else 'cpu') \
        if args.device == 'auto' else args.device
    wdev = dev if getattr(args, 'worker_device', 'auto') == 'auto' \
        else args.worker_device
    if wdev.startswith('cuda') and not torch.cuda.is_available():
        raise SystemExit('[rl3-parallel] --worker-device cuda : CUDA '
                         'indisponible')
    if wdev.startswith('cuda'):
        torch.set_num_threads(1)
    else:
        # inférence CPU : un peu d'intra-op aide ; sans dépasser 4 fils
        # par worker pour ne pas étouffer le stepping (GIL) ni les autres
        ncpu = os.cpu_count() or 8
        torch.set_num_threads(max(1, min(4, ncpu // max(1, args.collect_workers))))
    if wdev.startswith('cuda'):
        free, total = torch.cuda.mem_get_info()
        conn.send(('ready', (wdev, int(free), int(total))))
    else:
        conn.send(('ready', (wdev, None, None)))
    from mahjong_ai.rl3.train import build_stack
    st = build_stack(args, wdev)
    if wdev.startswith('cuda'):
        free, _ = torch.cuda.mem_get_info()
        conn.send(('vram', (int(torch.cuda.memory_allocated()), int(free))))
    else:
        conn.send(('vram', None))
    while True:
        try:
            msg, payload = conn.recv()
        except (EOFError, KeyboardInterrupt):
            return
        if msg == 'w':
            st.policy.load_state_dict(payload)
        elif msg == 'train':
            n, seed = payload
            # graines déterministes par (update, worker), en place pour
            # ne pas casser les références internes (PFSP, tirage de sièges)
            st.col.rng.set_state(np.random.RandomState(seed).get_state())
            st.col.probe_rng.set_state(
                np.random.RandomState(seed + 91981).get_state())
            eps = st.col.play(n, args.learner_seats, mode='train')
            conn.send(('eps', (eps, dict(st.col.probe_stats))))
        elif msg == 'eval':
            seed_base, i0, n = payload
            conn.send(('eval', _eval_slice(st.col, seed_base, i0, n)))
        elif msg == 'ctrl':
            jobs, learner_seats = payload
            replays = st.col.play(
                len(jobs), learner_seats, mode='eval', learner_net='ref',
                seeds=[j[0] for j in jobs],
                seats=[list(j[1]) for j in jobs],
                opp_map=[dict(j[2]) for j in jobs])
            conn.send(('eps', (replays, None)))
        elif msg == 'close':
            return


def _eval_slice(col, seed_base, i0, n):
    """Éval appariée sur la tranche [i0, i0+n) du protocole rl2
    (rl2.evaluate.paired_eval) : candidat ('policy') vs SL ('ref') sur les
    mêmes graines/sièges. Renvoie un enregistrement compact par partie
    (rang cand, rang SL, scores cand, scores SL) — pas de transitions."""
    seeds = [seed_base + i // 4 for i in range(i0, i0 + n)]
    seats = [i % 4 for i in range(i0, i0 + n)]
    cand = col.play(n, mode='eval', learner_net='policy',
                    seeds=seeds, seats=seats)
    base = col.play(n, mode='eval', learner_net='ref',
                    seeds=seeds, seats=seats)
    return [(int(c['final_rank'][c['learners'][0]]),
             int(b['final_rank'][b['learners'][0]]),
             c['final_scores'], b['final_scores'])
            for c, b in zip(cand, base)]


def eval_stats(recs):
    """Agrégation identique à rl2.evaluate.paired_eval sur les enregistrements
    compact des tranches (diff = rang SL - rang cand > 0 : mieux que SL)."""
    n = len(recs)
    cand = np.array([r[0] for r in recs])
    base = np.array([r[1] for r in recs])
    diff = base - cand
    pts = np.array([RANK_REWARDS[int(b)] - RANK_REWARDS[int(c)]
                    for b, c in zip(base, cand)])
    ident = float(np.mean([bs == cs for _, _, cs, bs in recs]))
    se = float(diff.std(ddof=1) / np.sqrt(n)) if n > 1 else float('inf')
    return {'n': n, 'rank_cand': float(cand.mean()),
            'rank_sl': float(base.mean()),
            'delta_rank': float(diff.mean()), 'se': se,
            'delta_pts': float(-pts.mean()), 'identical': ident}


def _print_vram_report(info, vram):
    """info[w] = (dev, libre, total) après contexte ; vram[w] = (pile Gio
    allouée, libre) après chargement des modèles (None si CPU). Avertit si
    la VRAM restante devient dangereusement petite."""
    rows = [f"w{w}:{info[w][0]}"
            + (f" pile={vram[w][0] / 2**30:.2f}G"
               f" libre={vram[w][1] / 2**30:.1f}G" if vram[w] else "")
            for w in range(len(info))]
    print(f"[rl3-parallel] VRAM : {'  '.join(rows)}", flush=True)
    frees = [v[1] for v in vram if v]
    if frees and min(frees) < 0.8 * 2**30:
        print("[rl3-parallel] ATTENTION VRAM serrée : risque d'OOM ou de "
              "ralenti massif (paging WDDM) dès la collecte. Causes "
              "fréquentes : des WORKERS ORPHELINS d'un run précédent tué "
              "tiennent encore la VRAM (fermer le run courant, vérifier le "
              "Gestionnaire des tâches -> python.exe résiduels, relancer), "
              "ou simplement trop de --collect-workers (réduire, ou lancer "
              "les workers sur CPU : --worker-device cpu).", flush=True)


class ParallelPool:
    """Interface minimale de collecteur pour _train : play (train),
    paired_eval, control_replays, sync (diffusion des poids), probe_stats.

    L'éval appariée en mode série met en cache le côté SL (cache=...) ; en
    parallèle le cache est inutile (les graines d'éval changent à chaque
    éval) : chaque worker rejoue ses deux côtés, l'agrégation est identique.
    """

    def __init__(self, args, n_workers):
        self.n_workers = int(n_workers)
        self.reward_mode = args.reward_mode
        self.probe_stats = {'n': 0, 'err': 0, 'skip': 0}
        self._closed = False
        atexit.register(self.close)
        ctx = mp.get_context('spawn')
        self.procs, self.conns = [], []
        for _ in range(self.n_workers):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker_main, args=(args, child),
                               daemon=True)
            proc.start()
            child.close()
            self.procs.append(proc)
            self.conns.append(parent)
        info = []
        for w in range(self.n_workers):
            msg, payload = self._recv_raw(w)
            if msg != 'ready':
                raise SystemExit(f'[rl3-parallel] worker {w} non prêt')
            info.append(payload)
        vram = [self._recv_raw(w)[1] for w in range(self.n_workers)]
        _print_vram_report(info, vram)
        print(f"[rl3-parallel] {self.n_workers} workers × {args.n_envs} envs"
              f" = {self.n_workers * args.n_envs} parties simultanées",
              flush=True)

    # ------------------------------------------------------------------ #
    def _dead_msg(self, w):
        alive = sum(1 for p in self.procs if p.is_alive())
        return (f"[rl3-parallel] le worker {w} est mort "
                f"({alive}/{self.n_workers} encore vivants). Cause la plus "
                f"probable : mémoire GPU saturée (OOM) — solutions : "
                f"réduire --collect-workers, ou lancer les workers sur CPU "
                f"avec --worker-device cpu.")

    def _check_alive(self):
        """Avant tout envoi : un worker déjà mort ne lèvera jamais EOFError
        côté recv (le send échouerait en BrokenPipeError sans diagnostic)."""
        dead = [i for i, p in enumerate(self.procs) if not p.is_alive()]
        if dead:
            raise SystemExit(self._dead_msg(dead[0]))

    def _recv_raw(self, w, phase='requête'):
        """recv avec battement de cœur : au lieu d'un recv() bloquant sans
        fin (worker vivant mais coincé dans le driver CUDA, VRAM paginée
        sous Windows...), poll() toutes les 3 min -> un log d'attente avec
        l'état des processus ; worker mort -> message clair immédiat."""
        conn = self.conns[w]
        t0 = time.time()
        while True:
            if conn.poll(180.0):
                try:
                    return conn.recv()
                except EOFError:
                    raise SystemExit(self._dead_msg(w)) from None
            dead = [i for i, p in enumerate(self.procs) if not p.is_alive()]
            if dead:
                raise SystemExit(self._dead_msg(dead[0]))
            dt = time.time() - t0
            note = ''
            if dt > 600:
                note = (" Ça traîne vraiment : VRAM saturée probable (paging "
                        "WDDM) — interrompre, fermer les python.exe "
                        "orphelins du run précédent, relancer avec "
                        "--worker-device cpu ou moins de --collect-workers.")
            print(f"[rl3-parallel] toujours en attente du worker {w} "
                  f"({phase}) : {dt / 60:.0f} min, "
                  f"{self.n_workers - len(dead)}/{self.n_workers} vivants"
                  f"{note}", flush=True)

    def _recv(self, w, want, phase='requête'):
        msg, payload = self._recv_raw(w, phase)
        if msg != want:
            raise SystemExit(
                f'[rl3-parallel] message inattendu du worker {w} : {msg}')
        return payload

    def sync(self, policy):
        """Diffuse les poids courants de la policy (clones cpu) à tous les
        workers. À appeler avant chaque collecte et avant chaque éval.
        [RL3-calls] sync_state_dict() ajoute la partie entraînable des
        têtes d'appels (le préfixe gelé + stats BN ne bougent jamais)."""
        sd = (policy.sync_state_dict()
              if hasattr(policy, 'sync_state_dict') else policy.state_dict())
        for c in self.conns:
            c.send(('w', sd))

    def _split(self, n):
        base, r = divmod(int(n), self.n_workers)
        return [base + (1 if w < r else 0) for w in range(self.n_workers)]

    # ------------------------------------------------------------------ #
    def play(self, n_games, n_learner_seats, mode='train', seed=None):
        """Collecte train répartie : renvoie les eps fusionnés. `seed` est la
        graine de base de l'update (obligatoire) ; worker w joue avec
        seed + w*977."""
        if mode != 'train':
            raise SystemExit("[rl3-parallel] play() : 'train' uniquement "
                             "(éval -> paired_eval, ctrl -> control_replays)")
        if seed is None:
            raise ValueError('[rl3-parallel] play() exige seed=')
        chunks = self._split(n_games)
        self._check_alive()
        for w, (c, n_w) in enumerate(zip(self.conns, chunks)):
            if n_w:
                c.send(('train', (n_w, int(seed) + w * 977)))
        eps = []
        stats = {'n': 0, 'err': 0, 'skip': 0}
        for w, n_w in enumerate(chunks):
            if not n_w:
                continue
            eps_w, stats_w = self._recv(w, 'eps', f'collecte {n_w} parties')
            eps.extend(eps_w)
            if stats_w:
                for k in stats:
                    stats[k] += int(stats_w.get(k, 0))
        self.probe_stats = stats
        for i, e in enumerate(eps):
            e['game_id'] = i
        return eps

    def paired_eval(self, n_games, seed_base, cache=None):
        """Éval appariée répartie : mêmes stats que rl2.evaluate.paired_eval."""
        n = (n_games // 4) * 4 or 4
        chunks = self._split(n)
        self._check_alive()
        # l'eval peut durer longtemps (800 parties, 2 côtés joués) : log de
        # lancement + battements de cœur de _recv_raw pendant l'attente
        print(f"[rl3-parallel] éval appariée : {n} parties réparties sur "
              f"{self.n_workers} workers (côté candidat puis côté SL)...",
              flush=True)
        i0 = 0
        for w, (c, n_w) in enumerate(zip(self.conns, chunks)):
            if n_w:
                c.send(('eval', (seed_base, i0, n_w)))
            i0 += n_w
        recs = []
        for w, n_w in enumerate(chunks):
            if n_w:
                recs.extend(self._recv(w, 'eval',
                                       f'éval {n_w}×2 parties'))
        return eval_stats(recs)

    def control_replays(self, eps, frac, learner_seats, seed):
        """Réplique de rl2.train._control_replays en réparti : mêmes
        sélection (rng déterministe) et attachement ctrl_rewards par graine."""
        if frac <= 0 or not eps:
            return 0.0
        rng_c = np.random.RandomState(seed * 100003 + 17)
        k = int(round(frac * len(eps)))
        if k <= 0:
            return 0.0
        sel = [eps[i] for i in rng_c.choice(len(eps), size=k, replace=False)]
        t0 = time.time()
        jobs = [(e['seed'], e['learners'], e.get('opps') or {}) for e in sel]
        chunks = self._split(k)
        self._check_alive()
        i = 0
        for w, (c, n_w) in enumerate(zip(self.conns, chunks)):
            if n_w:
                c.send(('ctrl', (jobs[i:i + n_w], learner_seats)))
            i += n_w
        replays = []
        for w, n_w in enumerate(chunks):
            if n_w:
                # le worker renvoie ('eps', (eps, stats)) : dépaqueter le
                # tuple (les replays ctrl n'ont pas de stats de sonde)
                eps_w, _ = self._recv(w, 'eps', f'ctrl {n_w} replays')
                replays.extend(eps_w)
        by_seed = {r['seed']: r for r in replays}
        for e in sel:
            r = by_seed.get(e['seed'])
            if r is not None:
                e['ctrl_rewards'] = dict(r['round_rewards'])
        return time.time() - t0

    def close(self):
        if self._closed:
            return
        self._closed = True
        for c in self.conns:
            try:
                c.send(('close', None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=10)
        for p in self.procs:
            if p.is_alive():
                p.terminate()
        atexit.unregister(self.close)
