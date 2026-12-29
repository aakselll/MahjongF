"""
Donnees SL MULTI-TACHE a partir du cache de shards existant.

Le cache (cache/<nom>/_shards/shard_*.pkl + _meta.pkl) est deja PARTAGE entre
les 5 tetes : chaque echantillon est (obs_u8, atype, act, fid, fmt). Ici on le
lit en UNE SEULE passe (au lieu d'une passe par tete) et on route chaque
echantillon vers sa tete d'apres `atype`.

* Memoire bornee : echantillonnage par RESERVOIR avec un cap par tete. Les
  fichiers etant melanges avant le parse, le reservoir est uniforme sur tout
  le cache et deterministe (seed fixe).
* Split train/val PAR FICHIER, identique pour toutes les tetes (pas de fuite
  d'une partie entre train et val, meme entre tetes differentes).
* QuotaBatcher : chaque batch contient un nombre FIXE d'exemples de chaque
  tete (ex. 128 discard + 4 x 32 binaires), pour que les tetes rares aient
  un gradient regulier sur le tronc partage.
"""
import glob
import os
import pickle
import random
import threading
import queue
import time

import numpy as np

from mahjong_ai.envs.suphx_features import N_CHANNELS
from mahjong_ai.sl.dataset import HEAD_TO_ACTION_TYPE, SAMPLE_VERSION
from mahjong_ai.sl.dataset import SAMPLE_VERSION_PRE_V2
from mahjong_ai.v2.features import V2_IN_CHANNELS
from mahjong_ai.agents.suphx_unified import HEADS

N_TILES = 34


def check_cache_meta(cache_dir):
    """Verifie la compatibilite du cache et renvoie (shards, n_channels).

    sample_version 3 -> obs 397 (canaux V2) ; 2 -> obs 279 (anciens caches).
    """
    shard_dir = os.path.join(cache_dir, '_shards')
    meta_path = os.path.join(cache_dir, '_meta.pkl')
    if not os.path.isdir(shard_dir) or not os.path.isfile(meta_path):
        raise FileNotFoundError(
            f'Cache introuvable dans {cache_dir} (attendu : _shards/ et '
            f'_meta.pkl). Passez le dossier --cache-dir utilise par '
            f'train_all_sl / train_policy_sl.')
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    ver = meta.get('sample_version')
    if ver == SAMPLE_VERSION:
        expected_n, expected_ch = SAMPLE_VERSION, V2_IN_CHANNELS
    elif ver == SAMPLE_VERSION_PRE_V2:
        expected_n, expected_ch = SAMPLE_VERSION_PRE_V2, N_CHANNELS
    else:
        raise RuntimeError(
            f'Cache incompatible : sample_version={ver} inconnue '
            f'(attendu {SAMPLE_VERSION} ou {SAMPLE_VERSION_PRE_V2}).')
    if meta.get('n_channels') != expected_ch:
        raise RuntimeError(
            f'Cache incompatible : n_channels={meta.get("n_channels")}/'
            f'{expected_ch}, sample_version={ver}/{expected_n}.')
    shards = sorted(glob.glob(os.path.join(shard_dir, 'shard_*.pkl')))
    if not shards:
        raise FileNotFoundError(f'Aucun shard dans {shard_dir}')
    return shards, expected_ch


def cache_n_channels(cache_dir):
    """Nombre de canaux d'obs du cache (397 pour un cache V2)."""
    return check_cache_meta(cache_dir)[1]


def load_multitask_samples(cache_dir, caps, seed=42, verbose=True):
    """Lit tous les shards une fois ; renvoie {head: dict(obs, labels, fids,
    tonpuu)} avec au plus caps[head] echantillons par tete (reservoir)."""
    shards, n_ch = check_cache_meta(cache_dir)
    atype_to_head = {HEAD_TO_ACTION_TYPE[h]: h for h in HEADS}
    obs = {h: np.empty((caps[h], n_ch, N_TILES), np.uint8)
           for h in HEADS}
    lab = {h: np.empty(caps[h], np.int16) for h in HEADS}
    fid = {h: np.empty(caps[h], np.int32) for h in HEADS}
    ton = {h: np.empty(caps[h], np.bool_) for h in HEADS}
    seen = {h: 0 for h in HEADS}
    n = {h: 0 for h in HEADS}
    rng = random.Random(seed)

    t0 = time.time()
    for si, sf in enumerate(shards):
        with open(sf, 'rb') as f:
            shard = pickle.load(f)
        for o, atype, act, f_id, fmt in shard:
            h = atype_to_head.get(atype)
            if h is None or caps[h] <= 0:
                continue
            seen[h] += 1
            if n[h] < caps[h]:
                j = n[h]
                n[h] += 1
            else:
                j = rng.randrange(seen[h])
                if j >= caps[h]:
                    continue
            obs[h][j] = o
            lab[h][j] = act
            fid[h][j] = f_id
            ton[h][j] = (fmt == 'tonpuu')
        del shard
        if verbose and ((si + 1) % 20 == 0 or si + 1 == len(shards)):
            print(f'  [load] {si+1}/{len(shards)} shards  '
                  f'{time.time()-t0:.0f}s  ' +
                  ' '.join(f'{h[:3]}={n[h]}' for h in HEADS), flush=True)

    data = {}
    for h in HEADS:
        k = n[h]
        data[h] = {'obs': obs[h][:k], 'labels': lab[h][:k],
                   'fids': fid[h][:k], 'tonpuu': ton[h][:k],
                   'seen': seen[h]}
    if verbose:
        gb = sum(d['obs'].nbytes for d in data.values()) / 1e9
        print(f'[load] termine en {time.time()-t0:.0f}s, {gb:.1f} Go en RAM',
              flush=True)
        for h in HEADS:
            d = data[h]
            print(f'  {h:8s} garde {len(d["labels"]):>8d} / vus '
                  f'{d["seen"]:>9d}  (tonpuu={int(d["tonpuu"].sum())})',
                  flush=True)
    return data


def split_by_file(data, val_fraction=0.1, seed=42):
    """Split train/val par fichier, meme ensemble de fichiers val pour toutes
    les tetes. Renvoie (train_idx, val_idx) : {head: np.ndarray}."""
    all_fids = np.unique(np.concatenate(
        [d['fids'] for d in data.values() if len(d['fids'])]))
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(all_fids))
    n_val = max(int(len(all_fids) * val_fraction), 1)
    val_files = all_fids[perm[:n_val]]
    train_idx, val_idx = {}, {}
    for h, d in data.items():
        is_val = np.isin(d['fids'], val_files)
        val_idx[h] = np.nonzero(is_val)[0]
        train_idx[h] = np.nonzero(~is_val)[0]
    return train_idx, val_idx


class QuotaBatcher:
    """Batches a quotas fixes par tete. Chaque tete est parcourue en
    permutations successives (re-melangees a chaque tour)."""

    def __init__(self, data, train_idx, batch_size=256, discard_frac=0.5,
                 seed=0):
        self.data = data
        self.rng = np.random.RandomState(seed)
        self.active = [h for h in HEADS if len(train_idx[h]) > 0]
        if not self.active:
            raise RuntimeError('Aucune tete avec des donnees de train.')
        self.quota = self._quotas(batch_size, discard_frac)
        self.perm = {h: self.rng.permutation(train_idx[h])
                     for h in self.active}
        self.pos = {h: 0 for h in self.active}
        self.train_idx = train_idx
        self.batch_size = sum(self.quota.values())

    def _quotas(self, B, df):
        others = [h for h in self.active if h != 'discard']
        if 'discard' not in self.active:
            return {h: max(1, B // len(others)) for h in others}
        if not others:
            return {'discard': B}
        qd = max(1, int(round(B * df)))
        qo = max(1, (B - qd) // len(others))
        q = {h: qo for h in others}
        q['discard'] = qd
        return q

    def _take(self, h, k):
        out = []
        while k > 0:
            p = self.perm[h]
            i = self.pos[h]
            if i >= len(p):
                self.perm[h] = p = self.rng.permutation(self.train_idx[h])
                i = 0
            m = min(k, len(p) - i)
            out.append(p[i:i + m])
            self.pos[h] = i + m
            k -= m
        return np.concatenate(out)

    def next(self):
        xs, hid, ys = [], [], []
        for h in self.active:
            ii = np.sort(self._take(h, self.quota[h]))
            d = self.data[h]
            xs.append(d['obs'][ii])
            ys.append(d['labels'][ii].astype(np.int64))
            hid.append(np.full(len(ii), HEADS.index(h), np.int64))
        return (np.concatenate(xs), np.concatenate(hid),
                np.concatenate(ys))


def prefetch(batcher, n_steps, depth=3):
    """Generateur de n_steps batches prepares dans un thread (sans
    multiprocessing : compatible Windows / Python 3.14)."""
    q = queue.Queue(maxsize=depth)
    stop = threading.Event()

    def worker():
        for _ in range(n_steps):
            if stop.is_set():
                return
            q.put(batcher.next())
        q.put(None)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    try:
        while True:
            item = q.get()
            if item is None:
                return
            yield item
    finally:
        stop.set()
        try:
            while True:
                q.get_nowait()
        except queue.Empty:
            pass
