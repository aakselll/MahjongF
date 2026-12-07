"""[PLAN DANGER - ÉTAPE 3b] La tête wt auxiliaire RL3 comme source de danger.

Pourquoi ce module : le RL3 n'a PAS amélioré le jeu (delta_rank ~ 0 sur 6000
parties, cf. validation seed 777000000) mais ses têtes auxiliaires, elles,
progressent mesurablement — en particulier `wt` (« tuiles attendues par un
adversaire tenpai non furiten » = exactement le label de danger du plan D) :
gain 0.157 -> ~0.20 (plateau vers l'update 180). Tester cette tête DIRECTEMENT
dans le protocole pré-enregistré eval_danger_blend (porte : dng% -20% ET
Δmr <= +0.05) convertit le seul progrès mesurable du RL3 en test de décision,
sans un update de RL de plus.

Ce qui change vs la tête danger de train_danger_head (à lire avant le sweep) :
  * FEATURES : la tête wt lit `rep_forward` (préfixe gelé + blocs rep du
    checkpoint RL3), PAS le tronc SL complet. Il faut passer les MÊMES
    --train-blocks / --rep-blocks que le run RL3, sinon les features sont
    prises à un autre endroit du tronc que celui où la tête a appris ;
  * ENTRAÎNEMENT : BCE NON pondérée (pas de pos_weight), sur les 34 voies
    SANS masque légal — d'où une calibration obligatoire sur le domaine du
    blend (tuiles LÉGALES du fold val des shards danger) ;
  * CALIBRATION : température scalaire ajustée par NLL sur les tuiles légales
    du fold val (game % 10 == val-fold, split PAR PARTIE — le même que
    train_danger_head). Leçon du sweep v1 (ECE 0.280 brut vs 0.005 calibré,
    pénalités x4 à x27 trop fortes) : sigma(sortie) n'est une proba fiable
    QUE calibrée ; la source REFUSE de produire p sans calibration sauf
    --allow-raw-p (déconseillé, reproduit le bug v1).

Le sweep garde sa porte pré-enregistrée inchangée : échec = échec, pas de
rattrapage improvisé.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

from mahjong_ai.rl2.policy import RLPolicy
from mahjong_ai.rl2.auxiliary import AuxHeads
from mahjong_ai.rl.train_danger_head import (
    load_shard, auc_rank, ece_bins, scan_shards)

MAX_CALIB_ENTRIES = 2_000_000        # garde-fou RAM sur les tuiles légales


class WtDangerSource:
    """p_danger(obs 279 canaux) = sigma(tête wt du checkpoint RL3 / T).

    La tête wt (AuxHeads.out['wt']) est appliquée aux features de
    `policy.rep_forward` du checkpoint RL3 — la fonction exacte qu'elle a
    apprise. `T` (température) est fixé par `calibrate()` ; sans calibration,
    `p_tensor` refuse de produire des probabilités (leçon sweep v1).
    """

    def __init__(self, rl3_ckpt, sl_discard_path, device='cpu',
                 train_blocks=3, rep_blocks=3, allow_raw=False):
        ck = torch.load(rl3_ckpt, map_location=device, weights_only=False)
        if not isinstance(ck, dict) or 'aux' not in ck:
            raise SystemExit(
                f"[wt] {rl3_ckpt} n'a pas de clé 'aux' : ce n'est pas un "
                f"checkpoint rl2.train --aux-weight>0 (RL3). Lancer le "
                f"sweep avec --danger-source head sur une tête danger, "
                f"ou pointer --rl3-ckpt sur latest.pt/best.pt du run RL3")
        self.ckpt_path = os.path.abspath(rl3_ckpt)
        self.device = device
        self.allow_raw = bool(allow_raw)
        # policy RL3 : poids du checkpoint chargés SUR le SL de départ
        # (même voie que rl2.validate : init_from) + blocs rep à l'endroit
        # d'entraînement.
        self.policy = RLPolicy(sl_discard_path, device,
                               train_blocks=train_blocks,
                               init_from=rl3_ckpt, rep_blocks=rep_blocks)
        self.policy.eval()
        cfg = ck.get('aux_cfg', {}) or {}
        hidden = int(cfg.get('hidden', 256))
        tasks = list(cfg.get('tasks') or ['wt'])
        if cfg.get('channels') not in (None, self.policy.arch['channels']):
            raise SystemExit(
                f"[wt] aux_cfg.channels={cfg.get('channels')} != SL "
                f"({self.policy.arch['channels']}) : checkpoint incohérent")
        if 'wt' not in tasks:
            raise SystemExit(
                f"[wt] le run RL3 n'a pas de tête wt (tasks={tasks}) : "
                f"rien à exporter")
        aux = AuxHeads(self.policy.arch['channels'], hidden, tasks=tasks)
        aux.load_state_dict(ck['aux'])
        aux.eval()
        for p in aux.parameters():
            p.requires_grad = False
        self.aux = aux.to(device)
        self.calib = None
        self.T = 1.0
        if isinstance(ck.get('wt_calib'), dict):
            self.set_calib(ck['wt_calib'])     # calibration embarquée au run
        calib_s = (f"embarquée (T={self.T:.3f})" if self.calib
                   else "REQUISE (--calib-shards)")
        print(f"[wt] source danger = tête wt du checkpoint RL3 "
              f"({os.path.basename(self.ckpt_path)}) : features rep_forward "
              f"(train_blocks={train_blocks}, rep_blocks={rep_blocks}), "
              f"hidden={hidden}, calibration {calib_s}", flush=True)

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def wt_logits(self, obs_n):
        """Logits wt (B, 34) sur obs 279 canaux (B, 279, 34) numpy/tensor."""
        x = torch.as_tensor(obs_n, dtype=torch.float32, device=self.device)
        h = self.policy.rep_forward(x)
        return self.aux(h)['wt']

    def set_calib(self, calib):
        """Applique une calibration (dict produit par calibrate())."""
        if calib.get('method') != 'temperature':
            raise SystemExit(f"[wt] calib inconnue : {calib.get('method')}")
        self.calib = dict(calib)
        self.T = float(calib['T'])

    @torch.no_grad()
    def p_tensor(self, on):
        """p_danger CALIBRÉE (B, 34) torch, sur le device du sweep."""
        if self.calib is None and not self.allow_raw:
            raise SystemExit(
                "[wt] source NON calibrée : sigma(sortie) n'est pas une "
                "probabilité fiable (bug du sweep v1 : ECE 0.280 brut vs "
                "0.005 calibré). Passer --calib-shards (défaut "
                "checkpoints/danger_data) ou --allow-raw-p (déconseillé)")
        z = self.wt_logits(on)
        return torch.sigmoid(z / self.T)

    @torch.no_grad()
    def p_numpy(self, obs_n):
        """p_danger CALIBRÉE (B, 34) numpy (hors sweep : audit, diagnostics)."""
        return self.p_tensor(obs_n).cpu().numpy().astype(np.float64)

    def describe(self):
        c = self.calib or {}
        return (f"wt T={self.T:.3f} "
                f"ECE {c.get('ece_before', float('nan')):.4f}->"
                f"{c.get('ece_after', float('nan')):.4f} "
                f"AUC(val fold) {c.get('auc', float('nan')):.4f} "
                f"({c.get('n_legal', 0)} tuiles légales)")

    # ------------------------------------------------------------------ #
    def calibrate(self, shards_dir, val_fold=0, batch_size=1024,
                  n_folds=10, steps=300, lr=0.05):
        """Température par NLL sur les tuiles LÉGALES du fold val des shards.

        Shards = dump de dump_danger_data (obs 279c + mask + label danger) :
        mêmes labels que wt, état SL (indépendant de la policy du run RL3).
        Split PAR PARTIE (game % n_folds == val_fold) — jamais par transition.
        Retourne le dict calib (aussi copié dans results.json par le sweep).
        """
        if self.calib is not None:
            return dict(self.calib)
        files = scan_shards(shards_dir)
        zs, ys = [], []
        n_val_rows = 0
        for f in files:
            z_sh = load_shard(f)
            idx = np.flatnonzero((z_sh['game'] % n_folds) == val_fold)
            if len(idx) == 0:
                continue
            n_val_rows += len(idx)
            for s in range(0, len(idx), batch_size):
                j = idx[s:s + batch_size]
                zz = self.wt_logits(z_sh['obs_normal'][j])       # (b, 34)
                m = torch.as_tensor(z_sh['mask'][j], device=self.device) > 0
                y = torch.as_tensor(z_sh['danger'][j], device=self.device) > 0
                sel = m                       # domaine du blend : légales
                zs.append(zz[sel])
                ys.append(y[sel].float())
        if not zs:
            raise SystemExit(
                f"[wt] fold val {val_fold} vide dans {shards_dir} : "
                f"vérifier --calib-shards / --calib-val-fold")
        z = torch.cat(zs)
        y = torch.cat(ys)
        if z.numel() > MAX_CALIB_ENTRIES:
            sel = torch.randperm(z.numel(), device=z.device)[:MAX_CALIB_ENTRIES]
            z, y = z.flatten()[sel], y.flatten()[sel]
        else:
            z, y = z.flatten(), y.flatten()
        n_pos = float(y.sum())
        if n_pos < 50:
            raise SystemExit(
                f"[wt] fold val trop pauvre ({int(n_pos)} positifs légaux) : "
                f"calibration impossible — étendre le dump (étape 1) ou "
                f"changer --calib-val-fold")
        # T par descente de gradient sur un scalaire (NLL/BCE)
        log_t = torch.zeros(1, device=z.device, requires_grad=True)
        opt = torch.optim.Adam([log_t], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(
                z / log_t.exp(), y)
            loss.backward()
            opt.step()
        T = float(log_t.exp().item())
        # métriques AVANT/APRÈS sur les mêmes entrées
        z_np = z.detach().cpu().numpy().astype(np.float64)
        y_np = y.detach().cpu().numpy().astype(np.float64)
        p0 = 1.0 / (1.0 + np.exp(-z_np))
        p1 = 1.0 / (1.0 + np.exp(-z_np / T))
        calib = {'method': 'temperature', 'T': T, 'steps': steps,
                 'ece_before': ece_bins(p0, y_np),
                 'ece_after': ece_bins(p1, y_np),
                 'auc': auc_rank(y_np > 0, p1),
                 'prior_legal': float(y_np.mean()),
                 'n_legal': int(y_np.size), 'n_pos': int(n_pos),
                 'n_val_rows': int(n_val_rows),
                 'val_fold': int(val_fold),
                 'shards': os.path.abspath(shards_dir)}
        self.set_calib(calib)
        print(f"[wt] calibration : T={T:.3f} | ECE {calib['ece_before']:.4f}"
              f" -> {calib['ece_after']:.4f} | AUC {calib['auc']:.4f} | "
              f"prior légal {100 * calib['prior_legal']:.2f}% "
              f"({calib['n_pos']}/{calib['n_legal']})", flush=True)
        if calib['auc'] < 0.55:
            raise SystemExit(
                f"[wt] AUC val {calib['auc']:.4f} <= 0.55 (pile ou face) : "
                f"la tête wt ne sépare pas le danger sur ce fold — sweep "
                f"inutile, économise les GPU-heures (cf. porte d'étape 2)")
        if calib['auc'] < 0.70:
            print("[wt] AVERTISSEMENT : AUC < 0.70 — la source porte un "
                  "signal faible ; la porte du sweep (dng -20% ET Δmr "
                  "<= +0.05) reste l'arbitre", flush=True)
        return dict(calib)
