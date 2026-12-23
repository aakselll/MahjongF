"""Avantages RL3 : extension de rl2.advantage avec features sonde/séquence.

Fork de AdvantageEstimator.build avec trois additions, toutes désactivées
par défaut (défauts -> EXACTEMENT le comportement rl2, mêmes dimensions de
features, mêmes valeurs) :

    * features de SONDE (probe) : [topk_mean, n_legal, topk_best, k] —
      fonctions de l'état et de la policy de collecte, JAMAIS de l'action
      échantillonnée (le top-k déterministe est déterminé par les logits,
      pas par le tirage) -> baseline non biaisée, même argument que les
      features danger [T2] et GRP Phi(x_{k-1}) [T2]. Les métriques
      contrefactuelles (gap, top1_match) ne vont JAMAIS dans la ridge :
      ce sont des diagnostics ;
    * feature de VALEUR TEMPORELLE : E[paiement de la manche] prédit par le
      réseau parallèle (rl3.temporal) depuis la fenêtre d'événements —
      fonction de l'état public avant décision -> non biaisée ;
    * transport des cibles vr : batch['seq'] (B, 4, L) + batch['seq_valid']
      ; les retours G du batch servent de cibles (aucun changement).

Le batch porte en plus batch['probe'] (liste de dicts de métriques par
transition, vide si sonde off) — consommé par le logging du trainer.
"""
import numpy as np

from mahjong_ai.rl2.advantage import (
    AdvantageEstimator, decision_features, DANGER_FEAT_DIM)
from mahjong_ai.rl2.priv import PRIV_DIM
from mahjong_ai.rl3.probe import probe_features, PROBE_FEAT_DIM


class R3AdvantageEstimator(AdvantageEstimator):
    def __init__(self, *a, probe_feat=False, seq_feat=False, **k):
        super().__init__(*a, **k)
        self.probe_feat = bool(probe_feat)      # features sonde dans ridge
        self.seq_feat = bool(seq_feat)          # feature E[G] séquentielle
        self.seq_value_fn = None                # seqs (n,4,L) -> (n,) ou None

    # ---------------------------------------------------------------- #
    def _seq_values(self, seq, valid):
        """E[paiement] prédit par le réseau parallèle (0 où pas de seq)."""
        n = len(valid)
        out = np.zeros(n, np.float32)
        if self.seq_value_fn is None or seq is None:
            return out
        idx = np.nonzero(valid)[0]
        if len(idx):
            out[idx] = np.asarray(self.seq_value_fn(seq[idx]),
                                  np.float32)
        return out

    def build(self, episodes):
        obs, mask, act, lp_old, G, feats, ctrl = [], [], [], [], [], [], []
        aux_l = {'oh': [], 'wt': [], 'tp': [], 'rk': [], 'valid': []}
        seq_l, seq_ok = [], []
        probe_rows = []
        probe_gaps, probe_top1 = [], []
        # [RL3-calls] transitions d'appels, par tête
        c_obs, c_mask, c_act, c_lp = {}, {}, {}, {}
        c_G, c_f, c_ctrl = {}, {}, {}
        for ep in episodes:
            Gr = self._round_returns(ep)
            ctrl_r = ep.get('ctrl_rewards') or {}
            grp_ctx = ep.get('grp_ctx') or {}
            for t in ep['transitions']:
                key = (t['seat'], t['round'])
                if key not in Gr:
                    continue
                h = t.get('head')
                if h is not None:
                    # [RL3-calls] décision d'appel : mêmes blocs de features
                    # que le discard (ridge commune -> MÊME largeur), avec
                    # zéros pour les blocs sans données d'appel (danger,
                    # priv, sonde : DISCARD seulement) ; la colonne seq est
                    # ajoutée après la boucle comme pour le discard.
                    f = [ep['round_ctx'][key],
                         np.array([grp_ctx.get(key, 0.0)], np.float32),
                         decision_features(t['obs']),
                         np.zeros(DANGER_FEAT_DIM, np.float32)]
                    if self.priv:
                        pv = t.get('priv')
                        f.append(np.zeros(PRIV_DIM, np.float32) if pv is None
                                 else np.asarray(pv, np.float32))
                    if self.probe_feat:
                        f.append(probe_features(t.get('probe')))
                    c_obs.setdefault(h, []).append(t['obs'])
                    c_mask.setdefault(h, []).append(t['mask'])
                    c_act.setdefault(h, []).append(t['action'])
                    c_lp.setdefault(h, []).append(t['logp_all'])
                    c_G.setdefault(h, []).append(Gr[key])
                    c_f.setdefault(h, []).append(np.concatenate(f))
                    c = ctrl_r.get(key)
                    c_ctrl.setdefault(h, []).append(
                        np.nan if c is None else float(c))
                    continue
                obs.append(t['obs'])
                mask.append(t['mask'])
                act.append(t['action'])
                lp_old.append(t['logp_all'])
                G.append(Gr[key])
                f = [ep['round_ctx'][key],
                     np.array([grp_ctx.get(key, 0.0)], np.float32),
                     decision_features(t['obs']),
                     np.asarray(t.get('danger') or (0.0, 0.0), np.float32)]
                if self.priv:
                    pv = t.get('priv')
                    f.append(np.zeros(PRIV_DIM, np.float32) if pv is None
                             else np.asarray(pv, np.float32))
                if self.priv or self.collect_aux:
                    ax = t.get('aux')
                    aux_l['valid'].append(ax is not None)
                    aux_l['oh'].append(ax['oh'] if ax is not None
                                       else np.zeros((3, 34), np.uint8))
                    aux_l['wt'].append(ax['wt'] if ax is not None
                                       else np.zeros(34, np.uint8))
                    aux_l['tp'].append(ax['tp'] if ax is not None
                                       else np.zeros(3, np.uint8))
                    aux_l['rk'].append(int(ep['final_rank'][t['seat']]) - 1)
                # ---- [RL3-mikiri] sonde + séquence ----
                pr = t.get('probe')
                if self.probe_feat:
                    f.append(probe_features(pr))
                if pr is not None and not pr.get('err'):
                    probe_gaps.append(float(pr['gap']))
                    probe_top1.append(1.0 if pr['top1_match'] else 0.0)
                probe_rows.append(pr)
                sq = t.get('seq')
                if sq is not None:
                    seq_l.append(sq)
                    seq_ok.append(True)
                else:
                    seq_l.append(np.zeros((4, sq.shape[-1]), np.uint8)
                                 if sq is not None else None)
                    seq_ok.append(False)
                feats.append(np.concatenate(f))
                c = ctrl_r.get(key)
                ctrl.append(np.nan if c is None else float(c))
        if not obs:
            return None
        G = np.asarray(G, np.float32)
        X = np.stack(feats).astype(np.float32)
        C = np.asarray(ctrl, np.float32)
        has_ctrl = np.isfinite(C)

        # ---- séquence : batch + feature E[G] (réseau parallèle) ----
        seq_b = seq_valid = None
        seq_val = np.zeros(len(G), np.float32)
        if self.seq_feat and any(seq_ok):
            shape = next(s.shape for s in seq_l if s is not None)
            seq_b = np.stack([s if s is not None
                              else np.zeros(shape, np.uint8) for s in seq_l])
            seq_valid = np.asarray(seq_ok, bool)
            seq_val = self._seq_values(seq_b, seq_valid)
            X = np.concatenate([X, seq_val[:, None].astype(np.float32)],
                               axis=1)
            # [RL3-calls] colonne seq à zéro pour les appels (pas de
            # capture hors discard, collector rl3) -> même largeur que X
            # pour la ridge commune.
            for h in c_f:
                c_f[h] = [np.concatenate([r, np.zeros(1, np.float32)])
                          for r in c_f[h]]

        # ---- [T1] control variate duplicate (manches contrôlées) ----
        G_work, ev_ctrl, n_ctrl = self._apply_ctrl(G, C, has_ctrl)

        # ---- baseline (ajustée sur le PASSÉ, appliquée au batch frais) ----
        ev = 0.0
        pred = self.baseline.predict(X) if self.use_baseline else None
        if pred is not None:
            A = G_work - pred
            ev = 1.0 - float(A.var()) / max(float(G_work.var()), 1e-8)
            used = 'ridge'
        else:
            A = G_work - G_work.mean()
            used = 'mean'
        if self.use_baseline:
            self.baseline.add(X, G_work)

        sd = float(A.std())
        if self.adv_scale is None:
            self.adv_scale = max(sd, 1e-3)
        else:
            m = self.scale_momentum
            self.adv_scale = m * self.adv_scale + (1 - m) * max(sd, 1e-3)
        A_n = np.clip(A / self.adv_scale, -self.adv_clip, self.adv_clip)
        ev_tot = 1.0 - float(A.var()) / max(float(G.var()), 1e-8)

        # --- [RL3-calls] avantages des têtes d'appels (helper commun) ---
        calls_b, n_calls, ev_calls = self._build_calls(
            c_obs, c_mask, c_act, c_lp, c_G, c_f, c_ctrl)

        aux_b = None
        if (self.priv or self.collect_aux) and any(aux_l['valid']):
            aux_b = {'oh': np.stack(aux_l['oh']), 'wt': np.stack(aux_l['wt']),
                     'tp': np.stack(aux_l['tp']),
                     'rk': np.asarray(aux_l['rk'], np.int64),
                     'valid': np.asarray(aux_l['valid'], bool)}
        return {
            'aux': aux_b,
            'obs': np.stack(obs), 'mask': np.stack(mask),
            'action': np.asarray(act, np.int64),
            'logp_old_all': np.stack(lp_old).astype(np.float32),
            'adv': A_n.astype(np.float32), 'G': G,
            'calls': calls_b or None,
            'seq': seq_b, 'seq_valid': seq_valid,
            'probe': probe_rows,
            'info': {'baseline': used, 'ev': ev_tot, 'ev_ridge': ev,
                     'ev_ctrl': ev_ctrl,
                     'ctrl_beta': self.ctrl_beta,
                     'n_ctrl': n_ctrl,
                     'g_std': float(G.std()),
                     'adv_std_raw': sd, 'adv_scale': self.adv_scale,
                     'probe_gap': (float(np.mean(probe_gaps))
                                   if probe_gaps else float('nan')),
                     'probe_top1': (float(np.mean(probe_top1))
                                    if probe_top1 else float('nan')),
                     'n_probe': len(probe_gaps),
                     'n': len(G),
                     'n_calls': n_calls,
                     'ev_calls': ev_calls,
                     'n_call': {h: int(calls_b[h]['n'])
                                for h in calls_b}}}
