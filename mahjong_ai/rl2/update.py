"""Mise à jour de la policy sous région de confiance.

Trois freins indépendants contre la dérive (l'ancien pipeline n'en avait
AUCUN d'actif : target_kl=0, kl_coef=0, lr 1e-4 sur 7M paramètres) :

  1. PPO-clip serré (clip_eps 0.1) + arrêt anticipé dès que la KL exacte
     old->new dépasse 1.5 x target_kl : la policy ne peut pas bouger de plus
     d'une fraction contrôlée PAR update, quel que soit le bruit du gradient ;
  2. pénalité KL(pi || pi_SL) EXACTE (sur les 34 actions, pas un estimateur) de
     coefficient `beta_ref`, adaptée par le trainer pour tenir une KL cible :
     la policy reste dans une boule autour du SL ;
  3. LR minuscule sur peu de paramètres (voir RLPolicy.train_blocks).
"""
import numpy as np
import torch

from mahjong_ai.rl2.policy import masked_logits, exact_kl
import torch.nn.functional as F


def _tensors(batch, device):
    t = {
        'obs': torch.as_tensor(batch['obs']),          # f16 CPU (RAM)
        'mask': torch.as_tensor(batch['mask']),
        'action': torch.as_tensor(batch['action']),
        'adv': torch.as_tensor(batch['adv']),
        'lp_old': torch.as_tensor(batch['logp_old_all']),
    }
    return t


CALL_MIN_N = 8   # [RL3-calls] nb min de décisions d'appel par tête/update


@torch.no_grad()
def ref_logprobs(policy, obs, mask, device, chunk=512, head=None):
    """log pi_SL(.|s) — discard (head=None) ou tête d'appel figée."""
    out = []
    for s in range(0, len(obs), chunk):
        x = obs[s:s + chunk].to(device, torch.float32)
        m = mask[s:s + chunk].to(device, torch.float32)
        if head is None:
            lg = masked_logits(policy.ref(x), m, policy.temperature)
        else:
            lg = masked_logits(policy.calls[head]['ref'](x), m,
                               policy.temperature)
        out.append(F.log_softmax(lg, -1).cpu())
    return torch.cat(out)


@torch.no_grad()
def measure(policy, batch, device, chunk=512, max_n=None):
    """KL(pi||SL), accord top-1 avec le SL et entropie sur les états du batch
    (policy COURANTE, sans gradient). [RL3-calls] kl_ref/sl_agree/entropy
    sont la moyenne pondérée sur TOUTES les décisions (discard + appels :
    contrôleur partagé) ; les détails par famille sont en plus (clés
    *_disc / *_calls) pour le log."""
    obs = torch.as_tensor(batch['obs'])
    mask = torch.as_tensor(batch['mask'])
    if max_n and len(obs) > max_n:           # sous-échantillon : métriques seules
        idx = torch.randperm(len(obs))[:max_n]
        obs, mask = obs[idx], mask[idx]
    kls, agree, ent = [], [], []
    for s in range(0, len(obs), chunk):
        x = obs[s:s + chunk].to(device, torch.float32)
        m = mask[s:s + chunk].to(device, torch.float32)
        lg = masked_logits(policy.net(x), m, policy.temperature)
        lr = masked_logits(policy.ref(x), m, policy.temperature)
        lp, lq = F.log_softmax(lg, -1), F.log_softmax(lr, -1)
        kls.append(exact_kl(lp, lq).cpu())
        agree.append((lg.argmax(-1) == lr.argmax(-1)).float().cpu())
        ent.append((-(lp.exp() * lp).sum(-1)).cpu())
    kl_d = float(torch.cat(kls).mean())
    ag_d = float(torch.cat(agree).mean())
    ent_d = float(torch.cat(ent).mean())
    n_d = len(obs)

    # [RL3-calls] famille appels (toutes les décisions : peu nombreuses)
    kl_c = ag_c = ent_c = None
    n_c = 0
    calls_b = batch.get('calls') or {}
    if policy.calls is not None and calls_b:
        ckls, cagree, cent = [], [], []
        for h in sorted(calls_b):
            if h not in policy.calls:
                continue
            co = torch.as_tensor(calls_b[h]['obs'])
            cm = torch.as_tensor(calls_b[h]['mask'])
            for s in range(0, len(co), chunk):
                x = co[s:s + chunk].to(device, torch.float32)
                m = cm[s:s + chunk].to(device, torch.float32)
                lg = masked_logits(policy.calls[h]['net'](x), m,
                                   policy.temperature)
                lr = masked_logits(policy.calls[h]['ref'](x), m,
                                   policy.temperature)
                lp, lq = F.log_softmax(lg, -1), F.log_softmax(lr, -1)
                ckls.append(exact_kl(lp, lq).cpu())
                cagree.append((lg.argmax(-1) == lr.argmax(-1)).float().cpu())
                cent.append((-(lp.exp() * lp).sum(-1)).cpu())
        if ckls:
            kl_c = float(torch.cat(ckls).mean())
            ag_c = float(torch.cat(cagree).mean())
            ent_c = float(torch.cat(cent).mean())
            n_c = int(sum(len(v) for v in ckls))

    if n_c == 0:            # sans appels : valeurs bit à bit historiques
        return {'kl_ref': kl_d, 'sl_agree': ag_d, 'entropy': ent_d,
                'kl_ref_disc': kl_d, 'sl_agree_disc': ag_d,
                'entropy_disc': ent_d, 'kl_ref_calls': None,
                'sl_agree_calls': None, 'entropy_calls': None,
                'n_disc': n_d, 'n_calls': 0}
    tot = n_d + n_c
    return {'kl_ref': (n_d * kl_d + n_c * kl_c) / tot,
            'sl_agree': (n_d * ag_d + n_c * ag_c) / tot,
            'entropy': (n_d * ent_d + n_c * ent_c) / tot,
            'kl_ref_disc': kl_d, 'sl_agree_disc': ag_d,
            'entropy_disc': ent_d,
            'kl_ref_calls': kl_c, 'sl_agree_calls': ag_c,
            'entropy_calls': ent_c, 'n_disc': n_d, 'n_calls': n_c}


def ppo_update(policy, optimizer, batch, device, epochs=2, minibatch=1024,
               clip_eps=0.1, target_kl=0.003, beta_ref=0.1, ent_coef=0.0,
               grad_clip=0.5, measure_gns=False, lambda_dealin=0.0):
    # [RL3-calls] familles du PPO : discard + têtes d'appels retenues par la
    # baseline (>= CALL_MIN_N décisions). Un seul index global, un seul Adam,
    # même early-stop (klold de l'UNION) -> contrôleur partagé. Sans appels,
    # une seule famille : boucle et métriques bit à bit historiques.
    fams = []
    dT = _tensors(batch, device)
    fams.append({'tag': 'd', 'head': None, 't': dT})
    calls_b = batch.get('calls') or {}
    for h in sorted(calls_b):
        if policy.calls is None or h not in policy.calls:
            continue
        if len(calls_b[h]['action']) < CALL_MIN_N:
            continue
        fams.append({'tag': h, 'head': h,
                     't': _tensors(calls_b[h], device)})
    N_d = len(dT['action'])
    if N_d < 16:
        return None
    N = sum(len(f['t']['action']) for f in fams)
    fam_of, offs = [], []
    o = 0
    for fi, f in enumerate(fams):
        n = len(f['t']['action'])
        offs.append((o, o + n))
        fam_of.extend([fi] * n)
        o += n
    fam_of = torch.as_tensor(fam_of)
    for f in fams:                       # refs figées pré-calculées (no_grad)
        f['lp_ref'] = ref_logprobs(policy, f['t']['obs'], f['t']['mask'],
                                   device, head=f['head'])
    # [PLAN B] labels de deal-in exacts, portés par le batch quand le
    # collector a collect_priv=True : aux['wt'][t] = 1 si la tuile t est
    # attendue par un adversaire tenpai NON-furiten (ron possible) ; calcul
    # du VRAI état dans rl2.priv.extract, AVANT l'action -> sans biais.
    # La supervision n'est active qu'en phase gamma=1 (le trainer passe
    # lambda_dealin=0 sinon) : les états observés portent alors les plans
    # oracle COMPLETS, seule façon pour les colonnes d'apprendre le mapping
    # "main adverse visible -> fuire le deal-in". DISCARD SEUL.
    aux = batch.get('aux')
    wt = valid = None
    if lambda_dealin > 0 and aux is not None:
        wt = torch.as_tensor(np.asarray(aux['wt']), dtype=torch.float32)
        valid = torch.as_tensor(np.asarray(aux['valid']), dtype=torch.bool)
        if not bool(valid.any()):
            wt = valid = None
    keys = ('pg', 'kl_ref', 'ent', 'clip', 'gnorm', 'aux', 'dirisk')
    hist = {k: [] for k in keys}         # [plan B] aux/dirisk vides si off
    hist_kl_d, hist_kl_c = [], []        # [RL3-calls] KL par famille
    kl_old_hist = []
    stopped = False
    stop_epoch = 0
    n_steps = 0
    g_list, g_sizes = [], []       # [T10] estimation de la batch utile (GNS)
    policy.eval()
    for ep in range(epochs):
        perm = torch.randperm(N)
        for s in range(0, N, minibatch):
            idx = perm[s:s + minibatch]
            loss = 0.0
            w_pg, w_kl, w_ent, w_clip = [], [], [], []
            kl_old_v = []
            for fi, f in enumerate(fams):
                idx_f = idx[fam_of[idx] == fi]
                if not len(idx_f):
                    continue
                idx_l = idx_f - offs[fi][0]
                x = f['t']['obs'][idx_l].to(device, torch.float32)
                m = f['t']['mask'][idx_l].to(device, torch.float32)
                a = f['t']['action'][idx_l].to(device)
                adv = f['t']['adv'][idx_l].to(device)
                lp_old_all = f['t']['lp_old'][idx_l].to(device)
                lq = f['lp_ref'][idx_l].to(device)

                if f['head'] is None:
                    lp_all = policy.log_probs(x, m)
                else:
                    lp_all = policy.call_log_probs(f['head'], x, m)
                lp = lp_all.gather(1, a[:, None]).squeeze(1)
                lp_old = lp_old_all.gather(1, a[:, None]).squeeze(1)
                ratio = torch.exp(lp - lp_old)
                surr = torch.min(ratio * adv,
                                 torch.clamp(ratio, 1 - clip_eps,
                                             1 + clip_eps) * adv)
                pg = -surr.mean()
                kl_ref = exact_kl(lp_all, lq).mean()
                ent = (-(lp_all.exp() * lp_all).sum(-1)).mean()
                loss = loss + pg + beta_ref * kl_ref - ent_coef * ent
                w_pg.append((pg.item(), len(idx_f)))
                w_kl.append((kl_ref.item(), len(idx_f)))
                w_ent.append((ent.item(), len(idx_f)))

                # [PLAN B] supervision dense anti deal-in : cible = pi_SL
                # renormalisée sur les tuiles légales NON deal-in (garde les
                # préférences offensives du SL parmi les tuiles sûres).
                # DISCARD SEUL (les têtes d'appels n'ont pas de labels wt).
                aux_loss = None
                if f['head'] is None and wt is not None:
                    wt_i = wt[idx_l].to(device)
                    val_i = valid[idx_l].to(device)
                    safe = (wt_i <= 0.5) & (m > 0.5)      # légales non deal-in
                    hb = (val_i & (wt_i > 0.5).any(-1)    # >= 1 deal-in légal
                          & safe.any(-1))                 # et >= 1 tuile sûre
                    if bool(hb.any()):
                        with torch.no_grad():
                            tgt = lq.exp() * safe
                            tgt = tgt / tgt.sum(-1,
                                                keepdim=True).clamp_min(1e-8)
                        aux_loss = (-(tgt * lp_all).sum(-1))[hb].mean()
                        loss = loss + lambda_dealin * aux_loss

                with torch.no_grad():
                    kl_old = exact_kl(lp_old_all, lp_all)
                    kl_old_v.append((kl_old.mean().item(), len(idx_f)))
                    (hist_kl_d if f['head'] is None else
                     hist_kl_c).extend(kl_ref.repeat(len(idx_f)).tolist())
                    if f['head'] is None and aux_loss is not None:
                        hist['aux'].append(float(aux_loss))
                        hist['dirisk'].append(float(
                            (lp_all.exp() * wt_i).sum(-1)[hb].mean()))
                w_clip.append((((ratio - 1).abs() > clip_eps).float()
                               .mean().item(), len(idx_f)))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # [T10] gradient noise scale (McCandlish et al. 2018) : cloné
            # AVANT le clipping, sur le 1er epoch seulement (approximation :
            # la policy dérive légèrement entre minibatches, klold ~0.002).
            # GNS = m * Tr(Var(g_i)) / ||E[g]||² : taille de batch au-delà de
            # laquelle agrandir n'apporte plus rien.
            if measure_gns and ep == 0 and len(g_list) < 12:
                g_list.append(torch.cat(
                    [p.grad.detach().flatten().clone()
                     for p in policy.trainable_parameters()
                     if p.grad is not None]).cpu())
                g_sizes.append(int(len(idx)))
            gn = torch.nn.utils.clip_grad_norm_(
                policy.trainable_parameters(), grad_clip)
            optimizer.step()
            n_steps += 1

            with torch.no_grad():
                hist['pg'].append(
                    float(sum(v * n for v, n in w_pg) / max(len(idx), 1)))
                hist['kl_ref'].append(
                    float(sum(v * n for v, n in w_kl) / max(len(idx), 1)))
                hist['ent'].append(
                    float(sum(v * n for v, n in w_ent) / max(len(idx), 1)))
                hist['clip'].append(
                    float(sum(v * n for v, n in w_clip) / max(len(idx), 1)))
                hist['gnorm'].append(float(gn))
                kl_old_hist.append(
                    float(sum(v * n for v, n in kl_old_v) / max(len(idx), 1)))
            if target_kl and kl_old_hist[-1] > 1.5 * target_kl:
                stopped = True
                stop_epoch = ep + 1
                break
        if stopped:
            break
    out = {k: float(np.mean(v)) for k, v in hist.items() if v}
    out['kl_old'] = float(kl_old_hist[-1])
    out['n_steps'] = n_steps
    out['early_stop'] = stopped
    out['n_epochs'] = (stop_epoch if stopped else epochs)
    out['n_calls'] = N - N_d
    out['kl_ref_disc'] = (float(np.mean(hist_kl_d)) if hist_kl_d else None)
    out['kl_ref_calls'] = (float(np.mean(hist_kl_c)) if hist_kl_c else None)
    # [plan B] perte CE moyenne sur les états supervisés, taux de deal-in
    # attendu sous la policy courante (doit -> 0) et nb d'états supervisés.
    out['aux'] = float(np.mean(hist['aux'])) if hist['aux'] else 0.0
    out['dirisk'] = float(np.mean(hist['dirisk'])) if hist['dirisk'] else 0.0
    out['n_dealin'] = int((valid & (wt > 0.5).any(-1)).sum()) \
        if wt is not None else 0
    if g_list:
        Gs = torch.stack(g_list)
        gbar = Gs.mean(0)
        tr_var = float(((Gs - gbar) ** 2).sum(1).mean())
        m_sz = float(np.mean(g_sizes))
        out['gns'] = m_sz * tr_var / max(float((gbar ** 2).sum()), 1e-12)
        out['gns_n'] = len(g_list)
    return out
