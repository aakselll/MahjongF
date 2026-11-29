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


@torch.no_grad()
def ref_logprobs(policy, obs, mask, device, chunk=512):
    out = []
    for s in range(0, len(obs), chunk):
        x = obs[s:s + chunk].to(device, torch.float32)
        m = mask[s:s + chunk].to(device, torch.float32)
        lg = masked_logits(policy.ref(x), m, policy.temperature)
        out.append(F.log_softmax(lg, -1).cpu())
    return torch.cat(out)


@torch.no_grad()
def measure(policy, batch, device, chunk=512, max_n=None):
    """KL(pi||SL), accord top-1 avec le SL et entropie sur les états du batch
    (policy COURANTE, sans gradient)."""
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
    return {'kl_ref': float(torch.cat(kls).mean()),
            'sl_agree': float(torch.cat(agree).mean()),
            'entropy': float(torch.cat(ent).mean())}


def ppo_update(policy, optimizer, batch, device, epochs=2, minibatch=1024,
               clip_eps=0.1, target_kl=0.003, beta_ref=0.1, ent_coef=0.0,
               grad_clip=0.5, measure_gns=False):
    N = len(batch['action'])
    if N < 16:
        return None
    T = _tensors(batch, device)
    lp_ref = ref_logprobs(policy, T['obs'], T['mask'], device)
    keys = ('pg', 'kl_ref', 'ent', 'clip', 'gnorm')
    hist = {k: [] for k in keys}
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
            x = T['obs'][idx].to(device, torch.float32)
            m = T['mask'][idx].to(device, torch.float32)
            a = T['action'][idx].to(device)
            adv = T['adv'][idx].to(device)
            lp_old_all = T['lp_old'][idx].to(device)
            lq = lp_ref[idx].to(device)

            lp_all = policy.log_probs(x, m)
            lp = lp_all.gather(1, a[:, None]).squeeze(1)
            lp_old = lp_old_all.gather(1, a[:, None]).squeeze(1)
            ratio = torch.exp(lp - lp_old)
            surr = torch.min(ratio * adv,
                             torch.clamp(ratio, 1 - clip_eps,
                                         1 + clip_eps) * adv)
            pg = -surr.mean()
            kl_ref = exact_kl(lp_all, lq).mean()
            ent = (-(lp_all.exp() * lp_all).sum(-1)).mean()
            loss = pg + beta_ref * kl_ref - ent_coef * ent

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
                kl_old = exact_kl(lp_old_all, lp_all).mean().item()
                hist['pg'].append(pg.item())
                hist['kl_ref'].append(kl_ref.item())
                hist['ent'].append(ent.item())
                hist['clip'].append(
                    ((ratio - 1).abs() > clip_eps).float().mean().item())
                hist['gnorm'].append(float(gn))
                kl_old_hist.append(kl_old)
            if target_kl and kl_old > 1.5 * target_kl:
                stopped = True
                stop_epoch = ep + 1
                break
        if stopped:
            break
    out = {k: float(np.mean(v)) for k, v in hist.items()}
    out['kl_old'] = float(kl_old_hist[-1])
    out['n_steps'] = n_steps
    out['early_stop'] = stopped
    out['n_epochs'] = (stop_epoch if stopped else epochs)
    if g_list:
        Gs = torch.stack(g_list)
        gbar = Gs.mean(0)
        tr_var = float(((Gs - gbar) ** 2).sum(1).mean())
        m_sz = float(np.mean(g_sizes))
        out['gns'] = m_sz * tr_var / max(float((gbar ** 2).sum()), 1e-12)
        out['gns_n'] = len(g_list)
    return out
