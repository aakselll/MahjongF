"""Tâches auxiliaires à supervision DENSE et SANS BRUIT DE CHANCE.

Problème : le retour d'une manche a un écart-type ~7 alors qu'une défausse
change l'espérance de ~0.01-0.1. Le gradient de politique ne peut donc pas, à
l'échelle de ce dépôt, faire APPRENDRE une représentation. Les labels cachés du
simulateur (mains adverses, attentes, tenpai) sont au contraire exacts, denses
(un par décision) et indépendants de la chance future.

Principe (UNREAL, Jaderberg 2017 ; Mortal : perte de rang auxiliaire ;
belief-grounded networks) : des têtes auxiliaires lisent les features
intermédiaires et sont entraînées en supervisé. Répartition des rôles :

    blocs gelés  |  blocs "rep" (aux seulement)  |  blocs PPO + tête discard
    ------------- ------------------------------- ------------------------
    SL figé       aux (bas bruit) + distillation   PPO (haut bruit, KL-SL)

* Les blocs "rep" ne reçoivent JAMAIS le gradient PPO (déjà dans le préfixe
  no_grad de RLPolicy). Ils reçoivent le gradient auxiliaire, plus un terme de
  DISTILLATION KL(pi_avant || pi_apres) qui préserve le comportement : on
  enrichit la représentation sans que la policy dérive.
* Étape d'échauffement : têtes seules (heads_only) sur trunk gelé = SONDE
  linéaire de ce que le SL encode déjà de l'état caché (gain de référence).

Métrique d'honnêteté : gain_k = 1 - loss_k / loss_prior_k, mesuré sur le batch
FRAIS avant tout apprentissage dessus (hors-échantillon), où loss_prior est la
perte du meilleur prédicteur constant. gain = fraction d'incertitude retirée.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mahjong_ai.rl2.policy import masked_logits, exact_kl

TASKS = ('oh', 'wt', 'tp', 'rk')
DEFAULT_WEIGHTS = {'oh': 1.0, 'wt': 1.0, 'tp': 0.5, 'rk': 0.2}
_OUT = {'oh': 3 * 34, 'wt': 34, 'tp': 3, 'rk': 4}
_EPS = 1e-6


def parse_weights(spec):
    """'oh=1,wt=1,tp=0.5,rk=0.2' -> dict (tâche absente = désactivée)."""
    if not spec:
        return dict(DEFAULT_WEIGHTS)
    w = {}
    for part in spec.split(','):
        k, v = part.split('=')
        k = k.strip()
        if k not in TASKS:
            raise SystemExit(f"tâche auxiliaire inconnue '{k}' (parmi {TASKS})")
        if float(v) > 0:
            w[k] = float(v)
    return w


class AuxHeads(nn.Module):
    """Lit les features (B, C, 34, 1) d'un bloc intermédiaire."""

    def __init__(self, channels, hidden=256, tasks=TASKS):
        super().__init__()
        self.channels, self.hidden, self.tasks = channels, hidden, tuple(tasks)
        self.proj = nn.Sequential(nn.Conv2d(channels, 16, 1), nn.ReLU())
        self.fc = nn.Sequential(nn.Linear(16 * 34, hidden), nn.ReLU())
        self.out = nn.ModuleDict({k: nn.Linear(hidden, _OUT[k])
                                  for k in self.tasks})
        # taux de base GLISSANT (EMA) des labels : le prédicteur constant de
        # référence ne doit pas être ajusté sur le batch qu'il évalue (sinon il
        # est trop bon sur les évènements rares et le gain explose en négatif)
        for k in self.tasks:
            self.register_buffer(f'prior_{k}',
                                 torch.full((_OUT[k],), float('nan')))

    def forward(self, h):
        z = self.fc(self.proj(h).flatten(1))
        return {k: head(z) for k, head in self.out.items()}

    @torch.no_grad()
    def init_from_targets(self, tgt):
        """Biais de sortie = logit du taux de base (une seule fois, tant que
        le prior n'est pas initialisé). Sans cela, une tête aléatoire prédit
        ~0.5 pour des évènements rares (~1e-3) : perte ~100x le prior et
        gradients énormes dans le tronc dès que les blocs rep s'entraînent."""
        for k in self.tasks:
            if not torch.isnan(getattr(self, f'prior_{k}')).any():
                return
        for k in self.tasks:
            if k == 'rk':
                q = torch.bincount(tgt[k], minlength=4).float()
                q = (q / q.sum().clamp_min(1.0)).clamp(1e-3, 1.0)
                self.out[k].bias.copy_(torch.log(q / q.sum()))
            else:
                p = tgt[k].mean(0).clamp(1e-3, 1 - 1e-3)
                self.out[k].bias.copy_(torch.log(p / (1 - p)))
            self.out[k].weight.mul_(0.1)      # départ ~ prédicteur constant

    def config(self):
        return {'channels': self.channels, 'hidden': self.hidden,
                'tasks': list(self.tasks)}


# ---------------------------------------------------------------------- #
def _targets(A, idx, device):
    t = {'oh': torch.as_tensor(A['oh'][idx], dtype=torch.float32,
                               device=device).reshape(len(idx), -1) / 4.0,
         'wt': torch.as_tensor(A['wt'][idx], dtype=torch.float32,
                               device=device),
         'tp': torch.as_tensor(A['tp'][idx], dtype=torch.float32,
                               device=device),
         'rk': torch.as_tensor(A['rk'][idx], dtype=torch.long, device=device)}
    return t


def task_losses(out, tgt, tasks):
    """Perte moyenne par tâche (BCE sur cibles souples/binaires ; CE rang)."""
    L = {}
    for k in tasks:
        if k == 'rk':
            L[k] = F.cross_entropy(out[k], tgt[k])
        else:
            L[k] = F.binary_cross_entropy_with_logits(out[k], tgt[k])
    return L


MIN_POS = 20            # sous ce nb de positifs, le gain n'est pas défini
_EMA = 0.9


def prior_losses(tgt, tasks, aux=None):
    """Perte du prédicteur CONSTANT de référence = taux de base des batchs
    PRÉCÉDENTS (hors-échantillon ; le 1er batch utilise son propre taux).
    NaN si la tâche a trop peu de positifs pour que le gain ait un sens."""
    P = {}
    for k in tasks:
        if k == 'rk':
            marg = torch.bincount(tgt[k], minlength=4).float()
            marg = marg / marg.sum().clamp_min(1.0)
        else:
            marg = tgt[k].mean(0)
        buf = getattr(aux, f'prior_{k}', None) if aux is not None else None
        ref = marg if (buf is None or torch.isnan(buf).any()) \
            else buf.to(marg.device)
        ref = ref.clamp(1e-3, 1.0 - 1e-3)
        if k == 'rk':
            ref = ref / ref.sum()
            loss = float(-torch.log(ref[tgt[k]]).mean())
            ok = True
        else:
            y = tgt[k]
            loss = float(-(y * torch.log(ref) +
                           (1 - y) * torch.log(1 - ref)).mean())
            ok = float((y > 0).sum()) >= MIN_POS
        P[k] = loss if ok else float('nan')
        if buf is not None:
            buf.copy_(marg.to(buf.device) if torch.isnan(buf).any()
                      else _EMA * buf + (1 - _EMA) * marg.to(buf.device))
    return P


@torch.no_grad()
def measure_aux(policy, aux, batch, device, tasks, max_n=4096, chunk=512):
    """Gain hors-échantillon par tâche sur le batch FRAIS (avant entraînement)."""
    A = batch['aux']
    valid = np.nonzero(A['valid'])[0]
    if len(valid) < 64:
        return {}
    if len(valid) > max_n:
        valid = np.random.RandomState(0).choice(valid, max_n, replace=False)
    outs = {k: [] for k in tasks}
    policy.eval()
    tgt = _targets(A, valid, device)
    aux.init_from_targets(tgt)              # 1re mesure : biais = taux de base
    for s in range(0, len(valid), chunk):
        ii = valid[s:s + chunk]
        x = torch.as_tensor(batch['obs'][ii]).to(device, torch.float32)
        o = aux(policy.rep_forward(x))
        for k in tasks:
            outs[k].append(o[k])
    out = {k: torch.cat(v) for k, v in outs.items()}
    L = task_losses(out, tgt, tasks)
    P = prior_losses(tgt, tasks, aux)
    return {k: (1.0 - float(L[k]) / max(P[k], 1e-8))
            if P[k] == P[k] else float('nan') for k in tasks}


@torch.no_grad()
def _target_logprobs(policy, batch, idx, device, chunk=512):
    lps = []
    for s in range(0, len(idx), chunk):
        ii = idx[s:s + chunk]
        x = torch.as_tensor(batch['obs'][ii]).to(device, torch.float32)
        m = torch.as_tensor(batch['mask'][ii]).to(device, torch.float32)
        lps.append(torch.log_softmax(
            masked_logits(policy.net(x), m, policy.temperature), -1).cpu())
    return torch.cat(lps)


def rep_update(policy, aux, opt, batch, device, weights, aux_weight=1.0,
               kl_weight=1.0, kl_max=0.01, epochs=1, minibatch=1024,
               grad_clip=1.0, heads_only=False):
    """Une étape de représentation sur le batch courant.

    heads_only=True (échauffement, ou rep_blocks == 0) : seules les têtes
    apprennent, le tronc est intact -> sonde. Sinon les blocs "rep" apprennent
    avec : aux_weight * L_aux + kl_weight * KL(pi_cible || pi), pi_cible = la
    policy telle qu'elle est AVANT cette étape (préservation du comportement),
    avec arrêt anticipé dès que la KL moyenne dépasse 1.5 * kl_max.
    """
    A = batch.get('aux')
    if A is None:
        return None
    tasks = [k for k in aux.tasks if k in weights]
    valid = np.nonzero(A['valid'])[0]
    if len(valid) < 64 or not tasks:
        return None
    policy.eval()
    gain = measure_aux(policy, aux, batch, device, tasks)      # AVANT
    heads_only = heads_only or not policy.rep_parameters()
    lp_t = None if heads_only else _target_logprobs(policy, batch, valid,
                                                   device)
    n = len(valid)
    hist = {'loss': [], 'kl': []}
    stopped, steps = False, 0
    kl_run = 0.0
    with policy.rep_grad(enabled=not heads_only):
        for ep in range(epochs):
            perm = np.random.permutation(n)
            for s in range(0, n, minibatch):
                p = perm[s:s + minibatch]
                ii = valid[p]
                x = torch.as_tensor(batch['obs'][ii]).to(device, torch.float32)
                h = policy.rep_forward(x)
                out = aux(h.detach() if heads_only else h)
                tgt = _targets(A, ii, device)
                L = task_losses(out, tgt, tasks)
                l_aux = sum(weights[k] * L[k] for k in tasks)
                loss = aux_weight * l_aux
                if not heads_only and kl_weight > 0:
                    m = torch.as_tensor(batch['mask'][ii]).to(device,
                                                              torch.float32)
                    lp = torch.log_softmax(
                        masked_logits(policy.suffix(h), m,
                                      policy.temperature), -1)
                    kl = exact_kl(lp_t[p].to(device), lp).mean()
                    loss = loss + kl_weight * kl
                    hist["kl"].append(float(kl.detach()))
                    kl_run = float(np.mean(hist['kl'][-8:]))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [q for g in opt.param_groups for q in g['params']
                     if q.grad is not None], grad_clip)
                opt.step()
                steps += 1
                hist["loss"].append(float(l_aux.detach()))
                if (not heads_only) and kl_run > 1.5 * kl_max:
                    stopped = True
                    break
            if stopped:
                break
    kl_final = 0.0
    if not heads_only:                       # KL réelle après l'étape
        with torch.no_grad():
            sub = np.random.RandomState(1).choice(
                n, min(n, 2048), replace=False)
            lp_new = _target_logprobs(policy, batch, valid[sub], device)
            kl_final = float(exact_kl(lp_t[sub], lp_new).mean())
    return {'gain': gain, 'loss_aux': float(np.mean(hist['loss'])),
            'kl_t': kl_final,
            'steps': steps, 'stopped': stopped, 'heads_only': heads_only}
