"""Policy de fine-tuning : le modèle SL discard, sans aucun canal en plus.

Choix de conception (cf. RL2.md, "pourquoi l'ancien RL divergeait") :

* MÊME architecture et MÊMES 279 canaux d'entrée que le SL -> au pas 0 la
  policy est EXACTEMENT le SL (KL = 0, accord top-1 = 100 %). Pas de canaux
  oracle dans la policy (le guidage oracle injectait du bruit dès le pas 0 et
  créait un décalage de distribution train/déploiement).
* BatchNorm TOUJOURS en mode eval : les statistiques ne bougent jamais, la
  policy qui joue est exactement celle qu'on optimise.
* Seuls les `train_blocks` derniers blocs résiduels + la tête sont entraînés ;
  le reste du tronc est gelé. Moins de paramètres libres = moins de dérive
  aléatoire accumulée par un gradient très bruité.
* `ref` : copie gelée du SL de départ (ancre KL + métriques d'accord).
* Température T : la policy EST softmax(logits / T). On échantillonne, on
  optimise et on mesure la KL sur cette même distribution ; au déploiement on
  fait argmax (indépendant de T).
"""
import contextlib
import copy
import os

import torch
import torch.nn.functional as F

from mahjong_ai.agents.suphx_cnn import (
    build_model, adapt_in_channels, N_CHANNELS,
)

NEG = -1e4          # logit des actions illégales (fini : pas de NaN en KL)

CALL_HEADS = ('riichi', 'chow', 'pong', 'kong')


def load_state_any(path, device='cpu'):
    """Charge un checkpoint SL ('model_state_dict') ou RL ('policy') et
    renvoie (state_dict 279 canaux, config)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(ck.get('config', {})) if isinstance(ck, dict) else {}
    if 'model_state_dict' in ck:
        sd = dict(ck['model_state_dict'])
    elif 'policy' in ck:
        sd = dict(ck['policy'])
    else:
        raise SystemExit(f"checkpoint inconnu {path}: clés {list(ck)}")
    key = 'trunk.input_conv.weight'
    if key in sd and sd[key].shape[1] != N_CHANNELS:
        sd[key] = adapt_in_channels(sd[key], N_CHANNELS)
    return sd, cfg, ck


def masked_logits(logits, mask, temperature=1.0):
    return logits / temperature + (mask - 1.0) * (-NEG)


class RLPolicy:
    def __init__(self, sl_path, device='cpu', train_blocks=3,
                 temperature=1.0, init_from=None, rep_blocks=0,
                 sl_frozen=None, call_train_blocks=None):
        sd, cfg, ck = load_state_any(sl_path, device)
        self.arch = {'channels': cfg.get('channels', 256),
                     'n_blocks': cfg.get('n_blocks', 16)}
        self.device = device
        self.temperature = float(temperature)
        self.val_acc = ck.get('val_acc', None)

        self.net = build_model('discard', in_channels=N_CHANNELS,
                               **self.arch).to(device)
        self.net.load_state_dict(sd)
        self.ref = copy.deepcopy(self.net)
        for p in self.ref.parameters():
            p.requires_grad = False
        self.ref.eval()

        # [RL3-calls] têtes d'appels entraînables (riichi/chow/pong/kong) :
        # même recette que le discard — même architecture que le SL, poids
        # initiaux = SL (policy == SL au pas 0), ref figée pour l'ancre KL,
        # seuls les K derniers blocs + la tête binaire sont entraînés.
        # sl_frozen=None ou call_train_blocks=None -> pas d'appels en RL
        # (comportement rl2/rl3 historique, bit à bit).
        self.calls = None
        if sl_frozen is not None and call_train_blocks is not None:
            self._init_calls(sl_frozen, int(call_train_blocks), device)

        if init_from is not None:               # reprise d'un run rl2/rl3
            sd2, _, ck2 = load_state_any(init_from, device)
            self.load_state_dict(sd2)           # route discard + calls
            cn = ck2.get('call_nets') if isinstance(ck2, dict) else None
            if cn and self.calls:               # poids des têtes d'appels
                for h, csd in cn.items():
                    if h in self.calls:
                        self.calls[h]['net'].load_state_dict(csd)
                        self.calls[h]['net'].eval()

        self.train_blocks = int(train_blocks)
        self._set_trainable()
        # [RL3] blocs "rep" : juste AU-DESSUS du préfixe gelé et JUSQU'AU
        # premier bloc PPO. Jamais optimisés par PPO (ils font partie du
        # préfixe no_grad) ; ils reçoivent seulement le gradient auxiliaire
        # (aux.rep_update) sous contexte rep_grad(). rep_blocks=0 -> inchangé.
        self.rep_blocks = int(rep_blocks)
        if self.rep_blocks > 0 and self.train_blocks < 0:
            raise ValueError("rep_blocks > 0 incompatible avec "
                             "train_blocks=-1 (tronc entier déjà PPO)")
        self.first_rep = max(0, self.first_trainable - self.rep_blocks)
        self.net.eval()

    # -- [RL3-calls] têtes d'appels --------------------------------------- #
    def _init_calls(self, sl_dir, k, device):
        """Charge les têtes SL d'appels comme politiques entraînables (+ refs
        figées). Une tête absente du dossier reste au SL figé du collector
        (pas de RL pour elle). k = blocs résiduels entraînés par tête
        (-1 = tronc entier, 0 = tête binaire seule)."""
        self.calls = {}
        for h in CALL_HEADS:
            path = os.path.join(sl_dir, f'{h}.pt')
            if not os.path.isfile(path):
                continue
            cck = torch.load(path, map_location=device, weights_only=False)
            c = cck.get('config', {})
            net = build_model(h, channels=c.get('channels', 256),
                              n_blocks=c.get('n_blocks', 16),
                              binary_hidden=c.get('binary_hidden', 256),
                              in_channels=N_CHANNELS).to(device)
            net.load_state_dict(cck['model_state_dict'])
            net.eval()
            ref = copy.deepcopy(net)
            for p in ref.parameters():
                p.requires_grad = False
            ref.eval()
            nb = len(net.trunk.blocks)
            kb = nb if k < 0 else min(k, nb)
            first = nb - kb
            for p in net.parameters():
                p.requires_grad = False
            for b in net.trunk.blocks[first:]:
                for p in b.parameters():
                    p.requires_grad = True
            for p in net.head.parameters():
                p.requires_grad = True
            if kb == nb:
                for m in (net.trunk.input_conv, net.trunk.bn_in):
                    for p in m.parameters():
                        p.requires_grad = True
            self.calls[h] = {
                'net': net, 'ref': ref,
                'n_out': 4 if h == 'chow' else 2,
                'first_trainable': first, 'train_blocks': kb,
                'arch': {'channels': c.get('channels', 256),
                         'n_blocks': c.get('n_blocks', 16),
                         'binary_hidden': c.get('binary_hidden', 256)}}
        if not self.calls:
            self.calls = None

    def call_log_probs(self, h, x, mask):
        """log pi_h(.|s) de la tête d'appel h (2 options, 4 pour chow)."""
        net = self.calls[h]['net']
        return F.log_softmax(masked_logits(net(x), mask, self.temperature),
                             dim=-1)

    @torch.no_grad()
    def call_ref_log_probs(self, h, x, mask):
        ref = self.calls[h]['ref']
        return F.log_softmax(masked_logits(ref(x), mask, self.temperature),
                             dim=-1)

    def describe_calls(self):
        if not self.calls:
            return ''
        ks = sorted(c['train_blocks'] for c in self.calls.values())
        return (f"calls=on {','.join(sorted(self.calls))} (K={ks[0]}, "
                f"{len(self.calls)}/4 têtes)")

    # -- gel partiel ----------------------------------------------------- #
    def _set_trainable(self):
        n = len(self.net.trunk.blocks)
        k = n if self.train_blocks < 0 else min(self.train_blocks, n)
        self.first_trainable = n - k
        for p in self.net.parameters():
            p.requires_grad = False
        for b in self.net.trunk.blocks[self.first_trainable:]:
            for p in b.parameters():
                p.requires_grad = True
        for p in self.net.head.parameters():
            p.requires_grad = True
        if k == n:                                # tronc entier
            for m in (self.net.trunk.input_conv, self.net.trunk.bn_in):
                for p in m.parameters():
                    p.requires_grad = True

    def trainable_parameters(self):
        ps = [p for p in self.net.parameters() if p.requires_grad]
        if self.calls:
            for c in self.calls.values():
                ps += [p for p in c['net'].parameters() if p.requires_grad]
        return ps

    def n_trainable(self):
        return sum(p.numel() for p in self.trainable_parameters())

    # -- [RL3] blocs de représentation (gradient auxiliaire seulement) ------ #
    def rep_parameters(self):
        """Paramètres des blocs [first_rep, first_trainable) (requires_grad
        False hors du contexte rep_grad : PPO / GNS / drift les ignorent)."""
        out = []
        for b in self.net.trunk.blocks[self.first_rep:self.first_trainable]:
            out.extend(b.parameters())
        return out

    @contextlib.contextmanager
    def rep_grad(self, enabled=True):
        ps = self.rep_parameters() if enabled else []
        for p in ps:
            p.requires_grad = True
        try:
            yield
        finally:
            for p in ps:
                p.requires_grad = False
                p.grad = None

    def rep_forward(self, x):
        """Features (B, C, 34, 1) à la sortie des blocs rep. Préfixe gelé en
        no_grad ; les blocs rep gardent le graphe si rep_grad est actif."""
        t = self.net.trunk
        x = x.unsqueeze(-1) if x.dim() == 3 else x
        with torch.no_grad():
            h = t.relu(t.bn_in(t.input_conv(x)))
            for b in t.blocks[:self.first_rep]:
                h = b(h)
        for b in t.blocks[self.first_rep:self.first_trainable]:
            h = b(h)
        return h

    def rep_drift(self):
        """||theta_rep - theta_SL|| / ||theta_SL|| sur les blocs rep."""
        if not self.rep_blocks:
            return 0.0
        num = den = 0.0
        with torch.no_grad():
            for b, r in zip(
                    self.net.trunk.blocks[self.first_rep:self.first_trainable],
                    self.ref.trunk.blocks[self.first_rep:self.first_trainable]):
                for p, q in zip(b.parameters(), r.parameters()):
                    num += float(((p - q) ** 2).sum())
                    den += float((q ** 2).sum())
        return (num / max(den, 1e-12)) ** 0.5

    def eval(self):          # BN figée quoi qu'il arrive
        self.net.eval()
        self.ref.eval()

    # -- forwards --------------------------------------------------------- #
    @torch.no_grad()
    def prefix(self, x):
        """Partie gelée du tronc -> activations (B, C, 34, 1)."""
        t = self.net.trunk
        x = x.unsqueeze(-1) if x.dim() == 3 else x
        h = t.relu(t.bn_in(t.input_conv(x)))
        for b in t.blocks[:self.first_trainable]:
            h = b(h)
        return h

    def suffix(self, h):
        """Partie entraînable -> logits bruts (B, 34)."""
        t = self.net.trunk
        for b in t.blocks[self.first_trainable:]:
            h = b(h)
        return self.net.head(h)

    def logits(self, x):
        if self.first_trainable == 0 and self.train_blocks < 0:
            return self.net(x)                    # tronc entier entraînable
        return self.suffix(self.prefix(x))

    @torch.no_grad()
    def logits_nograd(self, x):
        return self.net(x)

    @torch.no_grad()
    def ref_logits(self, x):
        return self.ref(x)

    def log_probs(self, x, mask):
        """log pi(.|s) sur les actions légales (illégales ~ NEG)."""
        return F.log_softmax(masked_logits(self.logits(x), mask,
                                           self.temperature), dim=-1)

    # -- distance au SL --------------------------------------------------- #
    def weight_drift(self):
        """Norme relative ||theta - theta_SL|| / ||theta_SL|| (params
        entraînables) : indicateur direct de dérive en espace des poids.
        [RL3-calls] cumule le discard et les têtes d'appels."""
        num, den = 0.0, 0.0
        nets = [(self.net, self.ref)]
        if self.calls:
            nets += [(c['net'], c['ref']) for c in self.calls.values()]
        with torch.no_grad():
            for net, ref in nets:
                for (n, p), (_, q) in zip(net.named_parameters(),
                                          ref.named_parameters()):
                    if p.requires_grad:
                        num += float(((p - q) ** 2).sum())
                        den += float((q ** 2).sum())
        return (num / max(den, 1e-12)) ** 0.5

    # -- IO ---------------------------------------------------------------- #
    def state_dict(self):
        """Poids du discard SEUL (format historique : 'policy' des
        checkpoints, export, autoplayer — jamais de clés d'appels ici)."""
        return {k: v.detach().cpu().clone()
                for k, v in self.net.state_dict().items()}

    def full_state_dict(self):
        """state_dict() + les têtes d'appels (clés préfixées 'call_<h>.').
        Utilisé pour best.pt/latest.pt et le rollback du garde-fou."""
        sd = self.state_dict()
        if self.calls:
            for h, c in self.calls.items():
                for k, v in c['net'].state_dict().items():
                    sd[f'call_{h}.{k}'] = v.detach().cpu().clone()
        return sd

    def sync_state_dict(self):
        """Poids à diffuser aux workers : discard complet + la partie
        ENTRAÎNABLE des têtes d'appels. Le préfixe gelé et les stats BN
        (toujours en eval) ne changent jamais : inutile de les envoyer."""
        sd = self.state_dict()
        if self.calls:
            for h, c in self.calls.items():
                named = dict(c['net'].named_parameters())
                for k, v in c['net'].state_dict().items():
                    if k in named and named[k].requires_grad:
                        sd[f'call_{h}.{k}'] = v.detach().cpu().clone()
        return sd

    def load_state_dict(self, sd):
        """Charge un dict discard ('trunk.*'), un dict complet
        ('call_<h>.*' en plus) ou un dict de sync (appels entraînables
        seuls). strict=False : un checkpoint sans têtes d'appels se charge
        dans une policy qui en porte (elles restent au SL) et réciproquement."""
        disc, calls = {}, {}
        for k, v in sd.items():
            if k.startswith('call_'):
                h, _, rest = k[5:].partition('.')
                calls.setdefault(h, {})[rest] = v
            else:
                disc[k] = v
        self.net.load_state_dict(disc, strict=False)
        self.net.eval()
        if self.calls:
            for h, c in self.calls.items():
                if h in calls:
                    c['net'].load_state_dict(calls[h], strict=False)
                    c['net'].eval()

    def save(self, path, **extra):
        sd = self.state_dict()
        ck = {'policy': sd, 'model_state_dict': sd, 'head_type': 'discard',
              'config': {'channels': self.arch['channels'],
                         'n_blocks': self.arch['n_blocks'],
                         'in_channels': N_CHANNELS},
              'rl2': True}
        if self.calls:
            ck['call_nets'] = {h: {k: v.detach().cpu().clone()
                                   for k, v in c['net'].state_dict().items()}
                               for h, c in self.calls.items()}
            ck['rl3_calls'] = {h: {'arch': dict(c['arch']),
                                   'train_blocks': c['train_blocks'],
                                   'n_out': c['n_out']}
                               for h, c in self.calls.items()}
        ck.update(extra)
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save(ck, path)


def exact_kl(logp_p, logp_q):
    """KL(p || q) exact par état, sur les 34 actions (p, q = log-probs)."""
    p = logp_p.exp()
    return (p * (logp_p - logp_q)).sum(dim=-1)
