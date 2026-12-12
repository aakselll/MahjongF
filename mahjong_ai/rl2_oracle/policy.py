"""SL-initialized policy with training-only oracle input channels.

[plan C v6] --danger-channel : un 5e canal d'entree (apres les 4 plans
oracle) porte le DANGER par tuile : labels exacts `wt` a gamma=1,
prediction de la tete danger supervisée a gamma<1 (deployable). Voir
rl2_oracle/RECOMMANDATIONS.md §7."""
import copy
import os

import torch
import torch.nn.functional as F

from mahjong_ai.agents.suphx_cnn import (
    ORACLE_DIM, N_CHANNELS, adapt_in_channels, build_model,
)
from mahjong_ai.rl2.policy import load_state_any, masked_logits

ORACLE_INPUT_CHANNELS = N_CHANNELS + ORACLE_DIM
DANGER_DIM = 1
DANGER_INPUT_CHANNELS = ORACLE_INPUT_CHANNELS + DANGER_DIM   # 284
_INPUT_WEIGHT = 'trunk.input_conv.weight'


def _append_danger_block(weight, oracle_init='zero', oracle_scale=0.25):
    """Ajoute la colonne du canal danger (C, 1, 3, 1) a un poids deja
    elargi aux 4 plans oracle (283).

    zero  : demarre EXACTEMENT au SL (le canal est muet au pas 0).
    kaiming : sensibilite immediate au canal, que le PG renforce ou
              affaiblit des le 1er update (lecon [FIX ORACLE TAKEOFF] :
              une colonne a zero ne produit aucune contribution et attend
              que les pas PG bruites la fasse sortir de 0).
    """
    shape = list(weight.shape)
    shape[1] = DANGER_DIM
    if oracle_init == 'kaiming':
        block = torch.empty(shape, dtype=weight.dtype, device=weight.device)
        torch.nn.init.kaiming_normal_(block, nonlinearity='relu')
        block = block * float(oracle_scale)
    else:
        block = weight.new_zeros(shape)
    return torch.cat((weight, block), dim=1).contiguous()


def _checkpoint_state(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise SystemExit(f'checkpoint invalide : {path}')
    if 'model_state_dict' in checkpoint:
        state = dict(checkpoint['model_state_dict'])
    elif 'policy' in checkpoint:
        state = dict(checkpoint['policy'])
    else:
        raise SystemExit(
            f'checkpoint inconnu {path}: clés {list(checkpoint)}')
    return state, checkpoint


class OracleRLPolicy:
    """RL2 policy whose actor can consume the simulator's hidden-state planes.

    The SL-visible input weights remain frozen. Only the appended oracle
    columns (4 plans + 1 danger si danger_channel) of the first convolution
    are trainable in addition to the selected residual blocks and discard head.
    """

    def __init__(self, sl_path, device='cpu', train_blocks=3,
                 temperature=0.8, init_from=None, oracle_init='zero',
                 oracle_scale=0.25, danger_channel=False):
        if oracle_init not in ('zero', 'kaiming'):
            raise ValueError("oracle_init must be 'zero' or 'kaiming'")
        if train_blocks < -1:
            raise ValueError('train_blocks must be -1 or non-negative')

        sl_state, config, _ = load_state_any(sl_path, device)
        self.arch = {
            'channels': int(config.get('channels', 256)),
            'n_blocks': int(config.get('n_blocks', 16)),
        }
        self.device = device
        self.temperature = float(temperature)
        self.train_blocks = int(train_blocks)
        self.danger_channel = bool(danger_channel)
        self.in_channels = (DANGER_INPUT_CHANNELS if self.danger_channel
                            else ORACLE_INPUT_CHANNELS)

        self.net = build_model(
            'discard', in_channels=self.in_channels, **self.arch
        ).to(device)
        actor_state = dict(sl_state)
        actor_state[_INPUT_WEIGHT] = adapt_in_channels(
            actor_state[_INPUT_WEIGHT], ORACLE_INPUT_CHANNELS,
            oracle_init=oracle_init, oracle_scale=oracle_scale)
        if self.danger_channel:
            actor_state[_INPUT_WEIGHT] = _append_danger_block(
                actor_state[_INPUT_WEIGHT], oracle_init=oracle_init,
                oracle_scale=oracle_scale)
        self.net.load_state_dict(actor_state)

        ref_state = dict(sl_state)
        ref_state[_INPUT_WEIGHT] = adapt_in_channels(
            ref_state[_INPUT_WEIGHT], ORACLE_INPUT_CHANNELS,
            oracle_init='zero')
        if self.danger_channel:
            ref_state[_INPUT_WEIGHT] = _append_danger_block(
                ref_state[_INPUT_WEIGHT], oracle_init='zero')
        self.ref = build_model(
            'discard', in_channels=self.in_channels, **self.arch
        ).to(device)
        self.ref.load_state_dict(ref_state)
        self.ref.eval()
        for parameter in self.ref.parameters():
            parameter.requires_grad = False

        self.sl_net = build_model(
            'discard', in_channels=N_CHANNELS, **self.arch
        ).to(device)
        self.sl_net.load_state_dict(sl_state)
        self.sl_net.eval()
        for parameter in self.sl_net.parameters():
            parameter.requires_grad = False

        self.first_trainable = 0
        self._oracle_grad_hook = None
        self._set_trainable()
        self.net.eval()

        if init_from is not None:
            resume_state, resume_ckpt = _checkpoint_state(init_from, device)
            resume_weight = resume_state.get(_INPUT_WEIGHT)
            if resume_weight is None:
                raise SystemExit(
                    f"checkpoint de reprise sans {_INPUT_WEIGHT}: {init_from}")
            width = int(resume_weight.shape[1])
            if width == ORACLE_INPUT_CHANNELS + DANGER_DIM \
                    and not self.danger_channel:
                raise SystemExit(
                    'checkpoint avec canal danger : relancer AVEC '
                    '--danger-head (architecture 284 canaux)')
            if width not in (ORACLE_INPUT_CHANNELS,
                             ORACLE_INPUT_CHANNELS + DANGER_DIM):
                raise SystemExit(
                    f'largeur d entree inattendue ({width}) dans '
                    f'{init_from}')
            resume_state[_INPUT_WEIGHT] = adapt_in_channels(
                resume_weight, ORACLE_INPUT_CHANNELS, oracle_init='zero')
            if self.danger_channel \
                    and width == ORACLE_INPUT_CHANNELS:
                # reprise d'un checkpoint plans-seuls vers l'arch danger :
                # la colonne danger demarre muette (zero).
                resume_state[_INPUT_WEIGHT] = _append_danger_block(
                    resume_state[_INPUT_WEIGHT], oracle_init='zero')
            try:
                self.net.load_state_dict(resume_state)
            except RuntimeError as exc:
                raise SystemExit(
                    f'architecture du checkpoint incompatible avec le SL: '
                    f'{exc}') from exc
            if resume_ckpt.get('oracle_rl2') and (
                    int(resume_ckpt.get('oracle_channels', ORACLE_DIM))
                    != ORACLE_DIM):
                raise SystemExit(
                    'le checkpoint utilise un nombre de canaux oracle '
                    'différent')
            saved_danger = bool(resume_ckpt.get('danger_channel', False))
            if saved_danger and not self.danger_channel:
                raise SystemExit(
                    'checkpoint danger_channel=True : relancer AVEC '
                    '--danger-head')
            self.net.eval()

    def _set_trainable(self):
        n_blocks = len(self.net.trunk.blocks)
        count = n_blocks if self.train_blocks < 0 else min(
            self.train_blocks, n_blocks)
        self.first_trainable = n_blocks - count

        for parameter in self.net.parameters():
            parameter.requires_grad = False
        for block in self.net.trunk.blocks[self.first_trainable:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
        for parameter in self.net.head.parameters():
            parameter.requires_grad = True

        input_weight = self.net.trunk.input_conv.weight
        input_weight.requires_grad = True
        oracle_mask = torch.zeros_like(input_weight)
        oracle_mask[:, N_CHANNELS:] = 1
        self._oracle_grad_hook = input_weight.register_hook(
            lambda grad, mask=oracle_mask: grad * mask)

    def trainable_parameters(self):
        return [p for p in self.net.parameters() if p.requires_grad]

    def param_groups(self, lr, lr_oracle=None):
        """Groupes Adam : colonnes oracle (lr_oracle) vs reste entraînable.

        Les 4 colonnes oracle sont des parametres NEUFS qui doivent croitre
        de ~0 vers des poids utiles : un lr 50-300x superieur au reste est
        necessaire pour sortir de l'init en quelques centaines d'updates
        (a lr uniforme 3e-6, le deplacement Adam max est ~0.03/parametre :
        les colonnes restent a leur init, cf. probe_oracle [1]).

        lr_oracle=None : un seul groupe a `lr` (comportement historique).
        """
        weight = self.net.trunk.input_conv.weight
        trainable = self.trainable_parameters()
        rest = [p for p in trainable if p is not weight]
        if lr_oracle is None:
            return [{'params': rest + [weight], 'lr': float(lr)}]
        groups = [{'params': rest, 'lr': float(lr)}]
        if weight.requires_grad:
            groups.insert(
                0, {'params': [weight], 'lr': float(lr_oracle)})
        return groups

    def eval(self):
        self.net.eval()
        self.ref.eval()

    def log_probs(self, obs, mask):
        logits = self.net(obs)
        return F.log_softmax(
            masked_logits(logits, mask, self.temperature), dim=-1)

    def n_trainable(self):
        total = sum(p.numel() for p in self.trainable_parameters())
        input_weight = self.net.trunk.input_conv.weight
        return total - input_weight.numel() + input_weight[:, N_CHANNELS:].numel()

    def state_dict(self):
        return {key: value.detach().cpu().clone()
                for key, value in self.net.state_dict().items()}

    def load_state_dict(self, state):
        expected = self.net.state_dict()
        if state.get(_INPUT_WEIGHT).shape != expected[_INPUT_WEIGHT].shape:
            raise SystemExit(
                'poids incompatibles avec l architecture courante '
                f"({tuple(state.get(_INPUT_WEIGHT).shape)} vs "
                f"{tuple(expected[_INPUT_WEIGHT].shape)}) : verifier "
                '--danger-head')
        self.net.load_state_dict(state)
        self.net.eval()

    def weight_drift(self):
        numerator = denominator = 0.0
        reference_parameters = dict(self.ref.named_parameters())
        with torch.no_grad():
            for name, parameter in self.net.named_parameters():
                if not parameter.requires_grad:
                    continue
                reference = reference_parameters[name]
                if name == _INPUT_WEIGHT:
                    parameter = parameter[:, N_CHANNELS:]
                    reference = reference[:, N_CHANNELS:]
                numerator += float(((parameter - reference) ** 2).sum())
                denominator += float((reference ** 2).sum())
        return (numerator / max(denominator, 1e-12)) ** 0.5

    def save(self, path, step, **extra):
        state = self.state_dict()
        checkpoint = {
            'policy': state,
            'model_state_dict': state,
            'head_type': 'discard',
            'config': {
                **self.arch,
                'in_channels': self.in_channels,
            },
            'oracle_rl2': True,
            'oracle_channels': ORACLE_DIM,
            'danger_channel': self.danger_channel,
            'step': int(step),
        }
        checkpoint.update(extra)
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save(checkpoint, path)

    def export_visible(self, path, state=None, step=None):
        """Export the actor with oracle planes fixed to zero as a normal SL net."""
        visible_state = {
            key: value.detach().cpu().clone()
            for key, value in (state or self.state_dict()).items()
        }
        visible_state[_INPUT_WEIGHT] = visible_state[_INPUT_WEIGHT][
            :, :N_CHANNELS].contiguous()
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save({
            'model_state_dict': visible_state,
            'head_type': 'discard',
            'config': {**self.arch, 'in_channels': N_CHANNELS},
            'rl2_oracle_step': step,
        }, path)

    def export_plan_c(self, path, state=None, step=None, danger_head=None):
        """[v6.1] Artefact plan C DÉPLOYABLE : arch 284 intacte (4 plans +
        canal danger), flag danger_channel et chemin de la tête enregistrés.

        Contrairement à export_visible (SL pur 279, plans+danger tronqués),
        rien n'est retiré : à l'exécution, le 5e canal est composé à γ=0 par
        la tête danger sur le tronc SL (sniffer 284 : DANGER_HEAD_PATH ; le
        chemin stocké ici est la référence). Chargeable par tout lecteur qui
        respecte ck['config']['in_channels'] (sniffer v6.1, agents)."""
        final_state = {key: value.detach().cpu().clone()
                       for key, value in (state or self.state_dict()).items()}
        checkpoint = {
            'policy': final_state,
            'model_state_dict': dict(final_state),
            'head_type': 'discard',
            'config': {**self.arch, 'in_channels': self.in_channels},
            'oracle_rl2': True,
            'oracle_channels': ORACLE_DIM,
            'danger_channel': self.danger_channel,
            'danger_head': danger_head,
            'step': int(step) if step is not None else None,
            'export': 'plan_c',
        }
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save(checkpoint, path)
