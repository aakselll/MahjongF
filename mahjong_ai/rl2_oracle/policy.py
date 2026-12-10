"""SL-initialized policy with training-only oracle input channels."""
import copy
import os

import torch
import torch.nn.functional as F

from mahjong_ai.agents.suphx_cnn import (
    ORACLE_DIM, N_CHANNELS, adapt_in_channels, build_model,
)
from mahjong_ai.rl2.policy import load_state_any, masked_logits

ORACLE_INPUT_CHANNELS = N_CHANNELS + ORACLE_DIM
_INPUT_WEIGHT = 'trunk.input_conv.weight'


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

    The SL-visible input weights remain frozen. Only the four appended oracle
    columns of the first convolution are trainable in addition to the selected
    residual blocks and discard head.
    """

    def __init__(self, sl_path, device='cpu', train_blocks=3,
                 temperature=0.8, init_from=None, oracle_init='zero',
                 oracle_scale=0.25):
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

        self.net = build_model(
            'discard', in_channels=ORACLE_INPUT_CHANNELS, **self.arch
        ).to(device)
        actor_state = dict(sl_state)
        actor_state[_INPUT_WEIGHT] = adapt_in_channels(
            actor_state[_INPUT_WEIGHT], ORACLE_INPUT_CHANNELS,
            oracle_init=oracle_init, oracle_scale=oracle_scale)
        self.net.load_state_dict(actor_state)

        ref_state = dict(sl_state)
        ref_state[_INPUT_WEIGHT] = adapt_in_channels(
            ref_state[_INPUT_WEIGHT], ORACLE_INPUT_CHANNELS,
            oracle_init='zero')
        self.ref = build_model(
            'discard', in_channels=ORACLE_INPUT_CHANNELS, **self.arch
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
            resume_state[_INPUT_WEIGHT] = adapt_in_channels(
                resume_weight, ORACLE_INPUT_CHANNELS, oracle_init='zero')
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
                'in_channels': ORACLE_INPUT_CHANNELS,
            },
            'oracle_rl2': True,
            'oracle_channels': ORACLE_DIM,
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
