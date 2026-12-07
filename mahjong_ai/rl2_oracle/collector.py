"""RL2 collector adapter that masks simulator oracle input during training."""
import numpy as np

from mahjong_ai.agents.suphx_cnn import ORACLE_DIM, N_CHANNELS
from mahjong_ai.rl2.collector import Collector


def compose_oracle_observation(obs, oracle, gamma, rng):
    """Concatenate public and Bernoulli-masked oracle features."""
    public = np.asarray(obs, dtype=np.float32)
    hidden = np.asarray(oracle, dtype=np.float32)
    if public.shape != (N_CHANNELS, 34):
        raise ValueError(
            f'public observation shape {public.shape}, expected '
            f'({N_CHANNELS}, 34)')
    if hidden.shape != (ORACLE_DIM, 34):
        raise ValueError(
            f'oracle observation shape {hidden.shape}, expected '
            f'({ORACLE_DIM}, 34)')
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f'gamma must be in [0, 1], got {gamma}')

    if gamma == 0.0:
        masked = np.zeros_like(hidden)
    elif gamma == 1.0:
        masked = hidden
    else:
        mask = (rng.random_sample(hidden.shape) < gamma)
        masked = hidden * mask
    return np.concatenate((public, masked), axis=0)


class OracleCollector(Collector):
    """The learner sees oracle features only when collecting training data."""

    def __init__(self, policy, heads, grp=None, n_envs=8, seed=0,
                 reward_mode='grp', device='cpu'):
        super().__init__(policy, heads, grp=grp, n_envs=n_envs, seed=seed,
                         reward_mode=reward_mode, device=device)
        self.oracle_gamma = 1.0
        self.eval_oracle_gamma = 0.0
        self.oracle_rng = np.random.RandomState(seed + 81031)
        self.opp_net = policy.sl_net

    def set_oracle_gamma(self, gamma):
        gamma = float(gamma)
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f'gamma must be in [0, 1], got {gamma}')
        self.oracle_gamma = gamma

    def set_eval_oracle_gamma(self, gamma):
        gamma = float(gamma)
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f'gamma must be in [0, 1], got {gamma}')
        self.eval_oracle_gamma = gamma

    def _decide(self, key, reqs, sample, learner_net, sample_opp,
                collect=False):
        if key == 'learner':
            gamma = self.oracle_gamma if collect else self.eval_oracle_gamma
            for request in reqs:
                if 'oracle' not in request:
                    raise RuntimeError(
                        'simulator request missing oracle observation')
                request['obs'] = compose_oracle_observation(
                    request['obs'], request['oracle'], gamma,
                    self.oracle_rng)
        return super()._decide(
            key, reqs, sample, learner_net, sample_opp, collect=collect)
