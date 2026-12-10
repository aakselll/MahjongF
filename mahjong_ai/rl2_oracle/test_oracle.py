"""Focused tests for oracle-guided RL2 policy and collection behavior."""
import os
import tempfile
from collections import deque

import numpy as np
import torch

from mahjong_ai.agents.suphx_cnn import (
    N_CHANNELS, ORACLE_DIM, build_model,
)
from mahjong_ai.rl2.advantage import AdvantageEstimator
from mahjong_ai.rl2.dist import Hub, RemoteCollector
from mahjong_ai.rl2.evaluate import paired_eval
from mahjong_ai.rl2.policy import masked_logits
from mahjong_ai.rl2.priv import PRIV_DIM
from mahjong_ai.rl2.collector import ROUND_FEAT_DIM
from mahjong_ai.rl2.update import ppo_update
from mahjong_ai.rl2.worker import Runtime
from mahjong_ai.rl2_oracle.collector import (
    OracleCollector, compose_oracle_observation,
)
from mahjong_ai.rl2_oracle.policy import OracleRLPolicy
from mahjong_ai.rl2_oracle.train import oracle_gamma


def _make_sl(directory):
    torch.manual_seed(7)
    os.makedirs(directory, exist_ok=True)
    model = build_model(
        'discard', channels=16, n_blocks=4, in_channels=N_CHANNELS)
    path = os.path.join(directory, 'discard.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'head_type': 'discard',
        'config': {
            'channels': 16, 'n_blocks': 4, 'in_channels': N_CHANNELS,
        },
    }, path)
    return path, model.eval()


def test_param_groups_split_oracle_lr():
    with tempfile.TemporaryDirectory() as directory:
        sl_path, _ = _make_sl(directory)
        policy = OracleRLPolicy(
            sl_path, device='cpu', train_blocks=1, temperature=1.0)

        groups = policy.param_groups(3e-6, 3e-4)
        assert len(groups) == 2
        assert groups[0]['lr'] == 3e-4 and groups[1]['lr'] == 3e-6
        all_params = [p for g in groups for p in g['params']]
        weight = policy.net.trunk.input_conv.weight
        assert weight in groups[0]['params']
        assert all(p is not weight for p in groups[1]['params'])
        assert (sum(p.numel() for p in all_params)
                == sum(p.numel() for p in policy.trainable_parameters()))

        single = policy.param_groups(5e-6)
        assert len(single) == 1 and single[0]['lr'] == 5e-6
        assert (sum(p.numel() for p in single[0]['params'])
                == sum(p.numel() for p in policy.trainable_parameters()))


def test_zero_oracle_matches_sl_and_only_oracle_weights_move():
    with tempfile.TemporaryDirectory() as directory:
        sl_path, sl = _make_sl(directory)
        policy = OracleRLPolicy(
            sl_path, device='cpu', train_blocks=1, temperature=1.0)
        public = torch.randn(2, N_CHANNELS, 34)
        oracle_zeros = torch.zeros(2, ORACLE_DIM, 34)
        with torch.no_grad():
            expected = sl(public)
            actual = policy.net(torch.cat((public, oracle_zeros), dim=1))
        assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)

        policy.net.zero_grad(set_to_none=True)
        oracle = torch.randn(2, ORACLE_DIM, 34)
        output = policy.net(torch.cat((public, oracle), dim=1))
        output.square().mean().backward()
        grad = policy.net.trunk.input_conv.weight.grad
        assert torch.count_nonzero(grad[:, :N_CHANNELS]) == 0
        assert grad[:, N_CHANNELS:].abs().sum().item() > 0


def test_collector_masks_oracle_for_collection_and_eval():
    with tempfile.TemporaryDirectory() as directory:
        sl_path, _ = _make_sl(directory)
        policy = OracleRLPolicy(sl_path, device='cpu', train_blocks=1)
        collector = OracleCollector(
            policy, {}, n_envs=1, seed=9, reward_mode='score', device='cpu')
        public = np.zeros((N_CHANNELS, 34), dtype=np.float32)
        oracle = np.ones((ORACLE_DIM, 34), dtype=np.float32)
        mask = np.ones(34, dtype=np.float32)

        collector.set_oracle_gamma(1.0)
        training_request = {
            'obs': public.copy(), 'oracle': oracle.copy(), 'mask': mask,
            'seat': 0,
        }
        collector._decide(
            'learner', [training_request], sample=False,
            learner_net='policy', sample_opp=False, collect=True)
        assert np.array_equal(
            training_request['obs'][N_CHANNELS:], oracle)

        collector.set_eval_oracle_gamma(1.0)
        evaluation_request = {
            'obs': public.copy(), 'oracle': oracle.copy(), 'mask': mask,
            'seat': 0,
        }
        collector._decide(
            'learner', [evaluation_request], sample=False,
            learner_net='policy', sample_opp=False, collect=False)
        assert np.array_equal(
            evaluation_request['obs'][N_CHANNELS:], oracle)

        collector.set_eval_oracle_gamma(0.0)
        hidden_eval_request = {
            'obs': public.copy(), 'oracle': oracle.copy(), 'mask': mask,
            'seat': 0,
        }
        collector._decide(
            'learner', [hidden_eval_request], sample=False,
            learner_net='policy', sample_opp=False, collect=False)
        assert not hidden_eval_request['obs'][N_CHANNELS:].any()


def test_paired_eval_uses_oracle_only_for_candidate():
    class CollectorStub:
        def __init__(self):
            self.eval_gamma = 0.0
            self.calls = []

        def set_eval_oracle_gamma(self, gamma):
            self.eval_gamma = gamma

        def play(self, n_games, mode, learner_net, seeds, seats):
            self.calls.append((self.eval_gamma, learner_net))
            rank = 2 if learner_net == 'policy' else 3
            return [{
                'final_rank': [rank] * 4,
                'learners': [seat],
                'final_scores': [rank] * 4,
            } for seat in seats]

    collector = CollectorStub()
    result = paired_eval(
        collector, n_games=4, seed_base=30, oracle_gamma=1.0)
    assert collector.calls == [(1.0, 'policy'), (0.0, 'ref')]
    assert result['delta_rank'] == 1.0
    assert collector.eval_gamma == 0.0


def test_oracle_schedule_anneals_to_zero():
    assert oracle_gamma(1, 100, 0.30, 0.40) == 1.0
    assert oracle_gamma(30, 100, 0.30, 0.40) == 1.0
    assert 0.0 < oracle_gamma(50, 100, 0.30, 0.40) < 1.0
    assert oracle_gamma(71, 100, 0.30, 0.40) == 0.0


def test_visible_export_is_sl_shaped_and_oracle_free():
    with tempfile.TemporaryDirectory() as directory:
        sl_path, sl = _make_sl(directory)
        policy = OracleRLPolicy(
            sl_path, device='cpu', train_blocks=1, temperature=1.0)
        with torch.no_grad():
            policy.net.trunk.input_conv.weight[:, N_CHANNELS:].fill_(0.2)
        full_state = policy.state_dict()
        export_path = os.path.join(directory, 'export', 'discard.pt')
        policy.export_visible(export_path, full_state, step=12)

        exported = torch.load(
            export_path, map_location='cpu', weights_only=False)
        assert exported['config']['in_channels'] == N_CHANNELS
        assert exported['model_state_dict'][
            'trunk.input_conv.weight'].shape[1] == N_CHANNELS
        public = torch.randn(2, N_CHANNELS, 34)
        with torch.no_grad():
            logits_sl = sl(public)
            logits_export = build_model(
                'discard', channels=16, n_blocks=4,
                in_channels=N_CHANNELS)
            logits_export.load_state_dict(exported['model_state_dict'])
            logits_export.eval()
            logits_export = logits_export(public)
        assert torch.allclose(
            logits_export, logits_sl, atol=1e-6, rtol=1e-6)


def test_compose_oracle_observation_validates_and_masks():
    public = np.zeros((N_CHANNELS, 34), dtype=np.float32)
    oracle = np.ones((ORACLE_DIM, 34), dtype=np.float32)
    rng = np.random.RandomState(3)
    visible = compose_oracle_observation(public, oracle, 1.0, rng)
    hidden = compose_oracle_observation(public, oracle, 0.0, rng)
    assert visible.shape == (N_CHANNELS + ORACLE_DIM, 34)
    assert np.array_equal(visible[N_CHANNELS:], oracle)
    assert not hidden[N_CHANNELS:].any()
    try:
        compose_oracle_observation(public, oracle, 1.1, rng)
    except ValueError:
        pass
    else:
        raise AssertionError('gamma outside [0, 1] was accepted')


def test_remote_oracle_gamma_reaches_worker_tasks():
    hub = Hub.__new__(Hub)
    hub.oracle_gamma = 1.0
    hub.eval_q = deque()
    hub.requeue = deque()
    hub.train_inflight = {}
    hub.train_want = 1
    hub.train_buf = []
    hub.version = 0
    hub.max_staleness = 0
    hub.train_batch = 1
    hub.workers = {0: {'n_envs': 1}}
    hub.task_games = 1
    hub.min_task_games = 1
    hub._tid = 0
    hub.n_learner_seats = 1
    hub.inflight_task = {}
    hub.rng = np.random.RandomState(5)

    collector = RemoteCollector(hub)
    collector.set_oracle_gamma(0.35)
    task = Hub._next_task(hub, {'n_envs': 1})
    assert task['oracle_gamma'] == 0.35
    try:
        collector.set_oracle_gamma(1.1)
    except ValueError:
        pass
    else:
        raise AssertionError('invalid remote oracle gamma was accepted')

    class HubStub:
        task_games = 4
        workers = {0: {'n_envs': 1}}

        def n_workers(self):
            return 1

        def run_tasks(self, tasks):
            self.tasks = tasks
            return [[] for _ in tasks]

    eval_hub = HubStub()
    remote = RemoteCollector(eval_hub)
    remote.set_eval_oracle_gamma(0.75)
    remote.play(
        4, mode='eval', learner_net='policy',
        seeds=[1, 2, 3, 4], seats=[0, 1, 2, 3])
    assert eval_hub.tasks[0]['oracle_gamma'] == 0.75


def test_worker_runtime_applies_oracle_gamma_per_task():
    class CollectorStub:
        def __init__(self):
            self.gamma = None
            self.eval_gamma = None

        def set_oracle_gamma(self, gamma):
            self.gamma = gamma

        def set_eval_oracle_gamma(self, gamma):
            self.eval_gamma = gamma

        def play(self, *args, **kwargs):
            return []

    runtime = Runtime.__new__(Runtime)
    runtime.col = CollectorStub()
    runtime.run({
        'kind': 'train', 'seeds': [1], 'n_learner_seats': 1,
        'oracle_gamma': 0.4,
    })
    assert runtime.col.gamma == 0.4
    runtime.run({
        'kind': 'eval', 'seeds': [1], 'seats': [0],
        'learner_net': 'policy',
        'oracle_gamma': 1.0,
    })
    assert runtime.col.eval_gamma == 1.0


# ------------------------------------------------------------------ #
# [PLAN B] supervision dense anti deal-in
# ------------------------------------------------------------------ #
class _MockNet(torch.nn.Module):
    """Réseau jouet (B, C, 34) -> (B, 34), même contrat que le trunk SL."""

    def __init__(self, c):
        super().__init__()
        self.conv = torch.nn.Conv1d(c, 34, kernel_size=1)
        self.head = torch.nn.Linear(34, 34)

    def forward(self, x):
        return self.head(self.conv(x).mean(-1))


class _MockPolicy:
    """Le strict minimum requis par ppo_update/ref_logprobs."""

    def __init__(self):
        self.temperature = 0.8
        self.net = _MockNet(N_CHANNELS + ORACLE_DIM)
        self.ref = _MockNet(N_CHANNELS + ORACLE_DIM)
        for p in self.ref.parameters():
            p.requires_grad_(False)
        self.ref.eval()

    def eval(self):
        self.net.eval()

    def trainable_parameters(self):
        return [p for p in self.net.parameters() if p.requires_grad]

    def log_probs(self, obs, mask):
        lg = masked_logits(self.net(obs), mask, self.temperature)
        return torch.nn.functional.log_softmax(lg, dim=-1)


def _mock_batch(n=64, n_dealin=24, seed=0):
    """Batch synthétique : n_dealin états avec >=1 deal-in légal ET >=1
    tuile sûre légale (états supervisés par le plan B)."""
    rng = np.random.RandomState(seed)
    c = N_CHANNELS + ORACLE_DIM
    obs = (rng.randn(n, c, 34) * 0.05).astype(np.float16)
    mask = np.zeros((n, 34), np.float16)
    for i in range(n):
        mask[i, rng.choice(34, size=int(rng.randint(5, 14)),
                           replace=False)] = 1.0
    action = np.array([int(rng.choice(np.flatnonzero(mask[i])))
                       for i in range(n)], dtype=np.int64)
    n_leg = mask.sum(1, keepdims=True)
    logp_old = np.where(mask > 0.5,
                        -np.log(np.maximum(n_leg, 1.0)),
                        -1e4).astype(np.float32)
    wt = np.zeros((n, 34), np.uint8)
    valid = np.zeros(n, bool)
    for i in range(n_dealin):
        wt[i, np.flatnonzero(mask[i])[0]] = 1    # 1re légale = deal-in exact
        valid[i] = True
    return {
        'obs': obs, 'mask': mask, 'action': action,
        'logp_old_all': logp_old,
        'adv': (rng.randn(n) * 0.1).astype(np.float32),
        'aux': {'oh': np.zeros((n, 3, 34), np.uint8), 'wt': wt,
                'tp': np.zeros((n, 3), np.uint8), 'rk': np.zeros(n, np.int64),
                'valid': valid},
        'info': {'n': n},
    }


def test_ppo_update_dealin_supervision_runs_and_tracks():
    policy = _MockPolicy()
    optimizer = torch.optim.Adam(policy.net.parameters(), lr=1e-3)
    batch = _mock_batch()

    metrics = ppo_update(policy, optimizer, batch, 'cpu', epochs=1,
                         minibatch=32, target_kl=0, lambda_dealin=1.0)
    assert metrics['n_dealin'] == 24
    assert metrics['aux'] > 0.0
    assert 0.0 <= metrics['dirisk'] <= 1.0
    assert np.isfinite(metrics['aux']) and np.isfinite(metrics['dirisk'])

    # lambda_dealin=0 -> aucune supervision, aucune métrique deal-in
    optimizer.zero_grad()
    metrics0 = ppo_update(policy, optimizer, batch, 'cpu', epochs=1,
                          minibatch=32, target_kl=0, lambda_dealin=0.0)
    assert metrics0['aux'] == 0.0 and metrics0['dirisk'] == 0.0
    assert metrics0['n_dealin'] == 0

    # batch sans labels (collect_priv désactivé) -> silencieux, pas d'erreur
    batch_sans = dict(batch)
    batch_sans.pop('aux')
    metrics1 = ppo_update(policy, optimizer, batch_sans, 'cpu', epochs=1,
                          minibatch=32, target_kl=0, lambda_dealin=1.0)
    assert metrics1['aux'] == 0.0 and metrics1['n_dealin'] == 0


def test_ppo_update_dealin_supervision_reduces_expected_dealin():
    """Direction du gradient : la supervision CE vers pi|tuiles sûres doit
    faire BAISSER le taux de deal-in attendu sous la policy courante."""
    torch.manual_seed(11)
    policy = _MockPolicy()
    optimizer = torch.optim.Adam(policy.net.parameters(), lr=5e-3)
    batch = _mock_batch(n=128, n_dealin=96, seed=3)
    batch['adv'] = np.zeros_like(batch['adv'])   # PG muet : supervision seule

    first = ppo_update(policy, optimizer, batch, 'cpu', epochs=2,
                       minibatch=64, target_kl=0, beta_ref=0.0,
                       lambda_dealin=1.0)
    last = None
    for _ in range(4):
        last = ppo_update(policy, optimizer, batch, 'cpu', epochs=2,
                          minibatch=64, target_kl=0, beta_ref=0.0,
                          lambda_dealin=1.0)
    assert last['dirisk'] < first['dirisk'], (
        f"dirisk n'a pas baissé : {first['dirisk']:.4f} -> {last['dirisk']:.4f}")
    assert last['aux'] < first['aux']


def _mock_episode(n_trans=4):
    """Épisode synthétique conforme à advantage.build (labels aux inclus)."""
    trans = []
    for i in range(n_trans):
        wt = np.zeros(34, np.uint8)
        wt[i] = 1
        trans.append({
            'seat': 0, 'round': 0,
            'obs': np.zeros((N_CHANNELS + ORACLE_DIM, 34), np.float16),
            'mask': np.ones(34, np.float16),
            'action': 0,
            'logp_all': np.full(34, -np.log(34), np.float32),
            'danger': (0.0, 0.0),
            'priv': np.zeros(PRIV_DIM, np.float32),
            'aux': {'oh': np.zeros((3, 34), np.uint8), 'wt': wt,
                    'tp': np.zeros(3, np.uint8)},
        })
    return {'game_id': 0, 'seed': 0, 'learners': [0],
            'final_rank': {0: 1}, 'final_scores': [0.0, 0.0, 0.0, 0.0],
            'n_rounds': 1, 'outcomes': {}, 'transitions': trans,
            'round_rewards': {(0, 0): 1.0},
            'round_ctx': {(0, 0): np.zeros(ROUND_FEAT_DIM, np.float32)},
            'grp_ctx': {(0, 0): 0.0}, 'opps': {}}


def test_advantage_carries_dealin_labels_only_when_enabled():
    episode = _mock_episode()

    batch = AdvantageEstimator(collect_aux=True).build([episode])
    assert batch is not None and batch['aux'] is not None
    assert batch['aux']['wt'].shape == (4, 34)
    assert batch['aux']['wt'][0, 0] == 1
    assert bool(batch['aux']['valid'].all())

    plain = AdvantageEstimator().build([episode])
    assert plain is not None and plain['aux'] is None


if __name__ == '__main__':
    torch.set_num_threads(1)
    tests = [
        test_param_groups_split_oracle_lr,
        test_zero_oracle_matches_sl_and_only_oracle_weights_move,
        test_collector_masks_oracle_for_collection_and_eval,
        test_paired_eval_uses_oracle_only_for_candidate,
        test_oracle_schedule_anneals_to_zero,
        test_visible_export_is_sl_shaped_and_oracle_free,
        test_compose_oracle_observation_validates_and_masks,
        test_remote_oracle_gamma_reaches_worker_tasks,
        test_worker_runtime_applies_oracle_gamma_per_task,
        test_ppo_update_dealin_supervision_runs_and_tracks,
        test_ppo_update_dealin_supervision_reduces_expected_dealin,
        test_advantage_carries_dealin_labels_only_when_enabled,
    ]
    for test in tests:
        test()
        print(f'[OK] {test.__name__}')
    print('Tous les tests RL2-oracle passent.')
