"""Focused tests for oracle-guided RL2 policy and collection behavior."""
import os
import tempfile
from collections import deque

import numpy as np
import torch

from mahjong_ai.agents.suphx_cnn import (
    N_CHANNELS, ORACLE_DIM, build_model,
)
from mahjong_ai.rl2.dist import Hub, RemoteCollector
from mahjong_ai.rl2.evaluate import paired_eval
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
    ]
    for test in tests:
        test()
        print(f'[OK] {test.__name__}')
    print('Tous les tests RL2-oracle passent.')
