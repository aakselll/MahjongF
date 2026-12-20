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

        def play(self, n_games, mode, learner_net, seeds, seats, **kwargs):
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


# ------------------------------------------------------------------ #
# [v5 EVAL-MASK] défense parfaite en évaluation (mesure de la valeur)
# ------------------------------------------------------------------ #
def _mask_request(dealin_tiles, legal_tiles):
    """Requête learner pour _decide : masque légal + labels '_dealin'."""
    mask = np.zeros(34, dtype=np.float32)
    mask[list(legal_tiles)] = 1.0
    dealin = np.zeros(34, dtype=bool)
    dealin[list(dealin_tiles)] = True
    return {
        'obs': np.zeros((N_CHANNELS, 34), dtype=np.float32),
        'oracle': np.zeros((ORACLE_DIM, 34), dtype=np.float32),
        'mask': mask, 'seat': 0, '_dealin': dealin,
    }


def test_dealin_mask_forces_safe_discard_in_eval():
    with tempfile.TemporaryDirectory() as directory:
        sl_path, _ = _make_sl(directory)
        policy = OracleRLPolicy(sl_path, device='cpu', train_blocks=1,
                                temperature=1.0)
        collector = OracleCollector(
            policy, {}, n_envs=1, seed=5, reward_mode='score', device='cpu')
        collector.set_eval_oracle_gamma(0.0)

        # 1) deux tuiles légales deal-in + une sûre -> l'action est la sûre
        req = _mask_request(dealin_tiles=[0, 5], legal_tiles=[0, 5, 33])
        acts, _, _ = collector._decide(
            'learner', [req], sample=False, learner_net='policy',
            sample_opp=False, collect=False)
        assert int(acts[0]) == 33
        assert collector._mask_stats == {'decisions': 1, 'applied': 1}

        # 2) TOUTES les légales sont deal-in -> garde-fou : action inchangée
        req2 = _mask_request(dealin_tiles=[0, 5], legal_tiles=[0, 5])
        acts2, _, _ = collector._decide(
            'learner', [req2], sample=False, learner_net='policy',
            sample_opp=False, collect=False)
        x = torch.as_tensor(req2['obs']).unsqueeze(0).float()
        m = torch.as_tensor(req2['mask']).unsqueeze(0).float()
        with torch.no_grad():
            plain = masked_logits(policy.net(x), m, 1.0).argmax(-1).item()
        assert int(acts2[0]) == plain
        assert collector._mask_stats['applied'] == 1     # pas incrémenté

        # 3) le SL de référence n'est JAMAIS masqué, même avec '_dealin'
        req3 = _mask_request(dealin_tiles=[0, 5], legal_tiles=[0, 5, 33])
        acts3, _, _ = collector._decide(
            'learner', [req3], sample=False, learner_net='ref',
            sample_opp=False, collect=False)
        with torch.no_grad():
            ref_top = masked_logits(
                policy.ref(x), m, 1.0).argmax(-1).item()
        assert int(acts3[0]) == ref_top   # masque ignoré pour la référence
        assert collector._mask_stats['decisions'] == 2   # req3 ignoré


def test_paired_eval_passes_dealin_mask_to_candidate_only():
    class CollectorStub:
        def __init__(self):
            self.calls = []

        def set_eval_oracle_gamma(self, gamma):
            pass

        def play(self, n_games, mode, learner_net, seeds, seats,
                 **kwargs):
            self.calls.append(
                (learner_net, bool(kwargs.get('dealin_mask', False))))
            rank = 2 if learner_net == 'policy' else 3
            return [{
                'final_rank': [rank] * 4,
                'learners': [seat],
                'final_scores': [rank] * 4,
            } for seat in seats]

    collector = CollectorStub()
    paired_eval(collector, n_games=4, seed_base=30, oracle_gamma=1.0,
                dealin_mask=True)
    assert collector.calls == [('policy', True), ('ref', False)]


def test_paired_eval_cache_hit_keeps_identical():
    """[v5c] Cache partagé : identiques reste calculable au 2e appel
    (avant : identical=None -> crash du format :.3f dans train.py).
    Entrée héritée (rang seul) -> identiques=n/a sans crash."""

    class CollectorStub:
        def __init__(self):
            self.ref_plays = 0

        def set_eval_oracle_gamma(self, gamma):
            pass

        def play(self, n_games, mode, learner_net, seeds, seats, **kwargs):
            if learner_net == 'ref':
                self.ref_plays += 1
            rank = 1 if learner_net == 'policy' else 2
            return [{'final_rank': [rank] * 4,
                     'learners': [seat],
                     'final_scores': {'total': rank}} for seat in seats]

    stub = CollectorStub()
    cache = {}
    first = paired_eval(stub, n_games=4, seed_base=30, cache=cache)
    assert stub.ref_plays == 1
    assert first['identical'] is not None
    second = paired_eval(stub, n_games=4, seed_base=30, cache=cache)
    assert stub.ref_plays == 1            # SL rejoué une seule fois
    assert second['identical'] is not None
    # entrée héritée (v5, rang seul) : pas de crash, identiques indisponible
    legacy = {k: 2.0 for k in [(30, s) for s in range(4)]}
    third = paired_eval(stub, n_games=4, seed_base=30, cache=legacy)
    assert third['identical'] is None


def test_remote_eval_task_carries_dealin_mask():
    class HubStub:
        task_games = 4
        workers = {0: {'n_envs': 1}}

        def n_workers(self):
            return 1

        def run_tasks(self, tasks):
            self.tasks = tasks
            return [[] for _ in tasks]

    hub = HubStub()
    remote = RemoteCollector(hub)
    remote.set_eval_oracle_gamma(1.0)
    remote.play(4, mode='eval', learner_net='policy',
                seeds=[1, 2, 3, 4], seats=[0, 1, 2, 3], dealin_mask=True)
    assert hub.tasks[0]['dealin_mask'] is True
    assert hub.tasks[0]['oracle_gamma'] == 1.0

    hub2 = HubStub()
    RemoteCollector(hub2).play(
        4, mode='eval', learner_net='policy',
        seeds=[1, 2, 3, 4], seats=[0, 1, 2, 3])
    assert hub2.tasks[0]['dealin_mask'] is False


def test_remote_collector_aggregates_mask_stats():
    """[v5c] Les compteurs du masque remontés par les workers sont agrégés
    dans RemoteCollector._mask_stats -> masque=N/D affiché même distribué."""

    class HubStub:
        task_games = 4
        workers = {0: {'n_envs': 1}}

        def n_workers(self):
            return 1

        def run_tasks(self, tasks):
            out = []
            for t in tasks:
                for _seed in t['seeds']:
                    out.append({'final_rank': [1] * 4, 'learners': [0],
                                'final_scores': [1] * 4,
                                'mask_stats': {'decisions': 10,
                                               'applied': 3}})
            return [out]

    remote = RemoteCollector(HubStub())
    assert remote._mask_stats is None
    remote.play(4, mode='eval', learner_net='policy',
                seeds=[1, 2, 3, 4], seats=[0, 1, 2, 3], dealin_mask=True)
    assert remote._mask_stats == {'decisions': 40, 'applied': 12}
    remote.play(4, mode='eval', learner_net='policy',
                seeds=[1, 2, 3, 4], seats=[0, 1, 2, 3], dealin_mask=False)
    assert remote._mask_stats is None     # éval sans masque : pas de stats


def test_worker_runtime_passes_dealin_mask_to_collector():
    class CollectorStub:
        def __init__(self):
            self.eval_gamma = None
            self.play_kwargs = None

        def set_eval_oracle_gamma(self, gamma):
            self.eval_gamma = gamma

        def play(self, *args, **kwargs):
            self.play_kwargs = kwargs
            return []

    runtime = Runtime.__new__(Runtime)
    runtime.col = CollectorStub()
    runtime.run({
        'kind': 'eval', 'seeds': [1], 'seats': [0],
        'learner_net': 'policy', 'oracle_gamma': 1.0,
        'dealin_mask': True,
    })
    assert runtime.col.play_kwargs['dealin_mask'] is True


def test_worker_eval_result_carries_mask_stats():
    """[v5c] Le worker attache les compteurs du masque au 1er épisode."""

    class CollectorStub:
        _mask_stats = {'decisions': 7, 'applied': 2}

        def set_eval_oracle_gamma(self, gamma):
            pass

        def play(self, *args, **kwargs):
            return [{'game_id': 0, 'seed': 1, 'learners': [0],
                     'final_rank': [1, 2, 3, 4],
                     'final_scores': [1, 2, 3, 4],
                     'n_rounds': 1, 'outcomes': {}}]

    runtime = Runtime.__new__(Runtime)
    runtime.col = CollectorStub()
    out = runtime.run({'kind': 'eval', 'seeds': [1], 'seats': [0],
                       'learner_net': 'policy', 'oracle_gamma': 0.0,
                       'dealin_mask': True})
    assert out[0]['mask_stats'] == {'decisions': 7, 'applied': 2}
    # sans le flag : rien n'est attaché
    out2 = runtime.run({'kind': 'eval', 'seeds': [1], 'seats': [0],
                        'learner_net': 'ref', 'oracle_gamma': 0.0,
                        'dealin_mask': False})
    assert 'mask_stats' not in out2[0]


def test_remote_danger_mask_reaches_worker_tasks():
    """[v6.2b] plan D : le θ posé côté learner part dans les tâches d'éval
    candidate ; il ne fuit JAMAIS sur les bras ref (SL jamais masqué)."""

    class HubStub:
        task_games = 4
        workers = {0: {'n_envs': 1}}

        def n_workers(self):
            return 1

        def run_tasks(self, tasks):
            self.tasks = tasks
            return [[] for _ in tasks]

    remote = RemoteCollector(HubStub())
    remote.set_danger_mask(0.6)
    remote.play(4, mode='eval', learner_net='policy',
                seeds=[1, 2, 3, 4], seats=[0, 1, 2, 3])
    assert remote.hub.tasks[0]['danger_mask'] == 0.6
    remote.play(4, mode='eval', learner_net='ref',
                seeds=[1, 2, 3, 4], seats=[0, 1, 2, 3])
    assert remote.hub.tasks[0]['danger_mask'] == 0.0   # SL jamais masqué
    remote.set_danger_mask(0.0)
    remote.play(4, mode='eval', learner_net='policy',
                seeds=[1, 2, 3, 4], seats=[0, 1, 2, 3])
    assert remote.hub.tasks[0]['danger_mask'] == 0.0   # désarmé
    try:
        remote.set_danger_mask(1.2)
    except ValueError:
        pass
    else:
        raise AssertionError('invalid remote danger theta was accepted')


def test_worker_runtime_applies_danger_mask_per_task():
    """[v6.2b] le worker pose le θ par tâche sur son OracleCollector et
    remonte les compteurs du masque plan D au 1er épisode ; un collector
    sans set_danger_mask (run rl2 non-oracle) ne doit pas lever."""

    class CollectorStub:
        def __init__(self):
            self.mask_theta = None
            self._dmask_stats = {'decisions': 9, 'applied': 4}

        def set_eval_oracle_gamma(self, gamma):
            pass

        def set_danger_mask(self, theta):
            self.mask_theta = theta

        def play(self, *args, **kwargs):
            return [{'game_id': 0, 'seed': 1, 'learners': [0],
                     'final_rank': [1, 2, 3, 4],
                     'final_scores': [1, 2, 3, 4],
                     'n_rounds': 1, 'outcomes': {}}]

    class PlainStub:
        def set_eval_oracle_gamma(self, gamma):
            pass

        def play(self, *args, **kwargs):
            return []

    runtime = Runtime.__new__(Runtime)
    runtime.col = CollectorStub()
    out = runtime.run({'kind': 'eval', 'seeds': [1], 'seats': [0],
                       'learner_net': 'policy', 'oracle_gamma': 0.0,
                       'danger_mask': 0.5})
    assert runtime.col.mask_theta == 0.5
    assert out[0]['dmask_stats'] == {'decisions': 9, 'applied': 4}
    # θ=0 (tâche ref ou bras non armé) : posé mais rien remonté
    out2 = runtime.run({'kind': 'eval', 'seeds': [1], 'seats': [0],
                        'learner_net': 'ref', 'oracle_gamma': 0.0,
                        'danger_mask': 0.0})
    assert runtime.col.mask_theta == 0.0
    assert 'dmask_stats' not in out2[0]
    # collector de base (sans support plan D) : la tâche passe quand même
    runtime2 = Runtime.__new__(Runtime)
    runtime2.col = PlainStub()
    runtime2.run({'kind': 'eval', 'seeds': [1], 'seats': [0],
                  'learner_net': 'policy', 'oracle_gamma': 0.0,
                  'danger_mask': 0.5})


def test_remote_collector_aggregates_dmask_stats():
    """[v6.2b] les compteurs plan D remontés par les workers sont agrégés
    dans RemoteCollector._dmask_stats -> masque=N/D affiché même distribué."""

    class HubStub:
        task_games = 4
        workers = {0: {'n_envs': 1}}

        def n_workers(self):
            return 1

        def run_tasks(self, tasks):
            out = []
            for t in tasks:
                for _seed in t['seeds']:
                    out.append({'final_rank': [1] * 4, 'learners': [0],
                                'final_scores': [1] * 4,
                                'dmask_stats': {'decisions': 10,
                                                'applied': 2}})
            return [out]

    remote = RemoteCollector(HubStub())
    assert remote._dmask_stats is None
    remote.set_danger_mask(0.6)
    remote.play(4, mode='eval', learner_net='policy',
                seeds=[1, 2, 3, 4], seats=[0, 1, 2, 3])
    assert remote._dmask_stats == {'decisions': 40, 'applied': 8}
    remote.set_danger_mask(0.0)
    remote.play(4, mode='eval', learner_net='policy',
                seeds=[1, 2, 3, 4], seats=[0, 1, 2, 3])
    assert remote._dmask_stats is None     # θ=0 : pas de stats plan D


def test_dealin_mask_eval_play_runs_on_real_env():
    """Smoke e2e : 2 parties d'éval réelles avec masque — labels calculés,
    pas de crash, compteur alimenté ; le replay du SL ne compte rien."""
    with tempfile.TemporaryDirectory() as directory:
        sl_path, _ = _make_sl(directory)
        policy = OracleRLPolicy(sl_path, device='cpu', train_blocks=1)
        collector = OracleCollector(
            policy, {}, n_envs=2, seed=17, reward_mode='score',
            device='cpu')
        collector.set_eval_oracle_gamma(1.0)
        eps = collector.play(2, mode='eval', learner_net='policy',
                             seeds=[101, 102], seats=[0, 1],
                             dealin_mask=True)
        assert len(eps) == 2
        assert collector._mask_stats['decisions'] > 0
        assert collector._mask_stats['applied'] <= \
            collector._mask_stats['decisions']

        # [v5c] compteurs CUMULÉS sur l'appel : jouer plus augmente decisions
        d1 = collector._mask_stats['decisions']
        collector.play(2, mode='eval', learner_net='policy',
                       seeds=[103, 104], seats=[2, 3], dealin_mask=True)
        assert collector._mask_stats['decisions'] > d1

        before = dict(collector._mask_stats)
        eps_ref = collector.play(2, mode='eval', learner_net='ref',
                                 seeds=[101, 102], seats=[0, 1],
                                 dealin_mask=True)
        assert len(eps_ref) == 2
        assert collector._mask_stats == before   # ref jamais masquée


# ------------------------------------------------------------------ #
# [plan C v6] canal danger (5e canal d'entrée)
# ------------------------------------------------------------------ #
from mahjong_ai.rl2_oracle.collector import (          # noqa: E402
    DANGER_DIM, DangerPredictor, _DangerHead,
)
from mahjong_ai.rl2_oracle.policy import (             # noqa: E402
    DANGER_INPUT_CHANNELS, ORACLE_INPUT_CHANNELS,
)


def _make_danger_head(directory, channels=16, hidden=8):
    """Fait un danger_head.pt au format rl.train_danger_head (tête aléatoire
    : la plomberie est testée, pas la qualité de prédiction)."""
    os.makedirs(directory, exist_ok=True)
    head = _DangerHead(channels, hidden)
    path = os.path.join(directory, 'danger_head.pt')
    torch.save({
        'head': head.state_dict(),
        'config': {'channels': channels, 'n_blocks': 4, 'hidden': hidden,
                   'in_channels': N_CHANNELS, 'n_tiles': 34},
        'trunk_source': 'tiny-sl-test',
        'prior': 0.03, 'pos_weight': 32.0, 'epoch': 0,
        'metrics': {},
    }, path)
    return path


def test_policy_danger_channel_arch_and_resume_compat():
    with tempfile.TemporaryDirectory() as directory:
        sl_path, sl = _make_sl(directory)
        # init zero : démarrage EXACT au SL (canal muet au pas 0)
        policy = OracleRLPolicy(sl_path, device='cpu', train_blocks=1,
                                temperature=1.0, danger_channel=True)
        assert policy.in_channels == DANGER_INPUT_CHANNELS
        public = torch.randn(2, N_CHANNELS, 34)
        tail_zeros = torch.zeros(2, ORACLE_DIM + DANGER_DIM, 34)
        with torch.no_grad():
            expected = sl(public)
            actual = policy.net(torch.cat((public, tail_zeros), dim=1))
        assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)

        # init kaiming : contribution immédiate dès que le canal porte une
        # valeur (≠ SL), bloc public gelé ; init zero : muet quelle que soit
        # l'entrée (démarrage exact au SL même avec des plans non nuls)
        policy_k = OracleRLPolicy(sl_path, device='cpu', train_blocks=1,
                                  temperature=1.0, danger_channel=True,
                                  oracle_init='kaiming')
        w = policy_k.net.trunk.input_conv.weight
        assert w.shape[1] == DANGER_INPUT_CHANNELS
        assert float(w[:, N_CHANNELS + ORACLE_DIM:].std()) > 0.0
        tail_live = torch.ones(2, ORACLE_DIM + DANGER_DIM, 34)
        with torch.no_grad():
            diff = (policy_k.net(torch.cat((public, tail_live), dim=1))
                    - expected).abs().max()
            same = (policy.net(torch.cat((public, tail_live), dim=1))
                    - expected).abs().max()
        assert diff > 1e-6
        assert float(same) < 1e-6

        # ref : colonne danger toujours à zero (ancre KL muette sur danger)
        assert float(
            policy.ref.trunk.input_conv.weight[:, N_CHANNELS + ORACLE_DIM:]
            .abs().max()) == 0.0

        # save -> reprise danger arch (largeur 284 conservée)
        ck_path = os.path.join(directory, 'latest.pt')
        policy.save(ck_path, step=5)
        policy2 = OracleRLPolicy(sl_path, device='cpu', train_blocks=1,
                                 init_from=ck_path, danger_channel=True)
        assert policy2.in_channels == DANGER_INPUT_CHANNELS

        # reprise d'un checkpoint plans-seuls (283) vers arch danger :
        # migration autorisée, colonne danger muette
        policy_b = OracleRLPolicy(sl_path, device='cpu', train_blocks=1)
        ck_b = os.path.join(directory, 'planb.pt')
        policy_b.save(ck_b, step=1)
        policy3 = OracleRLPolicy(sl_path, device='cpu', train_blocks=1,
                                 init_from=ck_b, danger_channel=True)
        assert float(
            policy3.net.trunk.input_conv.weight[:, N_CHANNELS + ORACLE_DIM:]
            .abs().max()) == 0.0

        # checkpoint danger repris SANS --danger-head : refus propre
        try:
            OracleRLPolicy(sl_path, device='cpu', train_blocks=1,
                           init_from=ck_path)
        except SystemExit:
            pass
        else:
            raise AssertionError('checkpoint 284 accepté sans danger_channel')

        # export visible : découpe au-delà des plans (danger inclus)
        export_path = os.path.join(directory, 'export', 'discard.pt')
        policy.export_visible(export_path, policy.state_dict(), step=5)
        exported = torch.load(export_path, map_location='cpu',
                              weights_only=False)
        assert exported['config']['in_channels'] == N_CHANNELS


def test_compose_danger_channel_rows():
    public = np.zeros((N_CHANNELS, 34), dtype=np.float32)
    oracle = np.ones((ORACLE_DIM, 34), dtype=np.float32)
    wt = np.zeros(34, np.uint8)
    wt[[1, 7, 30]] = 1
    pred = np.full(34, 0.5, np.float32)
    pred[3] = 0.9
    rng = np.random.RandomState(0)

    # historique : sans danger_channel -> 283 canaux, aucun 5e canal
    plain = compose_oracle_observation(public, oracle, 1.0, rng)
    assert plain.shape == (ORACLE_INPUT_CHANNELS, 34)

    # gamma=1 : labels exacts
    x1 = compose_oracle_observation(public, oracle, 1.0, rng, wt=wt,
                                    pred=pred, danger_channel=True)
    assert x1.shape == (DANGER_INPUT_CHANNELS, 34)
    assert np.array_equal(x1[N_CHANNELS + ORACLE_DIM], wt.astype(np.float32))

    # gamma=0 : prédiction de la tête (déployable)
    x0 = compose_oracle_observation(public, oracle, 0.0, rng, wt=wt,
                                    pred=pred, danger_channel=True)
    assert np.allclose(x0[N_CHANNELS + ORACLE_DIM], pred)

    # gamma intermédiaire : mélange Bernoulli élément par élément
    # (l'ordre de tirage du compose : masque des plans d'abord, danger ensuite)
    rng5 = np.random.RandomState(4)
    xm = compose_oracle_observation(public, oracle, 0.5, rng5, wt=wt,
                                    pred=pred, danger_channel=True)
    row = xm[N_CHANNELS + ORACLE_DIM]
    expect_rng = np.random.RandomState(4)
    expect_rng.random_sample((ORACLE_DIM, 34))          # tirage des plans
    pick = expect_rng.random_sample(34) < 0.5
    assert np.array_equal(row, np.where(pick, wt, pred).astype(np.float32))

    # pas de wt ni de pred -> canal muet
    xz = compose_oracle_observation(public, oracle, 1.0, rng,
                                    danger_channel=True)
    assert not xz[N_CHANNELS + ORACLE_DIM:].any()


def test_collector_danger_channel_end_to_end():
    with tempfile.TemporaryDirectory() as directory:
        sl_path, _ = _make_sl(directory)
        head_path = _make_danger_head(directory)
        policy = OracleRLPolicy(sl_path, device='cpu', train_blocks=1,
                                temperature=1.0, danger_channel=True)
        predictor = DangerPredictor(head_path, policy.sl_net, device='cpu',
                                    expected_arch=policy.arch)
        collector = OracleCollector(
            policy, {}, n_envs=2, seed=23, reward_mode='score',
            device='cpu', danger_predictor=predictor)

        # déterminisme : avec le SL jouet les tenpais adverses sont rares ->
        # on force les labels wt à la source (même couture que le masque v5)
        # pour tester la plomberie canal danger sans dépendre du hasard.
        import mahjong_ai.rl2.collector as base_col
        orig_extract = base_col.extract_priv

        def _forced_extract(renv, seat, mask=None):
            priv, aux = orig_extract(renv, seat, mask)
            aux = dict(aux)
            aux['wt'] = aux['wt'].copy()
            aux['wt'][5] = 1
            aux['wt'][12] = 1
            return priv, aux

        base_col.extract_priv = _forced_extract
        try:
            # gamma=1 : canal danger = labels wt exacts (0/1), présents
            # (collecte train : les transitions portent l'obs composée)
            collector.set_oracle_gamma(1.0)
            eps1 = collector.play(4, 1, mode='train',
                                  seeds=[201, 202, 203, 204])
            obs1 = np.stack([t['obs'] for e in eps1
                             for t in e['transitions']])
            assert obs1.shape[1] == DANGER_INPUT_CHANNELS
            row1 = obs1[:, N_CHANNELS + ORACLE_DIM]
            assert set(np.unique(row1)).issubset({0.0, 1.0})
            assert row1[:, 5].min() == 1.0 and row1[:, 12].min() == 1.0

            # gamma=0 : canal danger = prédiction de la tête sur la partie
            # publique EXACTEMENT (condition déployable)
            collector.set_oracle_gamma(0.0)
            eps0 = collector.play(4, 1, mode='train',
                                  seeds=[301, 302, 303, 304])
            obs0 = np.stack([t['obs'] for e in eps0
                             for t in e['transitions']])
            row0 = obs0[:, N_CHANNELS + ORACLE_DIM]
            expected0 = predictor.probs(
                obs0[:, :N_CHANNELS]).cpu().numpy()
            # les transitions sont stockées en float16 -> tolérance large
            assert np.allclose(row0, expected0, atol=2e-3, rtol=1e-2)
            assert row0.min() >= 0.0 and row0.max() <= 1.0

            # éval appariée gamma=1 avec masque : les deux machineries
            # cohabitent (le masque voit les deal-in forcés)
            collector.set_eval_oracle_gamma(1.0)
            r = paired_eval(collector, 4, seed_base=7777, cache={},
                            oracle_gamma=1.0, dealin_mask=True)
            assert np.isfinite(r['delta_rank'])
            assert collector._mask_stats['decisions'] > 0
        finally:
            base_col.extract_priv = orig_extract


def test_deployment_batch_accepts_danger_width():
    from mahjong_ai.rl2_oracle.train import _deployment_batch

    class _WidthPolicy:
        in_channels = DANGER_INPUT_CHANNELS

    batch = {
        'obs': np.random.randn(3, DANGER_INPUT_CHANNELS, 34)
               .astype(np.float32),
        'mask': np.ones((3, 34), np.float32),
    }
    out = _deployment_batch(_WidthPolicy(), batch)
    assert not out['obs'][:, N_CHANNELS:].any()
    bad = {'obs': np.zeros((3, ORACLE_INPUT_CHANNELS, 34), np.float32),
           'mask': batch['mask']}
    try:
        _deployment_batch(_WidthPolicy(), bad)
    except ValueError:
        pass
    else:
        raise AssertionError('mauvaise largeur acceptée par _deployment_batch')


def test_probe_danger_sensitivity_runs():
    from mahjong_ai.probe_oracle import danger_sensitivity

    class _StubPredictor:
        def probs(self, obs):
            arr = np.asarray(obs)
            n = arr.shape[0] if arr.ndim == 3 else 1
            return torch.full((n, 34), 0.3)

    with tempfile.TemporaryDirectory() as directory:
        sl_path, _ = _make_sl(directory)
        head_path = _make_danger_head(directory)
        policy = OracleRLPolicy(sl_path, device='cpu', train_blocks=1,
                                temperature=1.0, danger_channel=True)
        predictor = DangerPredictor(head_path, policy.sl_net, device='cpu')
        collector = OracleCollector(
            policy, {}, n_envs=2, seed=31, reward_mode='score',
            device='cpu', danger_predictor=predictor)
        collector.set_oracle_gamma(1.0)

        # labels wt forcés (SL jouet : tenpais adverses trop rares)
        import mahjong_ai.rl2.collector as base_col
        orig_extract = base_col.extract_priv

        def _forced_extract(renv, seat, mask=None):
            priv, aux = orig_extract(renv, seat, mask)
            aux = dict(aux)
            aux['wt'] = aux['wt'].copy()
            aux['wt'][9] = 1
            return priv, aux

        base_col.extract_priv = _forced_extract
        try:
            eps = collector.play(2, 1, mode='train')
        finally:
            base_col.extract_priv = orig_extract
        trans = [t for e in eps for t in e['transitions']]
        obs = np.stack([t['obs'] for t in trans]).astype(np.float32)
        mask = np.stack([t['mask'] for t in trans]).astype(np.float32)
        ds = danger_sensitivity(policy, _StubPredictor(), obs, mask, 'cpu')
        assert ds['wt_present']
        assert 0.0 <= ds['acc_wt_zero'] <= 1.0
        assert 0.0 <= ds['acc_wt_pred'] <= 1.0
        assert np.isfinite(ds['kl_wt_zero']) and np.isfinite(ds['kl_wt_pred'])


def test_danger_blend_math_stats_and_noops():
    """[v6.1 plan C-bis] blend décode : math des quasi-égalités, stats,
    no-op désarmé / ref / sans prédictions."""
    with tempfile.TemporaryDirectory() as directory:
        sl_path, _ = _make_sl(directory)
        policy = OracleRLPolicy(sl_path, device='cpu', train_blocks=1,
                                temperature=1.0)
        collector = OracleCollector(policy, {}, n_envs=2, seed=41,
                                    reward_mode='score', device='cpu')

        lg = torch.full((3, 34), -5.0)
        lg[0, 4] = 3.0                       # top1 = tuile 4 DANGEREUSE
        lg[0, 6] = 2.0                       # quasi-égalité sûre (|Δ| = 1 <= τ)
        lg[0, 20] = 1.0                      # hors quasi-égalité
        lg[1, 2] = 1.0
        lg[2, 9] = 1.0
        m = torch.ones(3, 34)
        m[0, 7] = 0.0                        # tuile illégale
        p = np.zeros((3, 34), dtype=np.float32)
        p[0, 4] = 1.0                        # p(deal-in) max sur la tuile 0
        reqs = [{'_blend_p': p[i]} for i in range(3)]

        # sans tête chargée : armer le blend est refusé
        try:
            collector.set_danger_blend(4.0, 2.0)
        except ValueError:
            pass
        else:
            raise AssertionError('blend armé sans predictor')

        # désarmé : no-op intégral
        out = collector._apply_danger_blend(lg, reqs, m, 'policy')
        assert out is lg
        assert collector._blend_stats == {'decisions': 0, 'swaps': 0}

        # armé : la tuile dangereuse est démotée au profit de la
        # quasi-égalité sûre ; stats comptées ; illégales jamais choisies
        collector._blend_lam, collector._blend_tau = 50.0, 2.0
        collector._blend_stats = {'decisions': 0, 'swaps': 0}
        try:
            out = collector._apply_danger_blend(lg.clone(), reqs, m, 'policy')
            assert lg.argmax(-1)[0] == 4              # la dangereuse gagnait
            a = out.argmax(-1)
            assert a[0] == 6                          # -> la sûre
            assert bool(m[0, a[0]] > 0.5)
            assert a[1] == 2 and a[2] == 9            # p=0 : inchangé
            assert collector._blend_stats['decisions'] == 3
            assert collector._blend_stats['swaps'] >= 1
        finally:
            collector._blend_lam, collector._blend_tau = 0.0, 0.0

        # SL de référence : jamais blendé
        collector._blend_lam, collector._blend_tau = 50.0, 2.0
        try:
            out = collector._apply_danger_blend(lg, reqs, m, 'ref')
            assert out is lg
        finally:
            collector._blend_lam, collector._blend_tau = 0.0, 0.0

        # batch sans '_blend_p' : no-op
        collector._blend_lam, collector._blend_tau = 4.0, 2.0
        try:
            out = collector._apply_danger_blend(lg, [{}, {}], m, 'policy')
            assert out is lg
        finally:
            collector._blend_lam, collector._blend_tau = 0.0, 0.0


def test_danger_blend_zero_probs_bit_identical_eval():
    """[v6.1] p_danger = 0 partout -> parties d'éval BIT-IDENTIQUES au
    hors-blend (contrôle de non-régression du chemin décode)."""
    with tempfile.TemporaryDirectory() as directory:
        sl_path, _ = _make_sl(directory)
        head_path = _make_danger_head(directory)
        policy = OracleRLPolicy(sl_path, device='cpu', train_blocks=1,
                                temperature=1.0)
        predictor = DangerPredictor(head_path, policy.sl_net, device='cpu')
        collector = OracleCollector(policy, {}, n_envs=2, seed=43,
                                    reward_mode='score', device='cpu',
                                    danger_predictor=predictor)
        seeds = [11, 12, 13, 14]
        eps_base = collector.play(4, 1, mode='eval', seeds=seeds)

        class _ZeroProbs:
            def probs(self, obs):
                arr = np.asarray(obs)
                n = arr.shape[0] if arr.ndim == 3 else 1
                return torch.zeros(n, 34)

        collector.set_danger_blend(4.0, 2.0)
        collector.danger_predictor = _ZeroProbs()
        try:
            eps_blend = collector.play(4, 1, mode='eval', seeds=seeds)
            armed = dict(collector._blend_stats)
        finally:
            collector.danger_predictor = predictor
            collector.set_danger_blend(0.0)
        assert armed['decisions'] > 0
        assert armed['swaps'] == 0                # p=0 -> aucun swap
        assert ([e['final_rank'] for e in eps_base]
                == [e['final_rank'] for e in eps_blend])
        # désarmé : stats remises à zéro
        assert collector._blend_stats == {'decisions': 0, 'swaps': 0}


def test_train_cbis_cli_gates():
    """[v6.1] portes CLI du plan C-bis et parsing de --danger-blend."""
    from mahjong_ai.rl2_oracle.train import (
        _parse_blend_lams, build_parser, train,
    )
    assert _parse_blend_lams('1, 2,4') == [1.0, 2.0, 4.0]
    for bad in ('0', '2,-1', 'abc', ''):
        try:
            _parse_blend_lams(bad)
        except SystemExit:
            pass
        else:
            raise AssertionError(f'--danger-blend {bad!r} accepté')

    def _args(tmp, extra):
        parser = build_parser()
        argv = ['--sl-discard', 'x.pt', '--sl-frozen', 'd',
                '--output-dir', os.path.join(tmp, 'out')] + extra
        return parser.parse_args(argv)

    cases = [
        (['--cbis-head', 'h.pt', '--danger-head', 'd.pt',
          '--danger-blend', '2', '--eval-only'], 'exclusifs'),
        (['--cbis-head', 'h.pt', '--danger-blend', '2'], 'eval-only'),
        (['--cbis-head', 'h.pt', '--eval-only'], '--danger-blend'),
        (['--final-export-c', 'c.pt'], '--danger-head'),
    ]
    with tempfile.TemporaryDirectory() as directory:
        for extra, needle in cases:
            try:
                train(_args(directory, extra))
            except SystemExit as exc:
                assert needle in str(exc), (extra, str(exc))
            else:
                raise AssertionError(f'porte CLI non appliquée : {extra}')


# ------------------------------------------------------------------ #
# [plan D v6.2] masque dur décode par prédictions de la tête
# ------------------------------------------------------------------ #
class _FixedProbs:
    """Prédicteur factice : renvoie une ligne (34,) fixe pour tout lot."""

    def __init__(self, probs):
        self.row = np.asarray(probs, dtype=np.float32)

    def probs(self, obs):
        arr = np.asarray(obs)
        n = arr.shape[0] if arr.ndim == 3 else 1
        return torch.as_tensor(np.broadcast_to(self.row, (n, 34)).copy())


def _dmask_request(legal_tiles):
    """Requête learner pour _decide : masque légal seul (le p_tête vient
    du prédicteur factice branché sur le collector)."""
    mask = np.zeros(34, dtype=np.float32)
    mask[list(legal_tiles)] = 1.0
    return {
        'obs': np.zeros((N_CHANNELS, 34), dtype=np.float32),
        'oracle': np.zeros((ORACLE_DIM, 34), dtype=np.float32),
        'mask': mask, 'seat': 0,
    }


def test_danger_mask_forces_safe_discard_from_head_preds():
    """[plan D] p_tête > seuil interdite si une légale reste sous le
    seuil ; garde-fou : toutes légales au-dessus -> inchangé ; la référence
    n'est jamais masquée."""
    with tempfile.TemporaryDirectory() as directory:
        sl_path, _ = _make_sl(directory)
        policy = OracleRLPolicy(sl_path, device='cpu', train_blocks=1,
                                temperature=1.0)
        collector = OracleCollector(
            policy, {}, n_envs=1, seed=5, reward_mode='score', device='cpu')
        collector.set_eval_oracle_gamma(0.0)

        p_row = np.full(34, 0.1, dtype=np.float32)
        p_row[0] = p_row[5] = 0.9          # 0 et 5 risquées, le reste sûr
        collector.danger_predictor = _FixedProbs(p_row)
        collector.set_danger_mask(0.6)

        # 1) légales {0,5,33} : 0 et 5 interdites -> action forcée sur 33
        req = _dmask_request([0, 5, 33])
        acts, _, _ = collector._decide(
            'learner', [req], sample=False, learner_net='policy',
            sample_opp=False, collect=False)
        assert int(acts[0]) == 33
        assert collector._dmask_stats == {'decisions': 1, 'applied': 1}

        # 2) toutes les légales dépassent le seuil -> garde-fou : inchangé
        req2 = _dmask_request([0, 5])
        acts2, _, _ = collector._decide(
            'learner', [req2], sample=False, learner_net='policy',
            sample_opp=False, collect=False)
        x = torch.as_tensor(req2['obs']).unsqueeze(0).float()
        m = torch.as_tensor(req2['mask']).unsqueeze(0).float()
        with torch.no_grad():
            plain = masked_logits(policy.net(x), m, 1.0).argmax(-1).item()
        assert int(acts2[0]) == plain
        assert collector._dmask_stats['applied'] == 1     # pas incrémenté

        # 3) le SL de référence n'est JAMAIS masqué
        req3 = _dmask_request([0, 5, 33])
        acts3, _, _ = collector._decide(
            'learner', [req3], sample=False, learner_net='ref',
            sample_opp=False, collect=False)
        with torch.no_grad():
            ref_top = masked_logits(
                policy.ref(x), m, 1.0).argmax(-1).item()
        assert int(acts3[0]) == ref_top
        assert collector._dmask_stats['decisions'] == 2   # req3 ignoré


def test_danger_mask_zero_probs_bit_identical_eval():
    """[v6.2] p_tête = 0 partout -> parties d'éval BIT-IDENTIQUES au
    hors-masque (contrôle de non-régression du chemin décode)."""
    with tempfile.TemporaryDirectory() as directory:
        sl_path, _ = _make_sl(directory)
        head_path = _make_danger_head(directory)
        policy = OracleRLPolicy(sl_path, device='cpu', train_blocks=1,
                                temperature=1.0)
        predictor = DangerPredictor(head_path, policy.sl_net, device='cpu')
        collector = OracleCollector(policy, {}, n_envs=2, seed=44,
                                    reward_mode='score', device='cpu',
                                    danger_predictor=predictor)
        seeds = [21, 22, 23, 24]
        eps_base = collector.play(4, 1, mode='eval', seeds=seeds)

        class _ZeroProbs:
            def probs(self, obs):
                arr = np.asarray(obs)
                n = arr.shape[0] if arr.ndim == 3 else 1
                return torch.zeros(n, 34)

        collector.set_danger_mask(0.5)
        collector.danger_predictor = _ZeroProbs()
        try:
            eps_mask = collector.play(4, 1, mode='eval', seeds=seeds)
            armed = dict(collector._dmask_stats)
        finally:
            collector.danger_predictor = predictor
            collector.set_danger_mask(0.0)
        assert armed['decisions'] > 0
        assert armed['applied'] == 0               # p=0 -> rien interdit
        assert ([e['final_rank'] for e in eps_base]
                == [e['final_rank'] for e in eps_mask])
        assert collector._dmask_stats == {'decisions': 0, 'applied': 0}


def test_train_dmask_cli_gates():
    """[v6.2] portes CLI du plan D et parsing de --danger-mask."""
    from mahjong_ai.rl2_oracle.train import (
        _parse_mask_thetas, build_parser, train,
    )
    assert _parse_mask_thetas('0.5, 0.6,0.7') == [0.5, 0.6, 0.7]
    for bad in ('0', '1', '1.2', '-0.1', 'abc', ''):
        try:
            _parse_mask_thetas(bad)
        except SystemExit:
            pass
        else:
            raise AssertionError(f'--danger-mask {bad!r} accepté')

    def _args(tmp, extra):
        parser = build_parser()
        argv = ['--sl-discard', 'x.pt', '--sl-frozen', 'd',
                '--output-dir', os.path.join(tmp, 'out')] + extra
        return parser.parse_args(argv)

    cases = [
        (['--danger-mask', '0.6', '--cbis-head', 'h.pt', '--danger-blend',
          '2', '--eval-only'], 'exclusifs'),
        (['--danger-mask', '0.6', '--danger-head', 'd.pt'], 'eval-only'),
        (['--danger-mask', '0.6', '--eval-only'], '--danger-head'),
    ]
    with tempfile.TemporaryDirectory() as directory:
        for extra, needle in cases:
            try:
                train(_args(directory, extra))
            except SystemExit as exc:
                assert needle in str(exc), (extra, str(exc))
            else:
                raise AssertionError(f'porte CLI non appliquée : {extra}')


def test_export_plan_c_round_trip():
    """[v6.1] artefact plan C : arch 284 intacte, flags et tête enregistrés,
    rechargement direct sans adapt."""
    from mahjong_ai.agents.suphx_cnn import build_model as _bm
    with tempfile.TemporaryDirectory() as directory:
        sl_path, _ = _make_sl(directory)
        policy = OracleRLPolicy(sl_path, device='cpu', train_blocks=1,
                                temperature=1.0, danger_channel=True)
        path = os.path.join(directory, 'deploy', 'discard_c.pt')
        policy.export_plan_c(path, step=42,
                             danger_head=os.path.join(
                                 'checkpoints', 'danger_head_unified',
                                 'danger_head.pt'))
        ck = torch.load(path, map_location='cpu', weights_only=False)
        assert ck['danger_channel'] is True
        assert ck['export'] == 'plan_c'
        assert ck['config']['in_channels'] == DANGER_INPUT_CHANNELS
        assert ck['step'] == 42
        assert ck['danger_head'].endswith('danger_head.pt')
        net = _bm('discard', in_channels=DANGER_INPUT_CHANNELS,
                  channels=16, n_blocks=4)
        net.load_state_dict(ck['policy'])
        assert net.trunk.input_conv.weight.shape[1] == DANGER_INPUT_CHANNELS


def test_sniffer_284_load_and_trunk_shim_equivalence():
    """[v6.1] chemin sniffer : ckpt 284 chargé SANS adapt (l'erreur
    283-vs-284), composition +5 canaux, et shim tronc == tronc SL."""
    from mahjong_ai.agents.suphx_cnn import (
        IN_CHANNELS_ORACLE, build_model as _bm,
    )
    from mahjong_ai.rl2_oracle.collector import TrunkZeroPad
    with tempfile.TemporaryDirectory() as directory:
        sl_path, sl_model = _make_sl(directory)
        head_path = _make_danger_head(directory)
        policy = OracleRLPolicy(sl_path, device='cpu', train_blocks=1,
                                temperature=1.0, danger_channel=True)

        # détection sniffer (cfg in_channels OU largeur du poids)
        state = policy.state_dict()
        input_weight = state.get('trunk.input_conv.weight')
        cfg_in = DANGER_INPUT_CHANNELS
        ck_width = int(input_weight.shape[1])
        in_channels = IN_CHANNELS_ORACLE
        if IN_CHANNELS_ORACLE + 1 in (cfg_in, ck_width):
            in_channels = IN_CHANNELS_ORACLE + 1
        assert in_channels == DANGER_INPUT_CHANNELS
        model = _bm('discard', use_oracle=True, channels=16, n_blocks=4,
                    in_channels=in_channels)
        my_state = model.state_dict()
        for key, value in state.items():
            if key in my_state:
                assert my_state[key].shape == value.shape, key
                my_state[key].copy_(value)
        model.load_state_dict(my_state)
        model.eval()

        # composition run_all_heads : 279 + 4 plans zéros + 1 canal danger
        obs = np.random.randn(N_CHANNELS, 34).astype(np.float32)
        p = DangerPredictor(head_path, policy.sl_net,
                            device='cpu').probs(obs).cpu().numpy()
        extra = np.concatenate(
            [np.zeros((ORACLE_DIM, 34), np.float32),
             p[0].reshape(1, 34).astype(np.float32)], axis=0)
        obs284 = np.concatenate([obs, extra], axis=0)
        with torch.no_grad():
            logits = model(
                torch.as_tensor(obs284, dtype=torch.float32).unsqueeze(0))
        assert torch.isfinite(logits).all()

        # shim : features du tronc 284 (pad 5 zéros) == features du tronc SL
        torch.manual_seed(0)
        x = torch.randn(3, N_CHANNELS, 34, 1)
        with torch.no_grad():
            f_sl = sl_model.trunk(x)
            f_pad = TrunkZeroPad(policy.net, ORACLE_DIM + 1).trunk(x)
        assert torch.allclose(f_sl, f_pad, atol=1e-5)
        p_sl = DangerPredictor(head_path, policy.sl_net,
                               device='cpu').probs(x[:, :, :, 0].numpy())
        p_pad = DangerPredictor(
            head_path, TrunkZeroPad(policy.net, ORACLE_DIM + 1),
            device='cpu').probs(x[:, :, :, 0].numpy())
        assert torch.allclose(p_sl, p_pad, atol=1e-6)


def test_probe_kaiming_expectations_per_block():
    """[v6.1] attentes kaiming PAR BLOC de la sonde [1] : plans fan_in=12
    (0.1021), danger fan_in=3 (0.2041) — l'ancienne attente unique
    (fan_in=n_extra*3 ~ 0.0913) était fausse pour les deux blocs."""
    from mahjong_ai.probe_oracle import weight_report
    with tempfile.TemporaryDirectory() as directory:
        sl_path, _ = _make_sl(directory)
        torch.manual_seed(5)
        policy = OracleRLPolicy(sl_path, device='cpu', train_blocks=1,
                                temperature=1.0, danger_channel=True,
                                oracle_init='kaiming')
        wr = weight_report(policy)
        exp_plans = 0.25 * (2.0 / (ORACLE_DIM * 3)) ** 0.5    # ~0.1021
        exp_danger = 0.25 * (2.0 / 3) ** 0.5                  # ~0.2041
        assert abs(wr['plans_kaiming_std'] - exp_plans) < 1e-9
        assert abs(wr['danger_kaiming_std'] - exp_danger) < 1e-9
        assert abs(wr['danger_kaiming_std'] - 0.0913) > 0.05
        assert abs(wr['danger_std'] - exp_danger) < 0.08
        assert abs(wr['plans_std'] - exp_plans) < 0.03
        # init zero : std ~0 (canal muet au départ), attente inchangée
        policy0 = OracleRLPolicy(sl_path, device='cpu', train_blocks=1,
                                 temperature=1.0, danger_channel=True)
        wr0 = weight_report(policy0)
        assert wr0['danger_std'] < 1e-6
        assert wr0['danger_kaiming_std'] == wr['danger_kaiming_std']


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
        test_dealin_mask_forces_safe_discard_in_eval,
        test_paired_eval_passes_dealin_mask_to_candidate_only,
        test_paired_eval_cache_hit_keeps_identical,
        test_remote_eval_task_carries_dealin_mask,
        test_remote_collector_aggregates_mask_stats,
        test_worker_runtime_passes_dealin_mask_to_collector,
        test_worker_eval_result_carries_mask_stats,
        test_dealin_mask_eval_play_runs_on_real_env,
        test_policy_danger_channel_arch_and_resume_compat,
        test_compose_danger_channel_rows,
        test_collector_danger_channel_end_to_end,
        test_deployment_batch_accepts_danger_width,
        test_probe_danger_sensitivity_runs,
        test_danger_blend_math_stats_and_noops,
        test_danger_blend_zero_probs_bit_identical_eval,
        test_train_cbis_cli_gates,
        test_danger_mask_forces_safe_discard_from_head_preds,
        test_danger_mask_zero_probs_bit_identical_eval,
        test_train_dmask_cli_gates,
        test_remote_danger_mask_reaches_worker_tasks,
        test_worker_runtime_applies_danger_mask_per_task,
        test_remote_collector_aggregates_dmask_stats,
        test_export_plan_c_round_trip,
        test_sniffer_284_load_and_trunk_shim_equivalence,
        test_probe_kaiming_expectations_per_block,
    ]
    for test in tests:
        test()
        print(f'[OK] {test.__name__}')
    print('Tous les tests RL2-oracle passent.')
