# -*- coding: utf-8 -*-
"""Test fonctionnel du patch eval 2v2 (collector.py) — SANS torch ni moteur.

Stubs : mahjong_ai.* + torch. Deux scénarios :
  A) _play_games local : routing par siège réel + parité game_id + game_id global ;
  B) _rollout_server 2v2 : routage par seat_real, réponses non croisées,
     reset des deux agents, et repli self-play (opponent=None) inchangé.
"""
import importlib.util
import queue
import sys
import threading
import types

import numpy as np

COLLECTOR = ("D:/MahjongF/mahjong_ai/miai/collector.py")

# ----------------------------------------------------------------- stubs -- #
def _mod(name, **attrs):
    m = sys.modules.get(name) or types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m

_mod('torch', device=lambda *a, **k: None,
     set_num_threads=lambda *a: None)

_ma = _mod('mahjong_ai')
_mod('mahjong_ai.envs')
_mod('mahjong_ai.envs.multi_agent', DISCARD=0, CHOW=1, RIICHI=2, PONG=3,
     KONG=4, RON=5)
_mod('mahjong_ai.miai')
_mod('mahjong_ai.miai.fields', SeatRecorder=type('SeatRecorder', (), {
         '__init__': lambda self, s: None,
         'observe_and_record': lambda self, **st: None,
         'last_step': lambda self: (np.zeros((11, 32), np.int32),
                                    np.ones((11, 32), np.float32))}),
     read_engine_state=lambda env, seat: {'dummy': 1})
_mod('mahjong_ai.miai.model', A_MAX=34, N_PLAYERS=4, HEAD_DISCARD=0,
     HEAD_RIICHI=1, HEAD_CHOW=2, HEAD_PONG=3, HEAD_KONG=4,
     MIAIConfig=type('MIAIConfig', (), {}),
     load_agent_checkpoint=None)
_mod('mahjong_ai.training')

spec = importlib.util.spec_from_file_location('mahjong_ai.miai.collector',
                                              COLLECTOR)
col = importlib.util.module_from_spec(spec)
sys.modules['mahjong_ai.miai.collector'] = col
spec.loader.exec_module(col)
print("[OK] collector importé (stubs)")

TAG_MAIN, TAG_OPP = 0.0, 1.0

class FakeSeatAgent:
    """Agent CPU un pas à la pas (scénario A) : mémorise les seats internes."""
    def __init__(self, tag):
        self.tag, self.calls = tag, []
    def init_rollout(self, n_seats=4, device='cpu'):
        pass
    def reset_rollout(self):
        pass
    def step_seat(self, seat, tokens, mask):
        self.calls.append(int(seat))
        return (np.full(34, self.tag, np.float32),
                np.full(4, self.tag, np.float32))

class FakeBatchAgent:
    """Agent batché (scénario B) : mémorise les lignes servies; logits
    teintés par tag pour vérifier que les réponses ne sont pas croisées."""
    def __init__(self, tag):
        self.tag, self.served, self.resets = tag, [], []
    def init_rollout_batch(self, n_seats, device=None):
        self.n = n_seats
    def reset_rollout_batch(self, seats=None):
        self.resets.append(list(seats) if seats is not None else None)
    def step_batch(self, reqs):
        assert len(set(r[0] for r in reqs)) == len(reqs), "doublon de ligne"
        self.served.extend(int(r[0]) for r in reqs)
        return [(np.full(34, self.tag, np.float32),
                 np.full(4, self.tag, np.float32)) for _ in reqs]

# ---------------------------------------------- scénario A : _play_games -- #
class FakeGameEnv:
    def __init__(self, seed=None, predictor_holder=None, game_log_buffer=None,
                 n_rounds=4, game_format='tonpuu', compute_lookahead=False):
        self.game_scores = [25000.0, 25000.0, 25000.0, 25000.0]
        self.end_reason, self.round_num = None, 1
        self.honba, self.kyoutaku, self.dealer_seat = 0, 0, 0
        self._req_n = 0
        self.round_env = object()      # inutilisé par le stub read_engine_state
    def _seat_mapping(self):
        return [(self.dealer_seat + i) % 4 for i in range(4)]
    def reset_round(self):
        self._req_n = 0
        return {'seat': 0, 'action_type': 0, 'mask': [1] * 34}
    def step(self, action):
        self._req_n += 1
        if self._req_n >= 4:
            self.game_scores = [30.0, 25.0, 22.0, 23.0]
            return {'round_done': True, 'game_done': True,
                    'raw_round_rewards': {0: 12.0, 1: -3.0, 2: -4.0,
                                          3: -5.0}}
        nxt = self._req_n                      # sièges réels 0,1,2,3
        return {'round_done': False, 'game_done': False,
                'next_request': {'seat': nxt, 'action_type': 0,
                                 'mask': [1] * 34}}
    def _current_ranks(self):
        order = sorted(range(4), key=lambda p: (-self.game_scores[p], p))
        return [order.index(p) + 1 for p in range(4)]

_mod('mahjong_ai.training.game_env', GameEnv=FakeGameEnv,
     PredictorHolder=type('PredictorHolder', (), {}))

main_a, opp_a = FakeSeatAgent(TAG_MAIN), FakeSeatAgent(TAG_OPP)
col._W['agent'], col._W['opp'] = main_a, opp_a

frags, sums = col.play_games(2, seed=1, first_game_id=0)
assert [s['game_id'] for s in sums] == [0, 1], \
    f"game_id globaux attendus [0,1] -> {sums}"
assert main_a.calls[:2] == [0, 1] and main_a.calls[2:] == [2, 3], \
    f"main : parties paires->sièges internes 0,1 / impaires->2,3 ; " \
    f"obtenu {main_a.calls}"
assert opp_a.calls[:2] == [2, 3] and opp_a.calls[2:] == [0, 1], \
    f"opp symétrique ; obtenu {opp_a.calls}"
assert frags and all(f['game_id'] in (0, 1) for f in frags)
print(f"[OK] A) _play_games 2v2 local : main={main_a.calls} "
      f"opp={opp_a.calls}, game_id={[s['game_id'] for s in sums]}")

# repli sans opposant : _W['opp']=None -> tout passe par l'agent principal
main_a2, opp_a2 = FakeSeatAgent(TAG_MAIN), FakeSeatAgent(TAG_OPP)
col._W['agent'], col._W['opp'] = main_a2, None
frags2, sums2 = col.play_games(2, seed=1)
assert not opp_a2.calls and len(main_a2.calls) == 8
print(f"[OK] A') sans opposant : self-play historique intact "
      f"({len(main_a2.calls)} décisions chez main seulement)")

# ---------------------------------------------- scénario B : serveur 2v2 -- #
class FakeTask:
    def __init__(self, fn, args, kwds):
        self.err = []
        self._t = threading.Thread(target=self._run, daemon=True,
                                   args=(fn, args, kwds))
        self.res = None
        self._t.start()
    def _run(self, fn, args, kwds):
        try:
            self.res = fn(*args, **kwds)
        except Exception as e:                 # ne jamais laisser un worker
            self.err.append(repr(e))           # mourir en silence
            self.res = ([], [])
    def ready(self):
        return not self._t.is_alive()
    def get(self):
        self._t.join()
        return self.res

def run_server(n_workers, games, opponent, agent_map, errors):
    req_q, rep_qs = queue.Queue(), [queue.Queue() for _ in range(n_workers)]
    def fake_worker(wid, n_games, *, seed, temperature, horizon,
                    reward_mode, payment_scale, uma, uma_scale,
                    first_game_id):
        g_global = first_game_id
        a_seats = (0, 1) if g_global % 2 == 0 else (2, 3)
        req_q.put({'cmd': 'new_game', 'wi': wid,
                   'rows': [4 * wid + s for s in range(4)],
                   'a_seats': a_seats})
        for real in range(4):
            seat_int = real                    # dealer=0 -> interne == réel
            req_q.put({'wi': wid, 'seat': seat_int, 'seat_real': real,
                       'tokens': np.zeros((11, 32), np.int32),
                       'mask': np.ones((11, 32), np.float32)})
            try:
                ld, lc = rep_qs[wid].get(timeout=10)
                tag = float(ld[0])
                want = (TAG_OPP if (opponent and real not in a_seats)
                        else TAG_MAIN)
                assert tag == want, (f"réponse croisée wi={wid} "
                                     f"real={real}: tag={tag} != {want}")
            except queue.Empty:
                errors.append(f"TIMEOUT réponse wi={wid} real={real}")
        return [], [{'game_id': g_global, 'ranks': [1, 2, 3, 4],
                     'scores': [0.0] * 4, 'mean_rank': 2.5}]
    tasks = []
    def apply_async(fn, args=None, kwds=None):
        t = FakeTask(fake_worker if fn is col._worker_engine else fn,
                     args or (), kwds or {})
        tasks.append(t)
        return t
    pool = types.SimpleNamespace(apply_async=apply_async)
    col._get_pool = lambda n: (pool, req_q, rep_qs)
    col._get_server_agent = lambda path, dev, n: agent_map[path]
    col._worker_engine = fake_worker
    frags, sums = col._rollout_server(
        'main.pt', games, workers=n_workers, seed=0, temperature=1.0,
        horizon=48, reward_mode='round', payment_scale=1.0,
        uma=(0.0, 0.0, 0.0, 0.0), uma_scale=0.0, infer_device=None,
        opponent_path=opponent)
    for t in tasks:
        errors.extend(t.err)
    return sums

# B1 : 2v2, 2 workers (globals 0 pair, 1 impair)
main_b, opp_b = FakeBatchAgent(TAG_MAIN), FakeBatchAgent(TAG_OPP)
errors = []
sums = run_server(2, 2, 'opp.pt', {'main.pt': main_b, 'opp.pt': opp_b},
                  errors)
assert not errors, errors
assert sorted(main_b.served) == [0, 1, 6, 7], \
    f"main doit servir les lignes 2v2 {sorted(main_b.served)}"
assert sorted(opp_b.served) == [2, 3, 4, 5], \
    f"opp doit servir les lignes restantes {sorted(opp_b.served)}"
assert main_b.resets == [[0, 1, 2, 3], [4, 5, 6, 7]], main_b.resets
assert opp_b.resets == [[0, 1, 2, 3], [4, 5, 6, 7]], opp_b.resets
print(f"[OK] B1) serveur 2v2 : main={sorted(main_b.served)} "
      f"opp={sorted(opp_b.served)}, resets des 2 agents OK, "
      f"réponses non croisées OK")

# B2 : repli self-play (opponent=None) — comportement historique
main_b2, opp_b2 = FakeBatchAgent(TAG_MAIN), FakeBatchAgent(TAG_OPP)
errors = []
sums = run_server(2, 2, None, {'main.pt': main_b2, 'opp.pt': opp_b2},
                  errors)
assert not errors, errors
assert len(main_b2.served) == 8 and not opp_b2.served
assert opp_b2.resets == []
print(f"[OK] B2) self-play : {len(main_b2.served)} décisions chez main, "
      f"opp jamais touché — chemin d'entraînement inchangé")

print("\nTOUS LES TESTS PASSENT")
