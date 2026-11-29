"""Validation finale d'un checkpoint rl2 contre le SL, sur des graines NEUVES.

    python -m mahjong_ai.rl2.validate \
        --sl-discard checkpoints/sl_tonpusen_la/discard.pt \
        --sl-frozen  checkpoints/sl_tonpusen_la \
        --checkpoint checkpoints/rl2_run2/latest.pt \
        --games 6000 --seed-base 777000000

pour serveur :        
python -m mahjong_ai.rl2.validate --sl-discard checkpoints/sl_tonpusen_la/discard.pt --sl-frozen checkpoints/sl_tonpusen_la --checkpoint checkpoints/rl2_run9/latest.pt --opponent-discard checkpoints/sl_tonpusen_red/discard.pt --games 6000 --block 2000 --serve 127.0.0.1:16390 --authkey MaCleFixe123 --local-workers 6 --worker-n-envs 96 --min-workers 6


Évaluation appariée (mêmes donnes, mêmes sièges, adversaires argmax) :
delta_rank > 0 = mieux que le SL. --opponent-discard remplace les 3
adversaires (candidat ET référence SL les affrontent) : test de TRANSFERT. Affiche aussi des sous-totaux par bloc de
1000 parties pour juger de la stabilité. Utiliser une graine JAMAIS vue à
l'entraînement/évaluation (train : aléatoire ; eval : 10_000_000 + upd*1000).
"""
import argparse
import os

import numpy as np

from mahjong_ai.agents.suphx_cnn import build_model, N_CHANNELS
from mahjong_ai.rl2.policy import RLPolicy, load_state_any
from mahjong_ai.rl2.collector import Collector, load_heads
from mahjong_ai.rl2.evaluate import paired_eval
from mahjong_ai.rl2.dist import (
    add_dist_args, launch_hub, stop_local_workers, HEAD_NAMES)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sl-discard', required=True)
    p.add_argument('--sl-frozen', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--games', type=int, default=4000)
    p.add_argument('--block', type=int, default=1000)
    p.add_argument('--seed-base', type=int, default=777000000)
    p.add_argument('--n-envs', type=int, default=48)
    p.add_argument('--device', default='auto')
    p.add_argument('--opponent-discard', default=None,
                   help="discard.pt (SL, rl2 latest/best...) joué par les 3 "
                        "adversaires, au lieu du SL de départ. Le candidat ET "
                        "la référence SL jouent contre ces mêmes adversaires : "
                        "delta mesure si le gain se TRANSFÈRE.")
    add_dist_args(p)
    a = p.parse_args()
    import torch
    dev = ('cuda' if torch.cuda.is_available() else 'cpu') \
        if a.device == 'auto' else a.device
    hub, procs = None, []
    if a.serve:
        files = {'sl_discard': a.sl_discard, 'init_policy': a.checkpoint,
                 'eval_opp': a.opponent_discard}
        for h in HEAD_NAMES:
            files[h] = os.path.join(a.sl_frozen, f'{h}.pt')
        cfg = {'train_blocks': 0, 'temperature': 1.0,
               'reward_mode': 'score', 'pool': [], 'pool_include_sl': False,
               'eval_opp': 'eval_opp' if a.opponent_discard else None}
        hub, col, procs = launch_hub(a, files, cfg, 'score', 1)
        col.sync(None)               # version 0 = poids du checkpoint
        print(f"[validate] adversaires = "
              f"{a.opponent_discard or 'SL de départ'}  "
              f"(distribué, {hub.n_workers()} workers)", flush=True)
    else:
        pol = RLPolicy(a.sl_discard, dev, train_blocks=0,
                       init_from=a.checkpoint)
        col = Collector(pol, load_heads(a.sl_frozen, dev), grp=None,
                        n_envs=a.n_envs, seed=1, reward_mode='score',
                        device=dev)
        if a.opponent_discard:
            sd, cfg, _ = load_state_any(a.opponent_discard, dev)
            opp = build_model('discard', in_channels=N_CHANNELS,
                              channels=cfg.get('channels', 256),
                              n_blocks=cfg.get('n_blocks', 16)).to(dev)
            opp.load_state_dict(sd)
            opp.eval()
            for q in opp.parameters():
                q.requires_grad = False
            col.opp_net = opp
            print(f"[validate] adversaires = {a.opponent_discard}", flush=True)
        else:
            print("[validate] adversaires = SL de départ", flush=True)
    deltas, wsum, n_tot = [], 0.0, 0
    sq = 0.0
    for b in range(max(1, a.games // a.block)):
        ev = paired_eval(col, a.block, seed_base=a.seed_base + b * 10000)
        d, se, n = ev['delta_rank'], ev['se'], ev['n']
        deltas.append(d)
        wsum += d * n
        sq += (se * n) ** 2
        n_tot += n
        tot = wsum / n_tot
        tot_se = sq ** 0.5 / n_tot
        print(f"[bloc {b+1}] delta={d:+.3f}+-{se:.3f}  | cumul n={n_tot} "
              f"delta={tot:+.3f}+-{tot_se:.3f} (z={tot/max(tot_se,1e-9):+.1f}) "
              f"rank cand={ev['rank_cand']:.3f} SL={ev['rank_sl']:.3f}",
              flush=True)
    print(f"\nRÉSULTAT : delta_rank={tot:+.3f} +- {tot_se:.3f} "
          f"(IC95 [{tot-1.96*tot_se:+.3f}, {tot+1.96*tot_se:+.3f}]) "
          f"sur {n_tot} parties ; blocs: "
          + ' '.join(f'{x:+.3f}' for x in deltas))
    print("Déployer seulement si l'IC95 est entièrement > 0.")
    if hub is not None:
        hub.close()
        stop_local_workers(procs)


if __name__ == '__main__':
    main()
