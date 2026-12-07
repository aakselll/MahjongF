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

JOURNAL (revalidations longues) : --journal PATH écrit chaque bloc terminé
en JSONL (flush immédiat). Si le processus est interrompu (crash, reboot,
Ctrl-C), relancer LA MÊME commande : les blocs déjà journalisés (mêmes
seed_base) sont rechargeés et sautés, l'agrégat repart de la ligne de
journal — 8000 parties ne se rejouent pas deux fois. Un résumé JSON
(journal.summary.json) est écrit à la fin avec la config complète.
"""
import argparse
import json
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
    p.add_argument('--oracle-gamma', type=float, default=None,
                   help='active la policy oracle et donne cette valeur au '
                        'candidat (0 = oracle masqué, 1 = oracle complet); '
                        'la référence SL reste sans oracle')
    p.add_argument('--opponent-discard', default=None,
                   help="discard.pt (SL, rl2 latest/best...) joué par les 3 "
                        "adversaires, au lieu du SL de départ. Le candidat ET "
                        "la référence SL jouent contre ces mêmes adversaires : "
                        "delta mesure si le gain se TRANSFÈRE.")
    p.add_argument('--journal', default=None,
                   help='JSONL : une ligne par bloc terminé {seed_base, '
                        'delta, se, n, rank_cand, rank_sl} ; si le fichier '
                        'existe déjà, les blocs correspondants sont '
                        'rechargeés et sautés (reprise après interruption)')
    add_dist_args(p)
    a = p.parse_args()
    import torch
    if a.oracle_gamma is not None and not 0.0 <= a.oracle_gamma <= 1.0:
        p.error('--oracle-gamma doit être dans [0, 1]')
    oracle_mode = a.oracle_gamma is not None
    oracle_gamma = a.oracle_gamma if oracle_mode else 0.0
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
               'eval_opp': 'eval_opp' if a.opponent_discard else None,
               'oracle_rl2': oracle_mode}
        if oracle_mode:
            cfg.update({'oracle_init': 'zero', 'oracle_init_scale': 0.25})
        hub, col, procs = launch_hub(a, files, cfg, 'score', 1)
        col.sync(None)               # version 0 = poids du checkpoint
        if oracle_mode:
            col.set_eval_oracle_gamma(oracle_gamma)
        print(f"[validate] adversaires = "
              f"{a.opponent_discard or 'SL de départ'}  "
              f"(distribué, {hub.n_workers()} workers, "
              f"oracle gamma={oracle_gamma:g})", flush=True)
    else:
        if oracle_mode:
            from mahjong_ai.rl2_oracle.collector import OracleCollector
            from mahjong_ai.rl2_oracle.policy import OracleRLPolicy
            pol = OracleRLPolicy(
                a.sl_discard, dev, train_blocks=0, temperature=1.0,
                init_from=a.checkpoint)
            col = OracleCollector(
                pol, load_heads(a.sl_frozen, dev), grp=None,
                n_envs=a.n_envs, seed=1, reward_mode='score', device=dev)
            col.set_eval_oracle_gamma(oracle_gamma)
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
            print(f"[validate] adversaires = SL de départ "
                  f"(oracle gamma={oracle_gamma:g})", flush=True)
    deltas, wsum, n_tot = [], 0.0, 0
    sq = 0.0
    n_blocks = max(1, a.games // a.block)
    # --- journal : blocs déjà faits (mêmes seed_base) -> repris, pas rejoués
    journal_f, done = None, {}
    if a.journal:
        if os.path.isfile(a.journal):
            with open(a.journal, encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    if float(r.get('oracle_gamma', 0.0)) != oracle_gamma:
                        raise SystemExit(
                            f"[validate] journal oracle_gamma="
                            f"{r.get('oracle_gamma', 0.0)} incompatible "
                            f"avec {oracle_gamma:g}: utiliser un autre journal")
                    done[int(r['seed_base'])] = r
            if len(done) > n_blocks:
                raise SystemExit(
                    f"[validate] journal {a.journal} contient "
                    f"{len(done)} blocs > {n_blocks} prévus "
                    f"(games/block changés ?) : utiliser un autre journal")
            print(f"[validate] reprise : {len(done)}/{n_blocks} blocs "
                  f"déjà journalisés -> sautés", flush=True)
            for r in done.values():                 # agrégat depuis le journal
                d, se, n = r['delta'], r['se'], r['n']
                deltas.append(d)
                wsum += d * n
                sq += (se * n) ** 2
                n_tot += n
        else:
            os.makedirs(os.path.dirname(a.journal) or '.', exist_ok=True)
        journal_f = open(a.journal, 'a', encoding='utf-8')
    for b in range(n_blocks):
        seed_base = a.seed_base + b * 10000
        if seed_base in done:
            print(f"[bloc {b+1}/{n_blocks}] déjà fait (seed_base "
                  f"{seed_base}) : cumul n={n_tot} "
                  f"delta={wsum / max(n_tot, 1):+.3f}", flush=True)
            continue
        ev = paired_eval(
            col, a.block, seed_base=seed_base,
            oracle_gamma=oracle_gamma if oracle_mode else 0.0)
        d, se, n = ev['delta_rank'], ev['se'], ev['n']
        deltas.append(d)
        wsum += d * n
        sq += (se * n) ** 2
        n_tot += n
        if journal_f is not None:
            journal_f.write(json.dumps({
                'block': b, 'seed_base': seed_base, 'delta': float(d),
                'se': float(se), 'n': int(n),
                'oracle_gamma': oracle_gamma,
                'rank_cand': float(ev['rank_cand']),
                'rank_sl': float(ev['rank_sl'])}) + '\n')
            journal_f.flush()
        tot = wsum / n_tot
        tot_se = sq ** 0.5 / n_tot
        print(f"[bloc {b+1}] delta={d:+.3f}+-{se:.3f}  | cumul n={n_tot} "
              f"delta={tot:+.3f}+-{tot_se:.3f} (z={tot/max(tot_se,1e-9):+.1f}) "
              f"rank cand={ev['rank_cand']:.3f} SL={ev['rank_sl']:.3f}",
              flush=True)
    if journal_f is not None:
        journal_f.close()
        summ = {'checkpoint': a.checkpoint,
                'opponent_discard': a.opponent_discard,
                'oracle_gamma': oracle_gamma,
                'games': n_tot, 'seed_base': a.seed_base,
                'delta_rank': wsum / max(n_tot, 1),
                'se': sq ** 0.5 / max(n_tot, 1), 'blocks': deltas}
        with open(a.journal + '.summary.json', 'w', encoding='utf-8') as f:
            json.dump(summ, f, indent=2)
    tot = wsum / max(n_tot, 1)
    tot_se = sq ** 0.5 / max(n_tot, 1)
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
