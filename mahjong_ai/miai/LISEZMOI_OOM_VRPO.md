# Fix VRPO — CUDA OOM lors du lancement de `mahjong_ai.miai.train`

## Le problème

Le traceback :

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 26.27 GiB.
GPU 0 has a total capacity of 6.00 GiB
```

Cause exacte : `train.py` envoyait le **rollout entier** (≈ 1 630 fragments ×
48 pas × 11 champs × 32 slots) dans le FTT du critiqueur **en une seule
passe**. L'embedding du FTT matérialise un tenseur `(B, T, K, S, d)` :

    1630 × 48 × 11 × 32 × 256 × 4 octets = 26,27 GiB

Impossible sur une GPU de 6 Go (et les mini-batchs des époques
politique/critiqueur, ≈ 408 fragments, auraient ensuite demandé ~6,6 GiB
chacun — même problème).

## Les corrections (train.py uniquement)

1. **Micro-batchs GPU partout** — les 3 phases (Q de rollout, époques
   politique, époques critiqueur) sont découpées en tranches de fragments :
   - `grad` : fragments par forward **avec gradient** (accumulation de
     gradients, un seul `optimizer.step()` par mini-batch — sémantique
     marvel conservée) ;
   - `eval` : fragments par forward **sans gradient** (Q de rollout).
2. **Réduction automatique sur OOM** — si un CUDA OOM survient quand même :
   vidage du cache, micro-batch divisé par 2, et la phase **reprend à
   zéro** (les gradients partiels sont purgés → aucun comptage double).
   Message : `[miai] CUDA OOM -> micro-batch grad réduit à N fragments`.
3. **Replay sur RAM CPU si VRAM limite** — le buffer cyclique (~2 Go avec
   `replay_buffer_scale=16`) bascule automatiquement sur le CPU si le GPU
   a < ~8 Go. Forçable avec `--replay-device cpu|cuda`.
4. **Sampling du replay pour les époques critiqueur 2+** — la docstring
   promettait « 1re époque sur le rollout frais, suivantes échantillonnées
   du replay » (recette marvel) mais le code n'utilisait que le rollout
   frais. Corrigé : le critiqueur exploite désormais le replay cyclique.
5. Divers : stats loguées en `.detach()` (warning torch 2.x supprimé),
   nouveaux flags CLI `--micro-batch` (0 = auto) et `--replay-device`.

Seule différence d'entraînement admise : la normalisation z-score de
l'avantage se fait par micro-lot (~8 fragments) au lieu du mini-batch —
même échelle N(0,1), écart négligeable, imposé par la mémoire.

## Installation

Remplacer **un seul fichier** :

    D:\MahjongF\mahjong_ai\miai\train.py   <- par le train.py livré

(le SL en cours n'est pas touché ; `checkpoints\miai_sl\agent.pt` reste
valide comme warm-start.)

## Lancement (identique à avant)

PowerShell, depuis `D:\MahjongF` :

    $env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

    python -m mahjong_ai.miai.train --init-agent checkpoints\miai_sl\agent.pt `
        --out-dir checkpoints\miai_vrpo --iterations 2000 `
        --games-per-iter 64 --workers 8 --device cuda

(La variable d'environnement est optionnelle mais réduit la fragmentation
mémoire — recommandé sur 6 Go.)

## Ce que vous devez voir au démarrage

```
[miai] agent initialisé depuis checkpoints\miai_sl\agent.pt
[miai] replay (2.0 Go) trop gros pour la VRAM : buffer cyclique sur RAM CPU
[miai] micro-batch GPU : grad=8 eval=32 fragments (replay sur cpu)
[miai] reprise à l'itération 0 (checkpoints\miai_vrpo\train_state.pt)
[iter     1]  xxx.xs steps=... rank=... pg=... ...
```

Sur votre GPU 6 Go : `grad=8, eval=32` automatiquement. Si un OOM
survient quand même, le programme **continue** (micro-batch réduit
automatiquement) — ce n'est plus fatal.

## Notes

- **Reprise** : tout arrêt (Ctrl+C, coupure) reprend à la dernière
  itération via `checkpoints\miai_vrpo\train_state.pt`. Ajoutez
  `--no-resume` pour repartir de zéro.
- **Durée** : sur 6 Go, comptez plusieurs minutes par itération (la
  collecte self-play CPU domine souvent). Surveillez le champ `xxx.xs`
  des lignes `[iter N]`. Si trop lent, `--games-per-iter 32` divise le
  coût par itération (les époques critiqueur exploitent le replay, donc
  l'échantillon total reste bien utilisé).
- **Suivi de progression** : les lignes `[EVAL N] mean_rank=...` toutes
  les 50 itérations sont LE indicateur — le rank moyen de l'agent EMA doit
  descendre sous 2.5 puis tendre vers 2.0 au fil des itérations.
- Test de régression : le fichier a été validé par un smoke test bout en
  bout (run complet + OOM simulée + réduction auto + reprise) sur torch
  2.16 CPU.
