# SL multi-tâche : tronc partagé + blocs dédiés

Un seul réseau pour les 5 décisions (discard, riichi, chow, pong, kong) :

```
x (279,34) -> conv+BN -> [ n_shared blocs partagés ] -> tour dédiée (D_h blocs) -> tête h
```

* Le tronc partagé reçoit le gradient de **toutes** les décisions (les têtes
  rares kong/chow profitent des features apprises sur discard).
* Chaque tête a ses **blocs dédiés** : c'est là que le RL de discard peut
  dériver sans toucher aux autres têtes.
* Aucun re-parse : lit le même cache `_shards/` que `train_all_sl`.

## Entraînement

```bat
python -m mahjong_ai.sl.train_unified_sl ^
    --cache-dir cache/sl_tonpusen_la ^
    --output-dir checkpoints/sl_unified ^
    --channels 256 --n-shared 12 --dedicated-discard 4 --dedicated-binary 2 ^
    --epochs 8 --batch-size 256 --cap-discard 400000 --cap-other 120000
```

Défauts : ~11.2 M paramètres (vs ~31 M pour 5 modèles séparés de même
profondeur), chemin discard = 16 blocs, chemin binaire = 14 blocs.
Version légère : `--channels 128 --n-shared 4 --dedicated-discard 2
--dedicated-binary 1` (≈ 2.5 M, chemin discard = 6 blocs).

Chaque batch est mixte avec des **quotas fixes** (`--discard-frac 0.5` :
moitié discard, le reste réparti à parts égales sur les 4 têtes binaires).
Un epoch = un passage sur le discard d'entraînement (`--steps-per-epoch`
pour forcer). Loss pondérée (√ inverse fréquence) pour chow/riichi, comme
`train_policy_sl`. Split train/val **par fichier**, identique pour toutes les
têtes.

## Sorties = checkpoints standards

`discard.pt riichi.pt chow.pt pong.pt kong.pt` : chacun est un `SuphxModel`
ordinaire (`config.n_blocks = n_shared + blocs dédiés`), exporté à **son**
meilleur `val_acc`. Le reste du dépôt (oracle_agent, rl2, sniffer, évals)
fonctionne sans modification :

```bat
python -m mahjong_ai.rl2.train ^
    --sl-discard checkpoints/sl_unified/discard.pt ^
    --sl-frozen  checkpoints/sl_unified ^
    --train-blocks 4 ...
```

`--train-blocks` = `--dedicated-discard` : rl2 n'entraîne alors **que** les
blocs dédiés de discard + la tête ; tronc partagé gelé.

`unified_last.pt` garde le modèle unifié complet + optimiseur (`--resume`).

## Logs à surveiller

Pour chaque tête binaire : `recall+` (rappel de la classe « agir »),
`pred+` (taux de prédictions « agir ») vs `true+` (taux réel). `pred+` ≈ 0
= effondrement vers PASS.

## Tests

`PYTHONPATH=. python mahjong_ai/test_unified_sl.py` (~1 min, CPU) : export ==
SuphxModel (sorties identiques), compatibilité oracle_agent / rl2, et
entraînement bout en bout sur un cache synthétique.
