# Patch SL V2 — obs 397 pour l'entraînement supervised

Le patch `sl_v2_channels.patch` branche les 118 canaux V2 dans le pipeline
SL (5 têtes) à partir de vos données `data/tenhou_tonpusen` (mjai.json.zst).
Il ne modifie que `mahjong_ai/sl/` (7 fichiers) — aucun fichier existant
n'est réécrit ailleurs, et le mode 279 reste accessible (`--legacy-279`).

## Ce que fait le patch

| Fichier | Modification |
|---|---|
| `mjai_parser.py` | `build_obs(..., v2=True)` concatène les 118 canaux V2 après les 279 (`encode_from_obs` de `mahjong_ai/v2/features.py`) ; suivi du **tour de riichi** (`riichi_turn`) et de la **source des melds** (`"src"`), nécessaires aux canaux riichi_tile / melds_source |
| `dataset.py` | `SAMPLE_VERSION=3` (obs 397), meta `n_channels` dynamique, tâches de parse en 3-tuples (sûr sous spawn Windows), `PolicyDataset(v2_channels=…)` |
| `multitask_data.py` | compat cache pilotée par le meta (397 ↔ 279), alloc des arrays au bon format, helper `cache_n_channels()` |
| `train_policy_sl.py` | modèle construit avec `in_channels=ds.n_channels` (397), **warm-start auto-adapté** (ckpt 279 → conv1 étendue à zéros), export `config.in_channels`, flag `--legacy-279` |
| `train_all_sl.py` | pass-through `--legacy-279` |
| `train_unified_sl.py` | `in_channels` lu depuis le meta du cache (entraînement multi-tâche compatible 397) |
| `extend_cache.py` | suit automatiquement le format du cache existant |

Garanties conservées : au chargement d'un checkpoint 279 dans un modèle 397,
la policy est **exactement** la policy 279 au pas 0 (118 colonnes de conv1 à
zéros, puis SL les fait apprendre).

## Installation (PowerShell, depuis D:\MahjongF)

```powershell
# 1) le paquet v2 doit être installé (le patch importe mahjong_ai.v2)
Copy-Item -Recurse -Force .\mahjong_ai\v2 D:\MahjongF\mahjong_ai\v2   # depuis le zip
Copy-Item -Force .\test_sl_v2_patch.py D:\MahjongF\

# 2) appliquer le patch
git apply sl_v2_channels.patch     # ou : patch -p1 -i sl_v2_channels.patch

# 3) vérifier
python -m mahjong_ai.test_v2_features
python -m mahjong_ai.test_v2_ftt
python test_sl_v2_patch.py         # 8/8 OK attendu (parse -> cache 397)
```

## Entraînement

⚠️ **Nouveau cache obligatoire** : `cache/sl_tonpusen_v2`. Vos anciens shards
279 sont refusés (protection par meta, jamais de mélange silencieux).
⚠️ **RAM** : obs 397 ≈ 1,4× les 279 → `--max-samples 400000` ≈ 6 GB pour
discard (au lieu de ~4,4 GB).

### Étape 1 — convertir les checkpoints SL (une fois)

```powershell
python -m mahjong_ai.v2.convert checkpoints\sl_unified checkpoints\sl_unified_v2
```

### Étape 2 — smoke test (~10 min de parse)

```powershell
python -m mahjong_ai.sl.train_policy_sl --head kong --data-dir data\tenhou_tonpusen --cache-dir cache\sl_tonpusen_v2 --output checkpoints\sl_v2_smoke\kong.pt --max-files 100 --epochs 1 --batch-size 128 --parse-workers 5 --channels 256 --n-blocks 16 --binary-hidden 256 --warm-start checkpoints\sl_unified_v2\kong.pt
```

À vérifier dans les logs : `in_ch=397`, `[v2] conv1 adaptee 279 -> 397
canaux`, le parse des 100 fichiers, puis `val_acc`.

### Étape 3 — fine-tune des 5 têtes (train_all_sl, warm-start par tête)

```powershell
python -m mahjong_ai.sl.train_all_sl --data-dir data\tenhou_tonpusen --output-dir checkpoints\sl_unified_v2 --cache-dir cache\sl_tonpusen_v2 --warm-start-dir checkpoints\sl_unified_v2 --heads discard riichi chow pong kong --epochs 3 --batch-size 256 --lr 3e-4 --parse-workers 5 --channels 256 --n-blocks 16 --binary-hidden 256 --max-samples 400000 --skip-existing
```

Notes :
- le **premier run parse tout** `data/tenhou_tonpusen` (durée = votre parse
  d'origine) ; sur crash, relancer : reprise au dernier shard écrit ;
- `--lr 3e-4` : les 118 colonnes de conv1 partent de zéros et doivent
  apprendre — 1e-4 (votre habitude warm-start) fonctionnerait mais 2-3× plus
  lentement sur ces canaux. 3 epochs suffisent (LR cosine) ; augmentez si
  `val_acc` des têtes binaires n'a pas rattrapé le 279 ;
- `--warm-start-dir` charge les checkpoints **convertis** (Étape 1). Le patch
  adapte aussi un 279 brut à la volée, mais la version convertie est
  recommandée (explicite, vérifiable) ;
- option multi-tâche from scratch (tronc partagé) :
  `python -m mahjong_ai.sl.train_unified_sl --cache-dir cache\sl_tonpusen_v2 --output-dir checkpoints\sl_unified_v2_mt --channels 256 --n-shared 12 --dedicated-discard 4 --dedicated-binary 2 --epochs 8 --batch-size 256 --cap-discard 400000 --cap-other 120000` — in_channels vient du cache automatiquement.

### Après le SL

```powershell
python -m mahjong_ai.rl3.train --sl-discard checkpoints\sl_unified_v2\discard.pt --sl-frozen checkpoints\sl_unified_v2 --grp-checkpoint checkpoints\grp_tonpusen.pt --output-dir checkpoints\rl3_run_v2 --reward-mode grp --train-blocks 3 --danger-head checkpoints\danger_head_unified\danger_head_cal.pt --lr 1e-4 --beta-ref 0.02 --beta-min 0.0001 --v2-channels
```

(requiert les patches P1-P4 du LISEZMOI_V2.md §3 — collector learner-only,
V2RLPolicy, sniffer, probe.)

### Critères de validation

1. `val_acc` par tête (Étape 2 vs 3) : discard ≥, binaires ≥ au 279 ;
2. obs des shards : `n_channels=397, sample_version=3` dans `_meta.pkl` ;
3. au chargement d'un ckpt 279 dans un modèle 397 : log `[v2] conv1
   adaptee` et val_acc initial ≈ val_acc 279 (policy identique au pas 0).
