# Pipeline RL MIAI — FTT + VRPO (mahjong_ai/miai/)

Réécriture **complète** du pipeline RL suivant l'architecture MIAI : réseau
**Field-Time Transformer (FTT)**, entraînement **VRPO** en self-play, recette
exacte du papier FTT et de son implémentation de référence.

## 1. Sources (ce qui a été calqué)

| Source | Rôle |
|---|---|
| Fan & Farina, *Field-Time Transformers* (arXiv 2611.35759) | architecture FTT + algorithme VRPO + hyperparamètres |
| **marvel** — AtaraxosAI/doudizhu (MIT) | implémentation de référence de VRPO : pertes, GAE-Q, Muon, EMA, schedules, replay (portés quasi verbatim) |
| nanomena/mikiri | moteur MIAI : « Mahjong training follows a recipe similar to the default hyperparameters in the FTT paper », encodage mjai événementiel, cache KV exportable |
| nanomena/miai-riichi-viewer | MIAI : « trained from scratch using self-play reinforcement learning » |

## 2. Ce qui change par rapport à rl2/rl3

| rl2/rl3 (ancien) | miai (nouveau) |
|---|---|
| CNN ResNet 397 canaux, obs statique par pas | **FTT** : tokens événement×tuile×drapeaux, attention **temporelle** (RoPE, fenêtre 48) + **de champs** (11 champs) — l'ordre des rivières et la récence sont appris, plus encodés à la main |
| 5 têtes SL séparées, danger_head indépendant | **1 agent FTT** (lecture défausse sur champ MAIN, appels sur champ GLOBAL) + **1 critiqueur central Q** — MIAI/Mortal n'ont **pas** de danger head : le risque est appris implicitement par l'attention temporelle sur les rivières |
| PG + ancre KL sur copie SL, warm-start figé | **VRPO** : surrogate PPO clippé (0.2) + pénalité **KL inverse** κ=0.02 (KL(pi‖uniforme), zero-forcing — garde le support sur toutes les actions légales, crucial en petit échantillon), GAE sur Q central (γ=1, λ=0.95) |
| collecte PFSP contre pool d'adversaires figés | **self-play** pur (4 sièges = même politique), cache KV par siège, **fragments = manches** (frontière d'épisode exacte : jamais d'attention à travers une nouvelle donne) |
| Adam | **Muon** (matrices) + AdamW (embeddings/têtes/normes), weight decay 1e-2, grad clip 1.0 |
| checkpoints isolés | **EMA 0.999** pour évaluation/export + resume complet (optimiseurs inclus) |

## 3. Fichiers

```
mahjong_ai/miai/
  __init__.py       docmodule
  optim.py          Muon + MultiOptimizer + EMA + apply_learning_rate (ports marvel)
  model.py          MIAIConfig (hyperparamètres papier) + MIAIAgent + MIAICritic
  fields.py         SeatRecorder : grilles de tokens par siège (moteur + mjai)
  gae.py            compute_gae_from_qvalue (port marvel, A=34 paddé)
  losses.py         compute_clipped_pg_loss + compute_qvalue_loss (ports marvel)
  buffer.py         TrajectoryBuffer (replay cyclique) + pad_trajectories
  collector.py      self-play multiprocess, cache KV par siège, paiements+uma
  train.py          VRPOTrainer (boucle marvel exacte) + CLI
  sl_pretrain.py    warm-start supervisé du FTT sur logs mjai + CLI
  test_miai.py      7 groupes de tests (48 vérifications)
```

Convention d'actions (paddée A=34, mêmes pertes que marvel verbatim) :
`head 0 = défausse (34 tuiles)` ; `head 1..4 = riichi/chow/pong/kong`
(candidats dans les slots 0..3 : pass=0, oui/variant=1..3) ; **RON toujours
oui, jamais de ligne**.

## 4. Hyperparamètres (défauts = papier FTT / marvel)

| Param | Valeur | Origine |
|---|---|---|
| d / layers / heads / window / dff | 256 / 8 / 8 / 48 / 512 | FTT Table 2 (Hanabi), défauts v2/ftt.py |
| clip_coef | 0.2 | papier FTT (clip PPO) |
| reg_coef (κ KL inverse) | 0.02 | papier FTT |
| gae_lambda / gamma | 0.95 / 1.0 | papier (récompense terminale non escomptée) |
| policy_epochs / critic_epochs / mini_batches | 4 / 4 / 4 | marvel PPOConfig/VRPOConfig/TrainConfig |
| lr (agent + critiqueur) | 4e-4 | marvel base_lr |
| optimiseur | Muon (β1 0.95, match_rms_adamw) + AdamW (0.9/0.999) | marvel OptimizerConfig |
| weight_decay / grad clip | 1e-2 / 1.0 | marvel |
| EMA | 0.999 | papier FTT (marvel défaut 0.0) |
| schedules | min(stable/iter)^p : lr p=1, critiqueur p=0.5, clip p=1, reg p=0.5, stables 500 | marvel ScheduleConfig |
| replay_buffer_scale | 16 (marvel : 64 sur A100) | adapté GPU 8–12 Go |
| récompense | paiements de manche (déjà /1000 moteur) + uma mikiri_b (45/15/-15/-45 pt) à la fin de partie | rl3 place-profile |

## 5. Utilisation (PowerShell, depuis D:\MahjongF)

```powershell
# 0) tests de fumée (2 min)
python -m mahjong_ai.miai.test_miai

# 1) warm-start SL du FTT sur les logs tonpusen (la « base solide »)
python -m mahjong_ai.miai.sl_pretrain --data-dir data\tenhou_tonpusen ^
    --output checkpoints\miai_sl\agent.pt --epochs 3 --batch-games 16

# 2) VRPO self-play
python -m mahjong_ai.miai.train --init-agent checkpoints\miai_sl\agent.pt ^
    --out-dir checkpoints\miai_vrpo --iterations 2000 ^
    --games-per-iter 64 --workers 8 --device cuda

# 3) reprise (automatique si train_state.pt existe ; --no-resume pour repartir à zéro)
python -m mahjong_ai.miai.train --out-dir checkpoints\miai_vrpo --iterations 4000

# 4) checkpoints
#    agent.pt        = politique courante (entraînement)
#    agent_ema.pt    = politique fusionnée EMA 0.999 (évaluation / export / inférence)
#    agent_iterNNNNNN.pt = snapshots réguliers
#    train_state.pt  = reprise complète (optimiseurs, EMA, itération)
```

Surveillance : `[iter N] pg= clip= kl_u= kl_r= adv= qv=` — `kl_u` doit
rester petit (la pénalité le borne), `clip_frac` ~0.01-0.03 en régime sain,
`qv_lbd` doit décroître. `[EVAL N] mean_rank=` (cible < 2.5) tous les
`--eval-interval` itérations avec l'EMA, température 0.

## 6. Écarts documentés vis-à-vis de MIAI strict

1. **Warm-start SL** : MIAI est from scratch (compute infini) ; avec ton petit
   échantillon, `sl_pretrain` donne au RL une policy jouable à l'itération 0 —
   c'est TA demande (« base solide pour le RL »). Supprimable : lancer train
   sans `--init-agent`.
2. **Critic central** : marvel donne à son critiqueur l'obs de TOUS les joueurs.
   Ici il lit la grille du siège décideur (public + propre main) + les scores
   des 4 sièges dans le champ méta — Q(s,a,p) prédit le paiement futur de
   chaque joueur p (placement-aware), mémoire divisée par 4.
3. **Actions** : marvel tokenise chaque action candidate ; ici les têtes de
   lecture FTT (34+4) couvrent tout l'espace riichi avec padding A=34 —
   pertes/GAE inchangés.
4. **RON** toujours oui (convention rl2/rl3 conservée ; aucune ligne RON).
5. **Replay** : capacity réelle = scale × jeux × 24 ; si une itération dépasse,
   insertion par tranches.
6. **SL riichi négatif** : détecté par approximation tenpai fermé (même
   mécanique que events_to_samples).

## 7. Mémoire / dépannage

- Trajectoire ≈ 75 Ko (T=48) → replay scale 16 × 64 jeux ≈ 1.9 Go VRAM
  fp16 + batch + modèle. **OOM** → `--replay-scale 8`, `--games-per-iter 32`,
  ou `--layers 6`.
- Workers Windows : spawn (compatible), 1 thread torch par worker.
- `--horizon 48` = décisions max d'un siège par manche ; une RuntimeError
  explicite est levée si dépassée (augmenter à 64).
- Les gradients traversent la manche entière (attention temporelle) ; entre
  manches, caches vides — conformité papier.
- rl2/rl3 intacts : branche parallèle, même moteur GameEnv.

## 8. Tests (48 vérifications, `python -m mahjong_ai.miai.test_miai`)

T1 GAE-Q récursion exacte (cas jouet) · T2 pertes (clip, KL, Huber) ·
T3 modèles (probs paddées, critiqueur, cache pas-à-pas, checkpoint) ·
T4 collector 2 parties GameEnv (actions légales, paiements somme nulle) ·
T5 boucle VRPO 3 itérations + resume + EMA + replay · T6 walker SL (CE
décroît) · T7 schedules + EMA exacts.
