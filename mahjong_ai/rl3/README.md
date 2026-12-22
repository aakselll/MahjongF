# RL3-mikiri — techniques de Mikiri pour l'apprentissage du modèle rl2

Couche **additive** sur rl2, inspirée du moteur d'inférence **Miai Riichi**
([nanomena/mikiri](https://github.com/nanomena/mikiri), Fan, Chang, Farina —
MIT). Tous les drapeaux sont **OFF par défaut** : drapeaux off, la boucle est
BIT À BIT celle de rl2 (validé par le test T6 de `test_rl3_mikiri.py`).
Contrairement à la couche auxiliaire de RL3.md (`rl2/auxiliary.py`,
`rl2/priv.py`), rl3 ne modifie AUCUN fichier rl2 : tout vit dans `rl3/`.

## 1. Ce que mikiri fait, et ce qu'on en retient

Mikiri est un moteur d'inférence C++ (transformer à cache KV temporel,
sessions par siège, poids BF16) qui lit du MJAI et renvoie un coup. Cinq
techniques de son interface sont directement transposables à
l'APPRENTISSAGE du modèle rl2 :

| Technique mikiri | Ce que rl3 en fait | Où |
|---|---|---|
| **BotScoring** : les bots A/B/C diffèrent par un bonus de placement par rang (ex. 4 joueurs B : uma +45/+15/−15/−45 pt) converti en pt | le reward terminal devient rang + uma, profil configurable (`--place-profile mikiri_b`) | `placement.py` |
| **Save/restore de session** (slots KV + riichi en attente exportés) | une manche est exportable (état RNG + état de partie + trace d'actions) et rejouable à l'IDENTIQUE dans un moteur neuf | `session.py` |
| **Probe sans modifier la session** | sonde contrefactuelle : rejouer chaque candidat depuis un point de décision, sans jamais toucher la partie réelle | `probe.py` |
| **`--analyze --top-k`** (options classées avec leur valeur) | candidats = action jouée + top-k légal de la policy ; chaque candidat reçoit le PAIEMENT BRUT de la manche | `probe.py` |
| **Fenêtre temporelle + tête outcome** (cache KV sur l'historique, `outcome_value_probs` par bins) | encodeur de séquences (dernières défausses par siège) + tête de distribution du paiement par bins, en réseau PARALLÈLE | `temporal.py` |

Volontairement **non repris** : le moteur C++ lui-même, BF16/kernel
selection, les bindings WASM/ctypes (le dépôt a déjà
`mahjong_ai/mikiri/runtime.py` pour l'inférence), et le pMCPA côté moteur —
hors périmètre « apprentissage de rl2 ».

## 2. Le problème visé (rappel RL3.md, §1)

Écart-type du retour d'une manche ≈ 7, effet d'une défausse ≈ 0.01–0.1 :
rapport signal/bruit de 1/100 à 1/1000 par décision, `delta_rank ± 0.04`
noyé dans le bruit. La couche auxiliaire existante répond par des cibles
denses (mains cachées). rl3 apporte trois leviers COMPLÉMENTAIRES :

1. une **mesure contrefactuelle par action** où le bruit de chance est
   rigoureusement le MÊME entre candidats (même donne, même continuation) ;
2. l'information **d'ORDRE des rivières**, perdue par l'encodage en 279
   canaux (README, « deviations » #4) ;
3. un **objectif de placement** (protéger un classement large, pas seulement
   le rang).

## 3. Architecture

```
policy (Suphx CNN 279 canaux, INCHANGÉE : export rl2/SL standard)
  ├── PPO (rl2.update) : derniers blocs + tête, KL-SL adaptative, rollback
  └── aucun gradient des modules rl3 n'atteint la policy (hors PPO)

R3Collector (proxy sur env.step — la boucle rl2 est réutilisée telle quelle)
  ├── trace de manche : rng à l'ouverture + état de partie + actions
  │      └── Prober : moteurs restaurés, replay top-k → tr['probe']
  ├── capture seq : (4, 24) dernières défausses par siège → tr['seq']
  └── BotScoring : reward terminal = RANK_REWARDS + uma

R3AdvantageEstimator (ridge rl2 étendue)
  └── features += [topk_mean, n_legal, topk_best, k] (sonde)
                 + E[paiement de manche] (séquence, si --seq-baseline)

SideHeads (réseau PARALLÈLE, jamais de gradient policy)
  └── SeqEncoder (embedding + conv1D, fenêtre 24) → tête vr : distribution
      du paiement par 33 bins [-32, +32] (façon outcome mikiri)
```

Invariant central conservé : **la policy reste exactement le SL au pas 0** ;
les cinqs techniques n'injectent rien dans le réseau (contrairement aux
canaux oracle de rl2_oracle). Testé bit à bit (T5).

## 4. Les trois mécanismes en détail

### 4.1 Bonus de placement — `--place-profile`

Le reward terminal d'un learner vaut `RANK_REWARDS[rank] + bonus[rank]` (et
la correction GRP terminale reste exacte : Σ r_k = rang + uma). Profils :
`none` (défaut), `uma_half`, `uma`/`mikiri_b` (±45/±15 pt), `big`, ou
`--place-custom R1 R2 R3 R4` en pt. Unité : 1 pt = 0.1 unité moteur (les
paiements bruts sont /1000). Le shaping GRP reste potentielle : pas de biais,
l'objectif change de façon INTENTIONNELLE.

### 4.2 Sonde contrefactuelle — `--probe-frac`, `--probe-topk`, `--probe-baseline`

À l'ouverture de CHAQUE manche, le collecteur capture l'état du RNG (avant
tirage) et l'état de partie. Sur une fraction `--probe-frac` des défauusses
learner (au plus une par manche), AVANT d'appliquer l'action :

- candidats = top-k légal de la policy + l'action jouée ;
- pour chaque candidat, un GameEnv NEUF est restauré (rng state + attrs +
  reset_round rejoue la même donne), la trace est réinjectée pas à pas
  (vérification du type d'action à chaque pas ; moindre doute → sonde
  abandonnée, jamais d'exception), puis la manche est terminée en argmax
  par la policy côté learner et par les MÊMES adversaires que la partie
  réelle (pool PFSP compris) ;
- chaque candidat reçoit `raw_round_rewards[seat]` (paiement brut, /1000).

Sorties :

- `probe[n=.. gap=+.. top1=.. err=..]` : `gap` = moyenne (meilleur candidat −
  action jouée) — la valeur laissée sur la table PAR DÉCISION, avec un bruit
  de chance identique entre candidats ; `top1` = part où le meilleur candidat
  au simulateur est le top-1 de la policy ; `err` = sondes abandonnées
  (lockstep) ;
- `--probe-baseline` : la moyenne du top-k DÉTERMINISTE (`topk_mean`) devient
  feature de ridge. Elle dépend de l'état et de la policy de collecte, jamais
  de l'action ÉCHANTILLONNÉE → baseline non biaisée (même argument que les
  features danger [T2] et GRP Phi(x_{k−1}) [T2]). Les métriques `gap`/`top1`
  ne vont JAMAIS dans la baseline.

Coût : un replay ≈ le reste d'une manche × (topk+1) candidats.
`0.01–0.02` ≈ +50–100 % de temps de collecte. En défaut : zéro coût.

### 4.3 Fenêtre temporelle + outcome bins — `--seq-weight`, `--seq-baseline`

`capture_seq` lit `round_env._discard_hist` (rivières ORDONNÉES, cinqs
rouges ramenés au type de base) → (4, 24). Le `SeqEncoder` (embedding 35 +
conv1D, pooling masqué par siège) entraîne une tête `vr` : distribution du
paiement de manche par 33 bins, cible = paiement BRUT de la manche (dense,
sans bruit de chance futur, G déjà porté par le batch). Métrique honnête :
`vr[gain=..]` = 1 − CE/prior_EMA, hors-échantillon (même protocole que les
têtes auxiliaires rl2).

Le réseau est PARALLÈLE : aucun de ses gradients n'atteint la policy, il
n'injecte rien — d'où l'invariant « policy == SL au pas 0 » préservé et un
export inchangé. Son savoir atteint l'apprentissage via la feature
`E[paiement]` (`--seq-baseline`, fonction de l'état public avant décision →
non biaisée). Départ honnête : tant que l'encodeur n'a rien appris, le gain
est négatif (le prior constant gagne) — c'est la sonde qui mesure quand la
séquence devient informative.

### 4.4 Parallélisme local — `--collect-workers N`

Un pool de N processus spawn (`rl3/parallel.py`), chacun avec la pile rl3
complète (policy, têtes, GRP, prober, séquences) et `--n-envs`
environnements — **`--n-envs` est PAR worker** (total = N × n-envs). Le
parent diffuse les poids de la policy à chaque update, découpe les parties,
l'éval appariée et les replays de contrôle entre workers, puis fusionne.

* La collecte est bit à bit celle du mode série : un worker = un Collector
  complet ; la sonde, les séquences et le bonus de placement se
  parallélisent avec le reste (ils vivent dans le collecteur).
* L'éval appariée est découpée en tranches du protocole rl2 (4 sièges par
  graine) ; les stats agrégées (delta_rank, se, identiques) sont identiques
  au mode série. `probe_stats` est fusionné (somme cumulée).
* Graines déterministes par (update, worker) ; le coût du pool est la
  diffusion des poids (~1-2 % du temps) + la sérialisation des eps
  (~1-2 s/update) — négligeable devant la collecte.
* Exemple équivalent à une ligne planC à 6 workers :
  `--collect-workers 6 --n-envs 16` → 96 parties simultanées.
* **Mémoire GPU.** Chaque worker porte sa propre pile (policy + ref SL +
  GRP + têtes + prober) ET son contexte CUDA (~0.3-0.5 Gio par processus) ;
  le parent en mode pool ne charge que la policy (pas de collecteur).
  Le pool affiche au démarrage la VRAM de chaque worker et avertit si elle
  devient serrée. Si un worker meurt au premier update (« CUDA error: out
  of memory », « unknown error », « Memory allocation failure ») : réduire
  `--collect-workers` (4, 3...) ou faire jouer les workers sur CPU avec
  **`--worker-device cpu`** — le parent garde le GPU pour les updates,
  l'inférence worker devient plus lente mais le stepping Python domine déjà ;
  c'est le mode éprouvé des workers rl2 distribués (même drapeau `--device`).

### 4.5 Reprise d'un run — `--resume`

Depuis un `latest.pt`/`best.pt` produit par rl3, l'état d'entraînement
**complet** est restauré : poids policy, états Adam (policy, side, aux),
`beta`, `lr`, `kl-target`, réseau séquentiel, compteur d'updates et
garde-fous (streaks, strikes, best_delta — `best_sd` est relié au
`best.pt` existant). La boucle reprend à `upd N+1` : les updates ne
repartent PAS de 1, les graines de collecte (`seed + upd*10000`) et le
planning `--eval-every`/`--save-every` continuent en absolu.

* `--total-updates` reste le numéro d'update **final absolu** : reprendre
  la commande telle quelle (même `--total-updates 1200`) continue le même
  run ; pour aller plus loin, monter la valeur.
* La ligne `[rl3] reprise : upd N -> M, beta=..., lr=..., ... (Adam, side,
  aux)` résume ce qui a été restauré ; si un état ne peut pas l'être
  (config modifiée), il est listé en « NON repris » et le run continue.
* Un checkpoint SL brut (sans clé `rl3_state`, ex. `sl_unified/discard.pt`)
  ne reprend que les poids : upd repart à 1, avec un avertissement.
* Arrêt avant `--total-updates` (Ctrl-C, OOM corrigé, etc.) : relancer la
  même commande avec `--resume checkpoints\rl3_run1\latest.pt`.

## 5. Protocole conseillé

```bat
:: 0. objectif de placement seul (gratuit, métrique ev/delta inchangée)
python -m mahjong_ai.rl3.train <options rl2 habituelles> --place-profile mikiri_b

:: 1. SONDE seule (mesure, pas d'apprentissage) : que laisse la policy sur la table ?
python -m mahjong_ai.rl3.train <...> --probe-frac 0.02 --probe-topk 4

:: 2. tout : sonde + feature, séquence + feature, uma
python -m mahjong_ai.rl3.train <...> --probe-frac 0.02 --probe-topk 4 ^
    --probe-baseline --seq-weight 1 --seq-baseline --place-profile mikiri_b
```

Lecture : `probe[gap]` doit baisser si la policy s'améliore sur les décisions
sondées ; `top1` trop bas (< ~0.5) = la policy n'a pas appris ce que le
simulateur préfère ; `vr[gain]` doit monter au-dessus du niveau du début de
run ; `err` doit rester ≈ 0. Comme toujours dans ce dépôt : la non-régression
se juge sur `[EVAL] delta ± SE`, les métriques denses servent à DIRIGER, pas
à conclure.

Tests : `python -m mahjong_ai.test_rl3_mikiri` (CPU, ~4 min).

## 6. Limites honnêtes

* **Aucune preuve de gain de force.** Validé : mécanique, lockstep du replay
  (err=0 sur des centaines de sondes en tests), égalité bit à bit avec rl2
  drapeaux off (T6), non-interference avec la policy (T5). Non validé : que
  le jeu s'améliore.
* **Distribution hub non supportée en v1** (`--serve` → SystemExit) : le
  worker rl2 ne porte ni trace ni sonde. Local uniquement — le pool de
  processus locaux `--collect-workers N` (§4.4) le remplace pour la
  collecte et l'éval.
* La feature sonde suit la policy de collecte (non stationnaire entre
  updates) — la ridge l'absorbe, mais le début de run a une `ev` bruitée.
* `ev_gap` mesure les décisions sondées (discards learner, une par manche) ;
  ce n'est PAS une mesure de force globale.
* Le bonus de placement change l'objectif (voulou) : les deltas d'évaluation
  restent mesurés en rang, comme rl2.
* Coût sonde linéaire en `--probe-frac` et `--probe-topk`.

## 7. Fichiers

| Fichier | Rôle |
|---|---|
| `rl3/placement.py` | BotScoring : profils d'uma, conversion pt → unité moteur |
| `rl3/session.py` | RoundTrace, snapshot_game, make_fresh_game, replay_to, ContinuationPolicy |
| `rl3/probe.py` | Prober (top-k + replays), métriques, probe_features |
| `rl3/temporal.py` | capture_seq, SeqEncoder, ValueBinsHead, SideHeads, side_update |
| `rl3/collector.py` | R3Slot/_GameProxy/R3Collector (proxy, trace, sonde, seq, uma) |
| `rl3/parallel.py` | ParallelPool : collecte/éval/ctrl répartis sur N workers spawn |
| `rl3/advantage.py` | R3AdvantageEstimator (features sonde/séquence, batch vr) |
| `rl3/train.py` | orchestrateur : `python -m mahjong_ai.rl3.train` |
| `test_rl3_mikiri.py` | 8 tests (T1-T8), CPU, ~3 min |
