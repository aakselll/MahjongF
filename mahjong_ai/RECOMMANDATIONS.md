# PATCH rl2-league — franchir le plateau (recommandations T1/T2/T3/T4/T5/T10)

Implémentation des recommandations du rapport d'analyse (novembre 2026) pour
sortir du plateau à ~2.4 de rang moyen malgré des batchs géants. Le périmètre
est celui de la **Phase 1 + Phase 2** du plan d'action du rapport : réduire la
variance PAR ÉCHANTILLON (T1, T2), mieux choisir les adversaires (T3),
instrumenter (matrice de payoff, GNS), rouvrir la région de confiance de
manière contrôlée (T5) et détecter les angles morts (T4). Les chantiers lourds
(T6 ancre d'imitation, T7 RL hors ligne voie Mortal, T8 oracle guiding, T9
pMCPA) restent hors périmètre et inchangés.

Tous les tests passent : `python -m mahjong_ai.test_rl2` (T1-T17, ~4 min) et
`python -m mahjong_ai.test_rl2_dist` (D1-D7).

---

## 1. Ce que le patch ajoute

### T1 — Control variate apparié « duplicate » (`--ctrl-frac`, défaut 0.0)
Pour une fraction des parties d'entraînement, le SL de départ rejoue les MÊMES
graines / sièges / adversaires (en local, les adversaires du pool sont
reproduits à l'identique via `opp_map` ; en distribué, le replay est approché
contre le SL — le hub ne route pas les adversaires). Le retour de manche du SL
`G_sl` sert de control variate : `A' = G − β (G_sl − E[G_sl])` sur les manches
contrôlées. `β = Cov(G, G_sl)/Var(G_sl)` et `E[G_sl]` sont estimés sur les
batchs PRÉCÉDENTS (EWMA `--ctrl-momentum`) et appliqués au batch frais — même
philosophie out-of-sample que la ridge. `G_sl` ne dépend d'aucune action du
candidat : estimateur **non biaisé**. Coût : `~ctrl_frac` de collecte en plus
(les replays sont des parties eval argmax).
Sur les tests (T15) : `ev_ctrl = +0.37` dès le 2e batch contrôlé — la chance
des donnes sort des avantages sans passer par `n`.

### T2 — Le GRP et la tête danger comme baseline (toujours actif / `--danger-head`)
* `Phi(x_{k-1})` (prédiction GRP au DÉBUT de la manche, fonction de l'état)
  entre dans la ridge comme feature (`grp_ctx` des épisodes).
* **Correction vs le rapport** : la version littérale
  `A = G − (Phi(x_k) − Phi(x_{k−1}))` n'est PAS implémentée car `Phi(x_k)`
  dépend des actions de la manche k, donc de l'action évaluée → baseline
  biaisée. La forme sûre (feature de régression) est celle-ci ; le shaping GRP
  est de toute façon déjà dans le reward (delta + correction terminale).
* `decision_features` : 8 → 10 variables (copies visibles de la tuile
  indicatrice, potentiel de paires) — gratuites et sans biais.
* `--danger-head checkpoints/danger_head/danger_head_cal.pt` (optionnel) :
  ajoute `p(deal-in)` max et moyenne sur les tuiles légales (fonctions de
  l'état uniquement — jamais p de la tuile choisie, sinon biais). La tête est
  appliquée sur le tronc SL figé exactement comme à son entraînement ; un
  checkpoint sans clé `calib` est refusé (`--allow-raw-danger` pour forcer,
  déconseillé — cf. bug du sweep v1).

### T3 — PFSP sur le pool d'adversaires (`--pfsp-frac`, défaut 0.7)
Le tirage uniforme est remplacé par une pondération `f_var = p(1−p)` (curriculum
AlphaStar) où `p` = taux de victoire glissant du candidat contre chaque
adversaire (fenêtre `--opp-window` 2000, prior Beta(10,10) → un adversaire
nouveau part à p=0.5, poids maximal). 30 % du tirage reste uniforme pour la
couverture des styles. Les adversaires maîtrisés (p→1) ou imbattables (p→0)
sortent naturellement du tirage. Instrumentation : à chaque évaluation,
`[PAYOFF] nom: n=... win=... mrL=... mrO=...` par adversaire du pool (fonctionne
aussi en distribué : les épisodes reviennent avec `opps`). Une progression
hétérogène = signal d'angle mort → lance un exploiteur (T4).

### T4 — Exploiteur périodique (`mahjong_ai.rl2.exploiter`, nouveau)
Petit run rl2 initialisé depuis le SL de départ (PAS depuis le candidat) qui
ne joue QUE contre le candidat, puis évaluation appariée exploiteur-vs-SL
contre le candidat sur graines neuves. Verdict automatique :
`rank <= --exploit-target` (défaut 2.4) → geler `exploiter.pt` dans le pool
du run principal et retirer les exploiters battus à plus de 90 %.

### T5 — Région de confiance pilotée par la mesure (`--kl-target-max`)
Après `--kl-relax-streak` (3) évaluations appariées positives consécutives,
`kl-target` double automatiquement (plafond `--kl-target-max`, ex. 0.04) — le
garde-fou rollback/strikes reste actif, donc élargir ne risque que des strikes.
Plus `--lr-decay-updates N --lr-decay 0.5` : décroissance programmée du lr
(équivalent du lr/10 final de Suphx). Et un compteur d'early-stop au 1er epoch :
20 updates consécutifs → `[CONSEIL]` explicite (la cible KL est le goulot).

### T10 — Instrumentation (`--measure-gns`)
Estimation de la **taille de batch utile** (gradient noise scale, McCandlish et
al. 2018) sans coût supplémentaire : les gradients de minibatch du 1er epoch
sont clonés avant clipping ; `gns = m·Tr(Var)/||E[g]||²` affiché en fin de
ligne `[upd]`. Si `gns < 80000`, une partie des heures de workers rapporte
plus en updates plus nombreux qu'en batch plus gros.

## 2. Ce qui ne change pas
* Rewards, échelles, évaluation appariée, garde-fou rollback/strikes, ancre KL
  adaptative, têtes SL figées, format des checkpoints (best.pt/latest.pt,
  `--resume` inchangé), mode `--serve` et workers (PFSP actif côté workers,
  mêmes épisodes + champs ajoutés, testé par test_rl2_dist).
* Avec `--pfsp-frac 0 --ctrl-frac 0 --kl-target-max 0 --lr-decay-updates 0`,
  le comportement d'entraînement est identique à l'ancien (aux features de
  baseline ajoutées près, qui ne biaisent rien).

## 3. Lire les nouveaux logs
```
[upd   42] n=52100 rk=2.41 G.sd=6.9 ev=+0.083(ridge) evC=+0.312 bC=0.61 nC=14012
           klold=0.0019 klSL=0.0102 agree=0.968 H=1.29 clip=0.03 gn=0.4
           steps=26 beta=0.1 drift=2.1e-03 gns=1.9e+04(12) [collecte 310s | ctrl 78s | ...]
[EVAL  60] rank cand=2.455 SL=2.502  delta=+0.047+-0.014 (pts +0.51) identiques=0.58
  [PAYOFF] sl_tonpusen_red: n=310 win=0.71 mrL=2.33 mrO=2.61
  [PAYOFF] rl2_run6_best:  n=302 win=0.55 mrL=2.44 mrO=2.53
  [PAYOFF] SL:             n=289 win=0.52 mrL=2.46 mrO=2.51
```
* `ev` = EV TOTALE de la baseline (vs G brut) : la métrique à surveiller.
  Cible Phase 1 du rapport : `ev >= 0.15` (T2 seul donne ~0.05-0.08, T1 l'augmente
  d'autant plus que `--ctrl-frac` est grand).
* `evC/bC/nC` : contribution du control variate (bC=β, nC=manches contrôlées).
* `gns` : taille de batch utile estimée — si bien en dessous de votre n
  actuel (~80k), réduisez `--games-per-update` et augmentez le nombre d'updates.
* `[PAYOFF]` : `win` = P(learner finit mieux que cet adversaire). Les
  adversaires à win ~0.5 sont les utiles (PFSP les tire en priorité) ;
  win > 0.95 sur un ancien exploiter → retirez-le du pool.

## 4. Plan de déploiement (un changement à la fois, jugé par EVAL puis validate)

### Phase 1 — signal (T2 + T3, aucune option à armer : défauts)
```bash
python -m mahjong_ai.rl2.train \
    --sl-discard checkpoints/sl_tonpusen_la/discard.pt \
    --sl-frozen  checkpoints/sl_tonpusen_la \
    --grp-checkpoint checkpoints/grp_tonpusen.pt \
    --resume checkpoints/rl2_run8/best.pt \
    --output-dir checkpoints/rl2_run9 \
    --learner-seats 2 \
    --opponent-discard checkpoints/rl2_run7/best.pt [autres checkpoints du pool] \
    --opp-include-sl \
    --games-per-update 96 --minibatch 4096 \
    --train-blocks 6 --lr 3e-5 --kl-target 0.02 \
    --eval-every 20 --eval-games 1200 --total-updates 200
```
Critère de passage : `ev >= 0.15`, matrice de payoff lisible, delta apparié
positif sur 2-3 évals consécutives.

### Phase 2 — variance + région de confiance (T1 + T5) + premier exploiteur (T4)
```bash
# même commande + :
    --ctrl-frac 0.3 --kl-target-max 0.04 --lr-decay-updates 500 --measure-gns
```
Périodiquement (toutes les ~200 updates) :
```bash
python -m mahjong_ai.rl2.exploiter \
    --sl-discard checkpoints/sl_tonpusen_la/discard.pt \
    --sl-frozen  checkpoints/sl_tonpusen_la \
    --grp-checkpoint checkpoints/grp_tonpusen.pt \
    --candidate checkpoints/rl2_run9/best.pt \
    --output-dir checkpoints/exploit_run9_a \
    --updates 30 --games-per-update 96 --eval-games 800
# VERDICT : EXPLOIT RÉUSSI -> ajouter exploiter.pt au --opponent-discard du run
```
Critère de passage : delta apparié croissant sur 3 paliers consécutifs ;
rang moyen ≤ 2.35 validé sur 8000 parties (`rl2.validate --games 8000`,
graines neuves).

## 5. Continuer le modèle existant ou repartir du SL ?

**CONTINUER (`--resume best.pt` du run en cours). Raisons :**
1. Le patch ne change NI l'échelle des rewards NI l'objectif : la règle du
   dépôt (« changement d'échelle ⇒ nouveau run ») n'est pas déclenchée. Les
   avantages changent de VARIANCE (T1/T2), pas d'ESPÉRANCE — un model warm
   reste valide.
2. L'ancre KL et l'éval appariée restent attachées au MÊME SL de départ :
   les deltas d'éval restent comparables d'un run à l'autre et le garde-fou
   continue de fonctionner (best_delta suit le gain cumulé vs SL).
3. La dérive accumulée est petite (klSL dans la bande cible, agree ≥ 0.97) :
   rien à « réparer » qui justifierait de repayer le +0.03..0.10 de rang déjà
   gagné.
4. Repartir du SL ne se justifie que si (a) vous changez l'échelle des rewards
   (ex. retrait d'un shaping), (b) vous changez l'architecture/canaux
   (ex. look-ahead activé après ré-entraînement SL), ou (c) le candidat est
   significativement PIRE que le SL à l'validate — aucun des trois n'est le
   cas ici.
Un seul prérequis : reprendre avec les MÊMES `--sl-discard/--sl-frozen` que le
run d'origine (l'ancre et la référence d'éval doivent rester le SL de départ).
