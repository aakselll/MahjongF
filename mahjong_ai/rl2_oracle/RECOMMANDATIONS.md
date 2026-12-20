# RL2-oracle : pourquoi la phase 1 n'apprend rien, et quoi faire

Diagnostic établi par `mahjong_ai.probe_oracle` (v2) sur le run
`checkpoints/rl2_oracle_kaiming1/latest.pt` (step 660), complété par la
lecture du code (`rl2_oracle/policy.py`, `rl2_oracle/train.py`,
`rl2/update.py`, `rl2/advantage.py`, `agents/suphx_cnn.py`).

---

## 1. Ce que la sonde a établi

1. **La plomberie est parfaite.** Les plans oracle sont non triviaux
   (~43 % de tuiles > 0 ; mains adverses ≈ 13 tuiles reconstruites à
   l'identique), l'invariant zero-oracle est exact
   (`max|ref(zero) − SL| = 0`), le gel du bloc public est intact.
2. **Le réseau ignore l'oracle** : accord top-1 avec/sans oracle = 99.4 %,
   KL(L1‖L0) = 0.0002, écart moyen de logits ≈ 0.04 sur les tuiles légales.
   Canal par canal : KL ≈ 0 pour les 4 plans.
3. **Correction d'une confusion de la sonde v1.** La ligne
   « attendu ~0.0210 » était calculée avec fan_in = 283. L'init réelle
   (`adapt_in_channels` : `kaiming_normal_` sur le bloc tronqué
   (256, 4, 3, 1)) a fan_in = 4×3×1 = 12, d'où std attendue =
   0.25·√(2/12) ≈ **0.102**. Observé : 0.1010 → **les colonnes oracle sont
   exactement à leur initialisation. Elles n'ont jamais bougé.**
4. **Preuve par le budget Adam.** lr 3e-6 × ~10⁴ pas d'Adam (660 updates ×
   ~14 pas/update : 2 epochs × ⌈≈6 700 décisions/1024⌉) → déplacement
   maximal ≈ 0.03 par paramètre, et encore en supposant un signe de
   gradient parfaitement constant (irréaliste en PPO bruité). Les colonnes
   (std 0.10) ne pouvaient pas bouger de façon mesurable. La dérive mesurée
   (0.106) provient de la tête et des blocs PPO, pas des colonnes.
5. **La marge de gain existe** (section [4] de la sonde v2) : les plans
   oracle permettent de reconstruire les mains adverses exactes et d'étiqueter
   les deal-ins immédiats ; un défenseur parfait dévierait sur plusieurs % des
   décisions (mesure exacte dans la sortie [4] de la sonde sur vos parties).
6. **La pression de gradient existe mais est écrasée par le budget**
   (section [5]) : le gradient du taux de deal-in attendu se projette sur les
   colonnes ; c'est le lr et le frein KL qui l'annihilent, pas l'architecture
   au point de plomberie.

## 2. Réponses aux trois questions

**Un bug ?** Non, côté plomberie. La seule erreur trouvée est dans la sonde
v1 elle-même (formule « attendu », fan_in=283 au lieu de 12) — corrigée en v2.

**Un défaut de conception ?** Oui, trois, par ordre d'importance :

1. **La voie oracle→logits n'a aucun chemin court.** Tout passe par 4
   colonnes d'entrée → 16 blocs FIGÉS (jamais entraînés à réagir à ces
   canaux) → tête figée. À l'échelle d'init, ce chemin produit ~0.04 de
   déviation de logits : il faudrait 10 à 50× plus pour changer ~10 % des
   décisions. Rien n'aligne l'init aléatoire avec des directions utiles du
   tronc.
2. **Le signal d'apprentissage gaspille l'oracle.** Le PG n'apprend que via
   les retours de manche (variance inter-manche énorme, credit assignment
   pauvre, cf. `rl2/advantage.py` : « 99 % de la variance du reward est de la
   chance de tirage »), alors que l'oracle rend des labels EXACTS calculables
   par décision (deal-in immédiat par tuile, mains adverses, mur caché).
   Rien ne les exploite.
3. **Le frein KL s'applique aussi aux états AVEC oracle.** La perte PPO
   contient `beta_ref × KL(pi‖SL)` calculée sur les observations
   d'entraînement (oracle présent, `rl2/update.py` l.102) : toute déviation
   utile produite par les colonnes est pénalisée dès qu'elle naît, et
   `target_kl=0.003` coupe chaque update tôt.

**Des mauvais hyperparamètres ?** Oui, aggravants : lr uniforme 3e-6 (les
colonnes neuves demandent 50-300× plus), bande KL serrée
(`kl_target 0.01`, `beta_min 0.01`), `ent-coef 0`, 660 updates seulement.

## 3. Plan A — relance avec les bons réglages (implémenté)

Changements de code (déjà dans le dépôt, tests `rl2_oracle.test_oracle`
verts) :

- `OracleRLPolicy.param_groups(lr, lr_oracle)` : deux groupes Adam
  (colonnes oracle / reste entraînable).
- `rl2_oracle.train --lr-oracle` : lr dédié aux colonnes ; restauré/limpé
  dans les checkpoints (`lr_oracle_current`), divisé par 2 aux rollbacks.
- Log `klSL1` dans `[upd]` : KL(pi‖SL) mesurée SUR les états
  d'entraînement (oracle présent). C'est l'indicateur de réveil de la voie
  oracle — `klSL0` (deploy, oracle masqué) ne voit jamais les colonnes.
- Sonde v2 : formule d'init corrigée, budget Adam affiché depuis le
  checkpoint (`lr_current`), section [4] (marge défensive exacte), [5]
  (pression de gradient : frein KL / PG défense / grad du taux de deal-in
  attendu / plancher de bruit).

Commande de relance (PowerShell, depuis la racine ; run NEUF, pas de
`--resume` : les colonnes de kaiming1 sont encore à l'init, il n'y a rien à
reprendre) :

```powershell
python -m mahjong_ai.rl2_oracle.train `
  --sl-discard checkpoints\sl_unified\discard.pt `
  --sl-frozen checkpoints\sl_unified `
  --grp-checkpoint checkpoints\grp_tonpusen.pt `
  --output-dir checkpoints\rl2_oracle_lrA `
  --reward-mode grp --train-blocks 3 `
  --lr 3e-6 --lr-oracle 3e-4 `
  --beta-ref 0.02 --beta-min 0.001 `
  --kl-target 0.01 --target-kl 0.005 `
  --oracle-frac 0.35 --transition-frac 0.35 `
  --total-updates 2000 --eval-every 20 --eval-games 400 `
  --serve 0.0.0.0:16384 --local-workers 6 --worker-n-envs 16 `
  --min-workers 6 --max-staleness 0 `
  --final-export checkpoints\rl2_oracle_lrA\export\discard.pt
```

(Pas de GRP dispo : retirer `--grp-checkpoint`, le trainer repasse
automatiquement en `reward-mode score`.)

Pourquoi ces valeurs :

- `--lr-oracle 3e-4` (~100× le lr du trunk) : Adam déplace chaque colonne de
  ~lr par pas ; ~14 pas/update × ~700 updates en phase oracle → budget de
  mouvement ~1+ par paramètre, de quoi sortir largement de la sphère d'init
  (std 0.10) et produire des déviations de logits de l'ordre de l'unité.
- `--beta-ref 0.02 --beta-min 0.001` : pendant la phase oracle le frein ne
  doit pas étrangler la seule voie qui apprend. La sécurité reste assurée par
  l'éval appariée + rollback/strikes, qui jugent gamma=0.
- `--kl-target 0.01 --target-kl 0.005` : bornent la dérive DÉPLOYABLE
  (blocs+tête), pas la voie oracle ; inutile de les desserrer davantage.
- `--train-blocks 3` conservé : c'est le pont de transfert vers la policy
  déployable (gamma=0). `--oracle-frac 0.35` : phase gamma=1 un peu plus
  longue que les 0.30 de kaiming1.

**Indicateurs de progression** (dans l'ordre où ils doivent bouger) :

1. `klSL1` (`[upd]`) doit croître dès les premières dizaines d'updates
   (0.002 → 0.02+). S'il reste < 0.005 après ~100 updates → problème de
   signal, pas de lr → plan B.
2. Sonde [2] (relancer `python -m mahjong_ai.probe_oracle` sur le
   `latest.pt` courant toutes les ~100 updates) : accord top-1 L1/L0 doit
   descendre (99.4 % → < 97 % vers update 200-300).
3. Sonde [4]/[5] : le taux de deal-in attendu doit baisser sur les états
   gamma=1.
4. `[EVAL-ORACLE]` (gamma=1) : le delta doit devenir nettement positif —
   c'est le jugement primaire de la phase 1 (viser ≥ +0.10 ; l'oracle donne
   une info que le SL n'a pas, un gain purement défensif se voit d'abord ici).
5. `[EVAL0]` (gamma=0, policy déployable) : doit récupérer une partie du gain
   via les blocs 13-15 + tête pendant l'annealing — c'est le pont de
   transfert ; `best.pt` et l'export restent jugés là-dessus.

**Critères de passage / d'échec :**

- PASS : en fin de phase oracle, `[EVAL-ORACLE]` delta ≥ +0.10 sur ≥ 2 évals
  consécutives ET sonde [2] montrant ≥ 5 % de décisions changées par
  l'oracle.
- ÉCHEC A : `klSL1` ne décolle pas après ~100 updates → la pression
  d'apprentissage n'existe pas sur les colonnes → plan B.
- ÉCHEC B : `klSL1` décolle, l'oracle est utilisé (sonde [2]), mais
  delta(gamma=1) ne monte pas → le réseau dévie sans profit → problème de
  signal reward (GRP dispo ? `rho` ? `clip-eps` plus petit ?).

## 4. Plan B — supervision dense par labels exacts (si le plan A plafonne)

Principe : l'oracle ne sert pas qu'en ENTRÉE, il sert à FABRIQUER DES LABELS
EXACTS par décision — denses, variance nulle, sans biais d'action. Deux
pertes auxiliaires sur une petite tête conv posée sur le tronc (avec canaux
oracle présents) :

1. **Risque de deal-in par tuile** : y(i,t) = 1 si t complète une main
   adverse tenpai. Les labels sont déjà implémentés dans
   `probe_oracle.exact_dealin_labels` (shanten(main+t) = −1 sur les mains
   fermées reconstruites des plans oracle) — le même calcul côté collector.
   Perte BCE sur les tuiles légales, poids `--aux-coef 0.5` décroissant vers
   0 sur la phase de transition.
2. **Mains adverses** (optionnel) : prédire les 3×34 comptes cachés — force
   le tronc à LIRE les canaux oracle. L'esquisse existe déjà côté RL3
   (labels aux `oh/wt/tp` dans `rl2/advantage.py`).

Effet attendu : la tête aux enseigne aux colonnes+tronc à projeter « danger »
dans l'espace de features que la tête SL sait déjà traduire en discards
prudents (le SL vient de données humaines riches en folds défensifs) → le
comportement défensif apparaît sans attendre le SNR du PG ; le PPO affine
ensuite l'offensif.

Insertion : `OracleCollector._decide` ajoute `tr['danger_exact']` (le
simulateur fournit déjà l'info via `_build_oracle`) ; `OracleRLPolicy` ajoute
une tête aux (conv 1×1 sur la sortie du tronc) ; `ppo_update` ajoute
`aux_coef × BCE(...)` ; `rl2_oracle.train --aux-coef`. ~150-250 lignes + tests.
**Ne pas implémenter avant d'avoir mesuré le plan A** : la sonde [5]
(`grad_risque`) dit déjà si cette perte aura de la traction sur les colonnes.

## 4bis. Plan B IMPLÉMENTÉ (v3) — supervision CE anti deal-in

Implémentation effective (différente de l'esquisse §4, plus simple et plus
directe : pas de tête auxiliaire, la supervision attaque la POLICY elle-même)
— décision motivée par le run lrA (sonde step 220) : PG_defense 1.3e-5 vs
PG_bruit 1.0e-4 sur les colonnes (SNR 1/8), et érosion des colonnes
kaiming std 0.102 -> 0.022 par les pics de beta (0.512) du controller.

- **Labels exacts** : réutilisation de la machinerie RL3 existante —
  `rl2.priv.extract` calcule par décision, sur le VRAI état et AVANT
  l'action, `aux['wt']` = tuiles attendues par un adversaire tenpai
  non-furiten (= deal-in exact ronnable). Furiten géré (pas de faux
  danger), mains à combos ouvertes ignorées (borne basse). Activé par
  `collector.collect_priv` (local) et `cfg['priv_labels']` (workers).
- **Transport** : `AdvantageEstimator(collect_aux=True)` porte `aux` dans
  le batch SANS toucher aux features de baseline (priv reste False).
- **Perte** (`rl2.update.ppo_update(lambda_dealin=...)`) : sur les états
  avec >= 1 tuile deal-in légale ET >= 1 tuile sûre légale, cible =
  π_SL renormalisée sur les tuiles non-deal-in ; perte CE(π ‖ cible)
  ajoutée à la loss PPO. Sur les états où le SL évite déjà le deal-in la
  cible ~ π_SL : le gradient se concentre sur les états à marge. Signal
  dense, variance ~0, et il ne passe QUE par les colonnes oracle (seules
  features distinguant une tuile deal-in exacte). Actif uniquement quand
  gamma = 1 (plans complets) ; lambda auto-désactivé sinon.
- **Controller KL** : `--beta-warmup N` (beta figé à beta-min pendant la
  supervision — elle fait monter klSL1 VOLONTAIREMENT) et `--beta-max`
  (plafonne les pics qui ont érodé les colonnes dans lrA).
- **Fix resume** : la CLI reprend la main sur `lr_current`/`beta_ref_current`
  (bug lrA : `--lr 3e-6` remplacé en silence par 1e-4 du checkpoint →
  klSL0 ×20 et pics de beta). Le mismatch est logué.
- **Fix sonde v3** : NameError `risk_f` supprimé (print redondant hors
  portée dans `[5]`).
- **Métriques [upd]** : `aux=` (CE moyenne sur états supervisés),
  `dirisk=` (taux de deal-in attendu sous la policy courante — doit
  décroître), `ndeal=` (états supervisés dans le batch).
- **Tests** : `rl2_oracle.test_oracle` — 12 tests verts, dont preuve de
  direction (dirisk baisse sous supervision seule) et smoke e2e sur le
  vrai simulateur (labels priv -> batch -> ppo_update).

### Commande de smoke (PowerShell, run NEUF, ~2-3 h)

```powershell
python -m mahjong_ai.rl2_oracle.train `
  --sl-discard checkpoints\sl_unified\discard.pt `
  --sl-frozen checkpoints\sl_unified `
  --grp-checkpoint checkpoints\grp_tonpusen.pt `
  --output-dir checkpoints\rl2_oracle_planB_smoke `
  --reward-mode grp --train-blocks 3 `
  --lr 3e-6 --lr-oracle 3e-4 `
  --beta-ref 0.02 --beta-min 0.001 --beta-max 0.128 --beta-warmup 120 `
  --kl-target 0.01 --target-kl 0.005 `
  --lambda-dealin 1.0 --oracle-init kaiming `
  --oracle-frac 0.35 --transition-frac 0.35 `
  --total-updates 150 --eval-every 50 --eval-games 400 `
  --serve 0.0.0.0:16384 --local-workers 6 --worker-n-envs 16 `
  --min-workers 6 --max-staleness 0 `
  --final-export checkpoints\rl2_oracle_planB_smoke\export\discard.pt
```

(`--lr 3e-6` : valeur du plan A §3 — PAS 1e-4, cf. l'accident lrA ;
kaiming pour donner un signal non nul aux colonnes dès le step 0.)

### Critères de succès du smoke (sonde `python -m mahjong_ai.probe_oracle`
sur `latest.pt`, logs [upd]) :

1. `dirisk=` décroît dès les premières updates (0.017 -> < 0.010) et
   `aux=` décroît ; `ndeal` ~ 10-20 % de n.
2. Sonde [2] : accord top-1 L1 vs L0 <= ~97 % (au lieu de 99.5 %) et
   KL(L1‖L0) >= 0.01.
3. Sonde [4] : top-1 du checkpoint = deal-in exact <= ~3 % des états à
   risque (vs 8.3 %), `dirisk` sonde en baisse.
4. `[EVAL-ORACLE]` : delta devient positif et > `[EVAL0]` — le test qui
   PROUVE que le gain vient de l'oracle.
5. Échec : `aux=`/`dirisk=` stagnent après ~60 updates -> augmenter
   `--lambda-dealin` à 2.0, ou vérifier `ndeal` (labels absents ? si
   `ndeal=0` : `priv_labels` n'atteint pas les workers — vérifier le log
   de lancement).

## 4ter. Bilan au step 250 (v4) — la supervision CE est ANNULÉE par le frein KL

Mesures : sonde v4 sur `planB_lr1e4/latest.pt` (step 250), courbe `[upd]`
121→242 (122 updates, λ=3, lr 1e-4 / lr_oracle 3e-4), evals 150/250.

### Ce qui marche

- **Le PPO seul récupère et dépasse le SL** : EVAL0 +0.000 (upd 150) →
  **+0.026** (upd 250, best_delta) ; EVAL-ORACLE −0.028 → **+0.035**.
  klSL0 contenu à ~0.005 < kl_target 0.01, agree0 0.978-0.980, aucun
  early-stop (klold ≤ 0.0008), ev du critique devenu positif.
- La plomberie reste parfaite (invariant zero-oracle exact, plans non
  triviaux, gel du bloc public intact).

### Ce qui ne marche pas (critères d'échec du §4bis réunis)

- `dirisk` = **0.031 plat** sur 122 updates (pente +2.9e-6/update, t=+0.2) ;
  `aux` = **0.705 plat** ; écart `klSL1−klSL0` = **0.0005 plat** (l'oracle
  ne provoque AUCUNE déviation croissante) ; sonde : accord L1/L0 **99.44 %**,
  KL(L1‖L0)=0.0001, colonnes à l'init (std 0.1024 vs 0.1021), canaux
  individuels KL≈0.
- Écart (EVAL-ORACLE − EVAL0) = +0.009 ≈ bruit : le gain actuel vient du
  PPO, pas de l'oracle.

### Diagnostic chiffré — annulation des forces, PAS un problème de budget

Sonde [5] v4 (nouvelle ligne `grad_CE` = la vraie perte CE × λ, même
construction que `rl2/update.py`) : sous Adam, seule la composante de
SIGNE CONSTANT du gradient déplace un paramètre de façon utile.

| niveau | poussée CE (λ=3) | frein KL (β=0.001) | net |
|---|---|---|---|
| colonnes | 3×1.0e-5 = 3.0e-5 | 5.3e-5 | **−2.3e-5 (frein 1.8:1)** |
| tête | ~2.5e-3 | 1.3e-2 | **−1.1e-2 (frein 5:1)** |

- **Budget Adam disculpé** : lr_oracle 3e-4 × ~1820 pas (130 updates) =
  déplacement possible **0.55/paramètre** (5× le std d'init) ; le mouvement
  mesuré correspond à une marche aléatoire pure (std prédite +0.8 %,
  mesurée +0.3 %). Le plan A avait le mauvais budget ; le plan B v3 a le
  bon budget mais la mauvaise balance des forces.
- Combinaisons efficaces (nets de signe constant) :

| λ \\ β-min | 0.001 | 1e-4 |
|---|---|---|
| 3 | colonnes −0.44, tête −0.81 (actuel : annulé) | colonnes +0.82, tête +0.47 (marges minces) |
| 10 | colonnes +0.47, tête **−0.38** (tête encore annulée) | **colonnes +0.95, tête +0.84** |
| 30 | colonnes +0.82, tête +0.47 | colonnes +0.98, tête +0.95 (PPO étouffé) |

### Décision — relance `--resume` avec 3 changements CLI (upd 250→700)

`--lambda-dealin 10` (au lieu de 3) **ET** `--beta-min 1e-4` (au lieu de
0.001) — les deux sont nécessaires (voir table) — **ET** `--beta-warmup 700`
(beta figé à beta-min pendant TOUTE la phase γ=1 ; le controller ne reprend
qu'à l'anneal 700-1400, où kl_target/beta-max le recadrent). Tout le reste
inchangé. Chaque flag UNE seule fois (la commande précédente avait
`--beta-warmup 300` PUIS `120` : 120 a gagné silencieusement — même classe
d'accident que le double `--lambda-dealin`).

```powershell
python -m mahjong_ai.rl2_oracle.train `
  --sl-discard checkpoints\sl_unified\discard.pt `
  --sl-frozen checkpoints\sl_unified `
  --grp-checkpoint checkpoints\grp_tonpusen.pt `
  --output-dir checkpoints\rl2_oracle_planB_lr1e4 `
  --reward-mode grp --train-blocks 3 `
  --lr 1e-4 --lr-oracle 3e-4 --lambda-dealin 10 `
  --beta-ref 0.02 --beta-min 0.0001 --beta-max 0.128 --beta-warmup 700 `
  --kl-target 0.01 --target-kl 0.005 `
  --oracle-init kaiming `
  --oracle-frac 0.35 --transition-frac 0.35 `
  --total-updates 2000 --eval-every 50 --eval-games 800 `
  --guard-start 250 --guard-delta -0.15 `
  --serve 0.0.0.0:16384 --local-workers 6 --worker-n-envs 16 `
  --min-workers 6 --max-staleness 0 `
  --final-export checkpoints\rl2_oracle_planB_lr1e4\export\discard.pt `
  --resume checkpoints\rl2_oracle_planB_lr1e4\latest.pt
```

### Points de contrôle et critères

- **upd 300 (eval) / ~330 (sonde v4 + courbe)** — SUCCÈS si : `dirisk`
  décroît (≤ 0.028 en tendance), `aux` < 0.700, `klSL1−klSL0` ≥ 0.002,
  sonde [2] accord L1/L0 ≤ 98 %, colonnes hors init, (EVAL-ORACLE −
  EVAL0) ≥ +0.02.
- **upd ~350** — ÉCHEC si `dirisk` ≥ 0.030 ET accord ≥ 99 % : la voie
  end-to-end (colonnes → tronc gelé → tête) est morte même à λ=10 → passer
  à λ=0 (PPO pur : bank les gains EVAL0, la machinerie oracle ne sert plus)
  ou plan C ci-dessous.
- **Dérive à tout moment** — `klSL0` > 0.02 ou EVAL0 < −0.05 : restaurer
  `--beta-min 0.001` (le frein), garder λ=10. Les strikes/rollback/eval
  guard-fou existants protègent déjà le deployable.

### Plan C (esquisse — NE PAS implémenter avant échec constaté à ~350)

Si le tronc gelé ne peut pas apprendre « quelles tuiles complètent une main
tenpai » depuis 4 plans bruts (fonction combinatoire difficile), contourner :
(1) entraîner une tête de DANGER déployable sur les labels exacts `wt`
(réutiliser `rl/train_danger_head.py` : features PUBLIQUES → proba de
deal-in) ; (2) phase γ=1 : injecter le danger EXACT comme canal d'entrée
supplémentaire ; phase γ=0 : le même canal lu par la tête prédite. Le réseau
n'a plus qu'à apprendre « fuire les tuiles à danger élevé » (mapping trivial,
dense), pas le shanten. Le transfert γ=1→γ=0 passe par la tête de danger
supervisée, pas par les colonnes.

### Ce qui ne changera rien (rappels actualisés)

- Prolonger λ=3 tel quel : annulation prouvée sur 122 updates.
- Baisser β-min SANS monter λ (tête à +0.47, marges trop minces).
- Monter λ SANS baisser β-min (tête reste négative jusqu'à λ≈30).
- Monter `lr_oracle` : Adam normalise ; le budget 3e-4 est déjà 30× le
  trunk et disculpé par la sonde v4 — seul le MÉLANGE des pertes change la
  direction des colonnes.

## 5. Bilan au step 600 (v5) — échec B acté ; mesurer la VALEUR de la défense avant tout nouveau chantier

Mesures : courbe `[upd]` 254→601 (348 updates, γ=1.0 constant, β=1e-4
pendant tout le warmup 700 — le controller n'est jamais entré en jeu),
sonde v4 sur `planB_lr1e4/latest.pt` (step 600), evals 300→600 (800 parties
appariées).

### Ce qui est confirmé (critères d'échec du §4ter réunis, et au-delà)

| indicateur | attendu (succès §4ter) | observé 254→601 | verdict |
|---|---|---|---|
| `dirisk` | décroît ≤ 0.028 en tendance | **0.0311 plat** (pente −3.0e-6/upd, t=−1.6 ; 400-600 : +2.2e-6, t=+0.5) | ÉCHEC |
| `aux` | < 0.700 | **0.704 plat** (pente −1.6e-5, t=−1.7) | ÉCHEC |
| `klSL1−klSL0` | ≥ 0.002 | **0.00044** et en légère DIMINUTION (t=−2.9) | ÉCHEC |
| colonnes (sonde) | hors init | **std 0.1063 vs init 0.1021 (+4 % = marche aléatoire)**, accord L1/L0 99.88 %, KL(L1‖L0)=0.0002 | ÉCHEC |
| EVAL-ORACLE − EVAL0 | ≥ +0.02 | **−0.005 en moyenne** (−0.005/−0.008/−0.007/−0.002/−0.036/+0.020/+0.001 sur 7 évals) : l'oracle n'apporte RIEN même en éval | ÉCHEC |

Le seul acquis du run : le PPO seul récupère le SL — EVAL0 −0.034 (300) →
**+0.049 (600, best_delta)**, dans le bruit (IC95 [−0.011, +0.108]).

### Correction du diagnostic — le bilan [5] était le mauvais outil, pas le frein KL

Le §4ter imputait l'immobilité des colonnes à « l'annulation CE × frein KL ».
C'était faux, et les chiffres du step 600 le prouvent :

1. **Le frein KL est innocent** : à β=1e-4 (constante sur toute la courbe,
   warmup 700 non atteint), le frein vaut 5.1e-05 — 7.6× SOUS la poussée CE
   (3.9e-04 à λ=3, ~1.3e-03 à λ=10) même en comparaison statique.
2. **La vraie métrique sous Adam est le SNR inter-batch, pas la RMS
   d'un batch.** Un paramètre ne bouge de façon utile que selon
   `lr × E[g] / RMS(g)` où E[g] est le gradient MOYEN ACROSS les minibatches.
   Le bilan [5] compare des RMS calculées sur UN batch : il surévalue la
   composante « de signe constant » dès que les états se contredisent.
3. **La dérive mesurée donne le SNR directement** : σ² des colonnes
   0.1021² → 0.1063² ⇒ déplacement RMS ≈ 0.029 sur ~8 400 pas × lr 3e-4
   (budget 2.52 si signe constant) ⇒ **|E[g]|/RMS(g) ≈ 0.011**. La
   composante constante du gradient CE sur les colonnes est ~1 % de son
   bruit par batch — le bilan statique la surestimait d'un facteur ~100.
4. **Cause structurelle (défaut §2.1, pas de chemin court)** : « supprimer
   LA tuile deal-in de l'état i » pousse les 3 072 colonnes dans une
   direction quasi orthogonale d'un état à l'autre (plans différents,
   Jacobien du tronc gelé identique) ; seule ~1 % se projette sur une
   direction régressable (« lire le danger dans les plans ») — et le tronc
   figé n'a jamais été entraîné à exposer ces directions. La supervision
   dense fournit les LABELS, pas le CHEMIN.

**Conséquence** : λ=30, lr_oracle ×10, warmup plus long ne changeront rien
(les « ce qui ne changera rien » du §4ter sont confirmés empiriquement).
La sonde v5 affiche désormais ce rapport (dérive/budget) dans son verdict.

### Décision — mesurer la VALEUR de la défense parfaite AVANT le plan C (implémenté v5, zéro entraînement)

Avant de construire le plan C, il reste une question sans réponse : **éviter
les deal-ins exacts améliore-t-il vraiment le rang ?** La sonde [4] donne la
marge (1.8 % des décisions) mais pas l'impact rang ; EVAL-ORACLE ne répond
rien (la policy ignore l'oracle). Le v5 ajoute **EVAL-MASK** : en éval γ=1,
la candidate n'a pas le DROIT de défausser une tuile de deal-in EXACTE
(labels priv `wt` du simulateur, mêmes critères que la supervision : furiten
exclus, mains à combos ouvertes ignorées → borne basse de défense) quand une
tuile sûre légale existe. Le SL de référence n'est JAMAIS masqué. Mêmes
graines que EVAL-ORACLE → comparaison appariée double (EVAL-MASK −
EVAL-ORACLE isole l'effet du masque sur la même policy).

EVAL-MASK est la **borne haute** de ce que le plan C pourrait récupérer : le
plan C apprendra à approcher ce comportement de façon DÉPLOYABLE (tête de
danger), il ne le dépassera pas.

Implémentation v5 (tests `rl2_oracle.test_oracle` : 17 verts, dont smoke e2e
sur le vrai simulateur) :

- `rl2/collector.py` : `play(..., dealin_mask=False)` calcule les labels
  `extract_priv` AVANT chaque décision learner en éval (candidate
  uniquement) ; `_apply_dealin_mask` soustrait les tuiles deal-in des
  logits si ≥ 1 tuile sûre légale existe (garde-fou : on ne masque jamais
  quand il n'y a pas d'alternative) ; compteur `masque=N/D` dans les logs.
- `rl2/evaluate.py paired_eval(..., dealin_mask=)` ; `rl2/dist.py`
  (tâches d'éval portent `dealin_mask`) ; `rl2/worker.py` (applique le
  flag par tâche) → fonctionne en local ET distribué sans changement de
  procédure.
- `rl2_oracle/train.py` : `--eval-dealin-mask` ajoute `[EVAL-MASK]` après
  `[EVAL-ORACLE]` (mêmes graines, rangs SL en cache → coût = parties de la
  candidate seulement) ; `--eval-only` lance les évals sur un checkpoint
  puis sort (cache partagé : SL rejoué une seule fois).

### Commande de mesure (PowerShell, sur le checkpoint step 600, ~10-15 min)

```powershell
python -m mahjong_ai.rl2_oracle.train `
  --sl-discard checkpoints\sl_unified\discard.pt `
  --sl-frozen checkpoints\sl_unified `
  --grp-checkpoint checkpoints\grp_tonpusen.pt `
  --output-dir checkpoints\rl2_oracle_planB_lr1e4 `
  --reward-mode grp --train-blocks 3 `
  --eval-games 1600 `
  --serve 0.0.0.0:16384 --local-workers 6 --worker-n-envs 16 `
  --min-workers 6 --max-staleness 0 `
  --eval-dealin-mask --eval-only `
  --resume checkpoints\rl2_oracle_planB_lr1e4\latest.pt
```

(1600 parties → se ~0.022, résolution ±0.044 à 2σ : suffisant pour les
seuils ci-dessous. Les lignes `[EVAL-MASK 600]`, `[EVAL-ORACLE 600]`,
`[EVAL0 600]` sortent avec les mêmes graines — le delta EVAL-MASK −
EVAL-ORACLE est le chiffre de décision.)

### Arbre de décision après la mesure

- **EVAL-MASK ≥ +0.10** (ou ≥ +0.08 sur les deux deltas vs SL et vs
  EVAL-ORACLE) : la défense parfaite vaut le coup → **plan C** (spec §4ter
  inchangée, prête à implémenter) : tête de danger déployable supervisée sur
  les labels `wt` exacts (réutiliser `rl/train_danger_head.py`), canal
  danger injecté en entrée (γ=1 : `wt` exact ; γ=0 : prédiction de la tête),
  PPO n'a plus qu'à apprendre « fuire le danger élevé » (mapping dense) ;
  les colonnes plans restent en place mais `--lambda-dealin 0`.
- **|EVAL-MASK| ≤ +0.05** : même la défense PARFAITE ne paie pas → abandon
  de la voie défensive : `--lambda-dealin 0` (PPO pur), garder `best.pt`
  (+0.049), arrêter d'investir dans l'oracle.
- **Entre les deux** : relancer la mesure (1600 → 3200 parties) ; si ça
  reste < +0.08, appliquer la branche ≤ +0.05 (le plan C ne récupérera
  qu'une FRACTION de la borne).

Pendant la mesure, STOPPER le run d'entraînement (les workers sont
occupés) : `latest.pt` est sauvé toutes les 20 updates, `best.pt` contient
+0.049.

### Ce qui ne changera rien (rappels actualisés, §5)

- Relancer la supervision CE sur les colonnes à un λ ou lr supérieur : SNR
  mesuré ≈ 1 %, la direction n'est pas régressable à travers le tronc gelé.
- Blâmer le frein KL ou le controller beta : β est resté à 1e-4 toute la
  phase (warmup 700), le frein est 7.6× sous la CE statique et ~100× sous
  le bruit effectif.
- Ré-entraîner plus longtemps la même architecture end-to-end : la dérive
  des colonnes (0.029) est une marche aléatoire d'Adam, pas un apprentissage
  inachevé.

## 6. Ce qui ne changera rien (à ne pas refaire)

- Relancer kaiming1/zero plus longtemps à lr 3e-6 : le budget Adam rend le
  mouvement des colonnes physiquement impossible (~0.03/paramètre au max).
- Augmenter `--games-per-update` : plus de données ne crée pas de pression
  de gradient sur la voie bloquée ; les leviers sont le lr des colonnes et
  les pertes.
- Monter le `--lr` global : détruirait le tronc SL (klSL0 exploserait,
  strikes immédiats).
- Juger la phase 1 par `validate` 10 000 parties : la sonde ([2], [4], [5])
  tranche en quelques minutes ; le validate complet n'a de sens qu'en fin de
  run.

---

## 7. Résultat de la mesure v5c — GO plan C (borne défense = +0.205)

La mesure de la §5 est passée (relance v5c, 3 évals × 1600 parties, mêmes
graines, cache SL partagé ; checkpoint resumé à `updates=60` — proxy
« policy ≈ SL », exactement la question « valeur du masque SUR LE SL ») :

| éval | rank cand | delta | IC95 | identiques | temps |
|---|---|---|---|---|---|
| **EVAL-MASK** (masque défense exacte) | 2.295 | **+0.205** | [+0.154, +0.256] | 0.298 | 1168s |
| EVAL-ORACLE (plans γ=1) | 2.496 | +0.004 | [−0.039, +0.047] | 0.497 | 608s |
| EVAL0 (déployable γ=0) | 2.498 | +0.003 | [−0.039, +0.044] | 0.549 | 688s |

### Lecture

1. **Chiffre de décision** : EVAL-MASK − EVAL-ORACLE = **+0.201** (même
   policy, masque on/off, mêmes graines) ; z = 7.9 sur le delta vs SL, et
   ≥ 5.9 même en comparant les deux évals SANS exploiter l'appariement des
   graines (SE conservateur 0.034). Les DEUX branches du critère §5 sont
   réunies : ≥ +0.10 vs SL (+0.205) ET ≥ +0.08 sur les deux deltas
   (+0.201) → **plan C GO**. Le bas de l'IC95 (+0.154) dépasse déjà le
   seuil : la décision est définitive, une re-mesure ne peut pas la
   renverser.
2. **Ce que vaut la défense parfaite** : `identiques` passe de 0.549
   (EVAL0 ≈ SL : ~99.1 % des décisions identiques) à 0.298 ≈ (1−0.017)^70 :
   le masque force **~1.7 % des défausses** et rapporte **+0.205 de rang
   moyen**. Un levier minuscule en fréquence, majeur en rang — et c'est une
   BORNE BASSE de la défense parfaite (furiten exclus, tenpais à combos
   ouverts ignorés) mais la BORNE HAUTE de ce que le plan C pourra
   récupérer (déployable).
3. **EVAL-ORACLE ≈ EVAL0** (+0.004 vs +0.003) : énième confirmation que la
   policy entraînée ignore les plans oracle — écho exact de la sonde v4/v5
   (accord L1/L0 99.4 %, KL 0.0002). Aucune relance plan B n'est justifiée.
4. **Proxy step-60** : la mesure a été prise sur le checkpoint à 60 updates
   (lr 5e-5 stocké), pas sur le run step-600. C'est un proxy VALABLE (policy
   ≈ SL = la question posée) ; si les checkpoints du run step-600 sont
   encore là (best.pt à +0.049), une re-mesure affine le record sans changer
   la décision. (Note console : avec v5c, la ligne EVAL-MASK doit se
   terminer par `masque=N/D decisions` — si le champ est absent, vérifier
   que le patch v5c est bien posé ; les trois chiffres sont valides dans
   tous les cas.)

## 7bis. Plan C implémenté (v6) — le danger comme canal d'entrée

Principe (§4ter/§5) : ne plus demander au réseau de DÉDUIRE le danger des 4
plans bruts (SNR ~1 %, chemin mort) — lui donner le danger DÉJÀ CALCULÉ
comme 5e canal d'entrée. La lecture « canal haut → éviter la tuile » est un
mapping dense et consistant, apprenable par le PPO SEUL à travers le tronc
figé ; le transfert oracle→déployable passe par la tête de danger supervisée
(`rl/train_danger_head.py`), pas par les colonnes.

Architecture : policy **284 canaux** = 279 publics + 4 plans + 1 danger :

- canal danger par tuile : **γ=1** → labels `wt` EXACTS (`rl2.priv`,
  calculés AVANT chaque décision learner, train comme éval) ; **γ<1** →
  prédiction σ(tête) ; **0<γ<1** → Bernoulli par tuile (exact si tirage<γ) ;
  γ suit le MÊME calendrier Suphx que les plans (`--oracle-frac`/
  `--transition-frac`), donc à γ=0 l'éval EVAL0 EST la condition déployable.
- colonnes plans conservées ; **`--lambda-dealin 0` obligatoire** (la
  supervision CE est obsolète — train.py refuse la combinaison) ;
- `--oracle-init kaiming` recommandé (leçon FIX ORACLE TAKEOFF :
  contribution immédiate que le PG renforce) ; `zero` = départ exact au SL.

Implémentation v6 (`rl2_oracle.test_oracle` : 25 verts, dont smoke e2e train
+ eval-only sur le vrai simulateur) :

- `rl2_oracle/policy.py` : `danger_channel` → `in_channels` 284 ;
  `_append_danger_block` (zero/kaiming) ; checkpoint flag `danger_channel` ;
  reprises 283↔284 gérées (283→284 : colonne danger muette ; 284 sans
  `--danger-head` : refus propre) ; `export_visible` inchangé.
- `rl2_oracle/collector.py` : `DangerPredictor` (tête chargée sur le tronc
  SL EXACT `policy.sl_net`, garde-fou arch + `trunk_source`),
  `compose_oracle_observation(..., wt, pred, danger_channel)`, `_decide`
  batché ; `rl2/collector.py` : extraction refactorée en hook
  `_pre_decision_labels`/`_need_danger_labels` (même couture que le masque
  v5) → `req['_wt']` en train γ>0 ET en éval γ>0.
- `rl2_oracle/train.py` : `--danger-head` (charge + files/cfg distribués,
  `rl2/worker.py`), `_deployment_batch` sur `policy.in_channels`, bannière
  `[plan C]`.
- `probe_oracle.py` : `--danger-head` → [1] std colonne danger, [3] canal 4,
  **[2bis]** usage du canal (accord wt-vs-zero = MÉTRIQUE CLE), transfert
  (accord wt-vs-pred), qualité tête sur-policy (p(deal-in) deal-in vs sures).

### Étapes de lancement (dans l'ordre)

**Étape 1 — dump supervisé sur le champ rl2 (lookahead OFF)** :

```powershell
py -3.14 -m mahjong_ai.rl.dump_danger_data `
  --sl-discard checkpoints\sl_unified\discard.pt `
  --sl-frozen checkpoints\sl_unified `
  --out checkpoints\danger_data_rl2 `
  --games 4000 --chunk-size 32 --seed 777 --no-compute-lookahead
```

~1.5-2 h GPU (4× plus rapide sans lookahead). POURQUOI un nouveau dump : les
shards du plan danger d'origine ont été pris AVEC les 80 canaux lookahead
(conditions de l'ancienne éval), alors que le champ rl2 (et le plan C) tourne
`compute_lookahead=False` — la tête et le déploiement doivent voir la MÊME
distribution d'entrées. Ne PAS réutiliser un ancien `checkpoints\danger_data`
ni re-entraîner dessus : mismatch garanti sur 80 canaux.

**Étape 2 — tête danger sur le tronc sl_unified** :

```powershell
py -3.14 -m mahjong_ai.rl.train_danger_head `
  --data checkpoints\danger_data_rl2 `
  --sl-discard checkpoints\sl_unified\discard.pt `
  --out checkpoints\danger_head_unified --epochs 5
```

PORTE inchangée : AUC ≥ 0.75 ET ≥ plancher unseen + 0.05 (sinon étendre le
dump `--shard-offset` +4000 parties avant de statuer). La sortie imprime
aussi swap_ok/faux_swap par Δ. Le chemin du tronc source est enregistré
(`trunk_source`) et revérifié par `DangerPredictor` au lancement du run.

**Étape 3 — patch + tests** : `git apply plan_c_danger_v6.patch` depuis la
racine (base = v5b+v5c), puis `python -m mahjong_ai.rl2_oracle.test_oracle`
(25 verts) et `python -m mahjong_ai.test_rl2`.

**Étape 4 — run plan C (commande complète)** :

```powershell
python -m mahjong_ai.rl2_oracle.train `
  --sl-discard checkpoints\sl_unified\discard.pt `
  --sl-frozen checkpoints\sl_unified `
  --grp-checkpoint checkpoints\grp_tonpusen.pt `
  --output-dir checkpoints\rl2_oracle_planC `
  --reward-mode grp --train-blocks 3 `
  --danger-head checkpoints\danger_head_unified\danger_head.pt `
  --lambda-dealin 0 `
  --oracle-init kaiming `
  --lr 1e-4 --lr-oracle 3e-4 `
  --beta-ref 0.02 --beta-min 0.0001 --beta-max 0.128 --beta-warmup 300 `
  --kl-target 0.01 --target-kl 0.005 `
  --oracle-frac 0.35 --transition-frac 0.35 `
  --total-updates 1200 --eval-every 50 --eval-games 800 `
  --eval-dealin-mask `
  --guard-start 150 --guard-delta -0.15 `
  --serve 0.0.0.0:16384 --local-workers 6 --worker-n-envs 16 `
  --min-workers 6 --max-staleness 0 `
  --final-export checkpoints\rl2_oracle_planC\export\discard.pt
```

Run NEUF (dossier vide). Calendrier γ sur 1200 updates : γ=1 jusqu'à ~420,
γ=0 à partir de ~840. Chaque flag UNE fois (leçon §4ter).

### Points de contrôle et critères

- **sonde ~upd 100-150** (`python -m mahjong_ai.probe_oracle --checkpoint
  checkpoints\rl2_oracle_planC\latest.pt --sl-discard
  checkpoints\sl_unified\discard.pt --danger-head
  checkpoints\danger_head_unified\danger_head.pt`) : SUCCÈS si [2bis]
  accord wt-vs-zero ≤ ~97 % et KL(wt‖zero) ≥ 0.01 (le réseau LIT le canal —
  contrairement aux plans plafonnés à 99.4 %/0.0002) et std colonne danger
  en croissance ([1]). ÉCHEC si accord ≥ 99 % après ~150 updates → plan
  C-bis ci-dessous.
- **[EVAL-ORACLE] (γ=1 : danger exact + plans)** : ≥ +0.05 vers upd ~200.
  C'est la preuve que le mapping dense fonctionne — le même chiffre restait
  à −0.005±0.02 sur TOUT le plan B.
- **[EVAL0] (γ=0 : prédiction tête — DÉPLOYABLE)** : croît pendant l'anneal ;
  cible ≥ +0.10 (≈ la moitié du plafond +0.205) en fin de run. Le garde-fou
  strikes/rollback existant protège (guard-start 150).
- **Échec** : EVAL-ORACLE(γ=1) ≈ 0 à ~250 updates → le réseau refuse même
  le mapping dense → **plan C-bis** : injecter la tête NON PAS en canal
  d'apprentissage mais en MASQUE de logits déployable (blend
  « logit − λ·p » de l'ancienne étape 3, appliqué au champ rl2, λ sweep
  court sur l'éval appariée) — moins puissant (aucun apprentissage du
  contexte) mais sans apprentissage du tout.

### Ce qui ne changera rien (rappels actualisés, §7)

- Relancer un plan B (CE sur les colonnes) à λ ou lr quelconques : SNR ~1 %
  mesuré (§5), la borne du plan B est dépassée par la mesure v5c (+0.205
  pour 1.8 % des défausses — le signal existe, c'est la VOIE qui manquait).
- Ré-entraîner la tête sur les ANCIENS shards (lookahead ON) : mismatch
  train/déploiement garanti sur les 80 canaux.
- Monter `--lambda-dealin` avec `--danger-head` : refusé par train.py (v6).

## 7ter. v6.1 — lecture de la sonde upd 100, plan C-bis prêt, outillage 284

### Lecture de la sonde `--danger-head` à upd 100 (12 parties réelles, 784 décisions)

1. **CORRECTION D'ABORD** : l'attente kaiming imprimée par la sonde [1] était
   FAUSSE en v6.0 — elle calculait `fan_in = n_extra*3 = 15` (attente unique
   ~0.0913) alors que le code d'init pose le kaiming PAR BLOC tronqué :
   plans `adapt_in_channels` sur (C,4,3,1) → fan_in 12 → **std attendue
   0.1021** ; danger `_append_danger_block` sur (C,1,3,1) → fan_in 3 →
   **std attendue 0.2041**. Corrigé dans la sonde v6.1 (attentes par bloc +
   verdict dédié).
2. **Relecture de VOTRE sortie upd 100 avec les attentes correctes** :
   - plans std 0.1020 ≈ init 0.1021 : inchangées (cohérent : elles ne sont
     toujours pas lues, écho des 99.4 %/0.0002 du plan B) ;
   - danger std 0.2144 ≈ init 0.2041 (+5 %) : la colonne est **à son
     départ**, le « 2.3× l'attente » du probe v6.0 n'était PAS une preuve
     de croissance — c'était le bug d'attente. À upd 100, [1] est NEUTRE
     (ni succès ni échec) : à lr_oracle 3e-4 et ~1 400 pas, un déplacement
     perceptible des colonnes n'est pas attendu avant plusieurs centaines
     d'updates ;
   - bloc public bit-identique au SL (max|diff|=0) : GEL OK, aucun risque
     de fuite sur les colonnes visibles ; |w|<1e-6 = 0 : aucune colonne
     morte ; derive 1.55e-01 : les blocs PPO travaillent normalement.
3. **Les critères de décision ne changent PAS** (§7bis) : c'est [2bis]
   (accord wt-vs-zero ≤ ~97 %, KL(wt‖zero) ≥ 0.01) et **EVAL-ORACLE(γ=1)
   ≥ +0.05 vers upd ~200** qui tranchent — std de colonne n'a jamais été
   un critère. best_delta=0.016 à upd 100 est normal (la métrique best est
   EVAL0/déployable ; le run ne mesure le mapping dense qu'à travers
   EVAL-ORACLE tous les 50 upd).
4. **Rappel des jalons** : sonde ~upd 150-200 ([2bis] + [1] tendance) ;
   EVAL-ORACLE ≥ +0.05 à ~upd 200 ; ÉCHEC si EVAL-ORACLE ≈ 0 à ~upd 250
   → **plan C-bis ci-dessous** (prêt, zéro apprentissage).

### Plan C-bis implémenté (v6.1) — le blend décode, prêt à pivoter

Principe (§7bis) : si le réseau refuse le mapping dense, on n'insiste PAS
— on injecte la tête danger NON PAS en canal d'apprentissage mais en
**masque de logits déployable** : `score = logit − λ·p_danger`, appliqué
UNIQUEMENT aux tuiles légales à ≤ τ du top-1 (quasi-égalités). Hors
quasi-égalité l'argmax est inchangé : le dommage au niveau de jeu est
borné par construction, et le plafond reste le masque parfait (+0.205).
**Zéro apprentissage** : la policy reste ce qu'elle est (SL ou rl2, 279/
283 canaux) — le pivot ne réentraîne RIEN, un sweep de quelques dizaines
de minutes suffit.

Implémentation v6.1 :

- `rl2/collector.py` : point d'accroche `_apply_danger_blend` (no-op dans
  la base, appelé juste après le masque v5) ;
- `rl2_oracle/collector.py` : `set_danger_blend(λ, τ)` (arme/désarme, reset
  des stats), prédictions posées sur les obs PUBLIQUES 279 AVANT
  composition (`req['_blend_p']`), rerank + compteurs
  `_blend_stats {'decisions','swaps'}` ; no-op sur le SL de référence ;
- `rl2_oracle/train.py` : `--cbis-head danger_head.pt` (exclusif avec
  `--danger-head` — avec le canal 284 la policy lit DÉJÀ le danger, le
  blend le compterait deux fois ; exige `--eval-only` et `--danger-blend`),
  `--danger-blend 1,2,4,8` (un bras par λ), `--danger-blend-tau 2.0` ;
  en `--eval-only` le plan devient baseline EVAL0 + un EVAL0-CBIS par λ,
  MÊMES graines (rangs SL joués une seule fois) ;
- tests : 25 → **31 verts** (math du blend + stats, bit-identité p=0,
  portes CLI, export plan C, chargement sniffer 284 + shim tronc,
  attentes kaiming par bloc).

### Commande du sweep C-bis (PowerShell, ~30-60 min GPU)

Sur le SL de départ (pas de --resume ; la policy = SL exact, colonnes
oracle muettes) — c'est le pivot par défaut :

```powershell
python -m mahjong_ai.rl2_oracle.train `
  --sl-discard checkpoints\sl_unified\discard.pt `
  --sl-frozen checkpoints\sl_unified `
  --output-dir checkpoints\cbis_sweep `
  --cbis-head checkpoints\danger_head_unified\danger_head.pt `
  --danger-blend 1,2,4,8 `
  --eval-games 800 --eval-only
```

(Bras supplémentaires possibles : `--danger-blend 0.5,1,2,4,8,16` ;
τ reste 2.0, la valeur du sweep SL d'origine. La baseline EVAL0 est jouée
automatiquement en tête de sweep sur les mêmes graines.)

Lecture : `gain_vs_EVAL0` est le chiffre de décision. Retenir λ si
swaps ≥ ~0.5 % des décisions (sinon le blend ne fait rien) ET
gain_vs_EVAL0 > 0 ; le mieux est attendu entre λ=2 et λ=8 (p ∈ [0,1],
logits de l'ordre de ±3). Plafond réaliste : une fraction du +0.205 du
masque parfait — le blend ne voit pas le contexte, il ne rerank que les
quasi-égalités. Si TOUS les λ régressent : le SNR de la tête à ce seuil
est insuffisant, rester sur le meilleur checkpoint rl2 sans blend.

### Outillage 284 (v6.1) — sniffer réparé, export déployable

- **sniffer_suphx.py** : un checkpoint plan C (config `in_channels=284` ou
  largeur 284 de `input_conv.weight`) est chargé tel quel — plus d'erreur
  « 283 vs 284 » (adapt_in_channels ne connaît que {268,272,279,283}).
  `run_all_heads` compose le 5e canal : 4 plans à zéro + canal danger =
  σ(tête(tronc SL(obs 279))), via la variable d'environnement
  `DANGER_HEAD_PATH` ; sans elle, canal à zéro avec UN avertissement
  (policy déployée sans défense). Le tronc SL est servi par un shim
  (`TrunkZeroPad`, rl2_oracle/collector.py) : les 5 colonnes
  supplémentaires reçoivent des entrées nulles → features EXACTEMENT
  égales au tronc SL (colonnes publiques figées + BN eval, testé).
- **--final-export-c** (train.py, exige --danger-head) : artefact plan C
  DÉPLOYABLE (arch 284 intacte, flag danger_channel, chemin de la tête
  enregistré, `export='plan_c'`) — le complément de --final-export qui
  reste un SL pur 279 (plans+danger tronqués). Un checkpoint plan C peut
  être exporté en les deux formats à la fin du run.
- **sonde [1] corrigée** (attentes kaiming par bloc + verdict dédié plan C).

### Ce qui ne changera rien (rappels actualisés, §7bis)

- Chercher la « lecture » du canal danger dans le std de colonne : à init
  kaiming le std PART de 0.2041 — seul le [2bis] et EVAL-ORACLE comptent.
- Blender par-dessus le canal 284 : refusé par train.py (double comptage
  du danger).
- Re-blender l'ANCIEN sweep SL (danger_blend_sweep, lookahead ON) : les
  conditions de l'éval ont changé ; le sweep C-bis ci-dessus est le
  protocole à jour (champ rl2, lookahead OFF, obs 279).

## 8. plan D (v6.2 + v6.2b) — masque dur décode par la tête, ZÉRO apprentissage

### Principe

Verdict plan C : mécanisme bloqué côté transfert tête→canal déployable
(EVAL0 ≈ +0.05, EVAL-ORACLE − EVAL0 = +0.100±0.039 : le tronc SAIT lire les
labels exacts, c'est le canal déployable qui ne porte rien). Plan D : ne pas
apprendre du tout — calquer EVAL-MASK au DÉCODE avec les PRÉDICTIONS de la
tête : tuiles p_tête > θ interdites quand une tuile légale reste sous θ.
Policy inchangée, un seuil θ à balayer (plafond exact-labels mesuré :
+0.288 vs EVAL0 sur planC/best).

Implémentation v6.2 : `rl2/collector.py` hook `_apply_danger_mask` (no-op
base), `rl2_oracle/collector.py` `set_danger_mask(θ)` + `_dmask_stats
{'decisions','applied'}` (prédictions sur obs publiques 279 AVANT
composition, garde-fou EVAL-MASK conservé, no-op sur le SL de référence),
`train.py --danger-mask θ1,θ2,...` (exige --eval-only + --danger-head,
exclusif avec --cbis-head ; un bras EVAL0-DMASK par θ, mêmes graines que
EVAL0, cache SL partagé).

### v6.2b — sweep distribué (--serve)

Le θ est un état du collector : sans plomberie, les bras DMASK seraient des
no-op silencieux en --serve (le worker joue sur SON collector). v6.2b
reproduit le chemin v5c du dealin_mask : `RemoteCollector.set_danger_mask(θ)`
→ champ `danger_mask` dans chaque tâche d'éval candidate (les tâches ref le
portent à 0 : SL jamais masqué) → `worker.py` pose `set_danger_mask(θ)` par
tâche et remonte `_dmask_stats` au 1er épisode → `trim_episode` le
laisse passer → `RemoteCollector` agrège dans `_dmask_stats` → la ligne
`[EVAL0-DMASK ...]` affiche `masque=N/D` même distribué. Tests : 34 verts.

### Commande du sweep (PowerShell, sur planC/best = step 950, ~20-40 min)

STOPPER tout run d'entraînement d'abord (workers occupés, port 16384).
Jeu de flags complet du run (leçon §4ter) ; --eval-only sort après les évals
(patch fix_eval_only_return) ; --eval-games 1600 (se 0.022) :

```powershell
python -m mahjong_ai.rl2_oracle.train `
  --sl-discard checkpoints\sl_unified\discard.pt `
  --sl-frozen checkpoints\sl_unified `
  --grp-checkpoint checkpoints\grp_tonpusen.pt `
  --output-dir checkpoints\planD_sweep `
  --reward-mode grp --train-blocks 3 `
  --danger-head checkpoints\danger_head_unified\danger_head.pt `
  --lambda-dealin 0 `
  --oracle-init kaiming `
  --lr 1e-4 --lr-oracle 3e-4 `
  --beta-ref 0.02 --beta-min 0.0001 --beta-max 0.128 --beta-warmup 300 `
  --kl-target 0.01 --target-kl 0.005 `
  --oracle-frac 0.35 --transition-frac 0.35 `
  --total-updates 1200 --eval-every 50 `
  --eval-games 1600 --eval-dealin-mask `
  --guard-start 150 --guard-delta -0.15 `
  --serve 0.0.0.0:16384 --local-workers 6 --worker-n-envs 16 `
  --min-workers 6 --max-staleness 0 `
  --danger-mask 0.3,0.4,0.5,0.6,0.7 `
  --eval-only `
  --resume checkpoints\rl2_oracle_planC\best.pt
```

### Lecture (lignes [EVAL0-DMASK seuil=θ 950])

- `gain_vs_EVAL0` = chiffre de décision (mêmes graines que la baseline) ;
  retenir θ si gain > 0 avec IC95 excluant 0 ET `masque=applied/decisions`
  ≥ ~0.3 % (sinon le masque ne fait rien).
- Références sur les mêmes graines : `[EVAL-MASK]` (plafond exact-labels,
  son gain_vs_EVAL0... à lire via delta vs EVAL0) et `[EVAL0]` ; la part du
  plafond récupérée = gain(θ) / gain(EVAL-MASK).
- `masque=0/N` sur TOUS les θ → tête trop peu confiante à ce seuil :
  re-balayer plus bas (`--danger-mask 0.15,0.2,0.25,0.3`).
- θ bas avec applied > ~10 % ET gain négatif → faux positifs de la tête
  coûteux : le SNR de la tête ne soutient pas le masque dur → rester sur
  le meilleur EVAL0 sans masque (voie défensive close).
