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

## 5. Ce qui ne changera rien (à ne pas refaire)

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
