# RL3 — apprendre sous bruit extrême : signaux privilégiés + tâches auxiliaires

Couche **additive** sur RL2 : tous les drapeaux sont OFF par défaut et, drapeaux
off, le comportement est identique à RL2 (les 17 tests rl2 et les tests distribués existants passent inchangés).

## 1. Le problème, chiffré

D'après tes logs : écart-type du retour d'une manche `G.sd` ≈ 7, alors qu'une
défausse change l'espérance de ~0.01–0.1 point. Rapport signal/bruit par
décision ≈ 1/100 à 1/1000 ; il faudrait ~10^4–10^6 échantillons **par
comparaison d'actions** pour la voir. Un gradient de politique Monte-Carlo ne
peut donc pas, à ton échelle (≈ 100 parties / update), *construire* une
représentation : il ne peut qu'ajuster à la marge une représentation déjà bonne.
C'est cohérent avec le plateau ~2.4 et avec Suphx, qui a eu besoin de ~1.5 M
parties par agent pour ses gains.

Et la chance ne se soustrait pas facilement : la meilleure réduction de variance
publiée pour l'**évaluation** au Mahjong est de **14 %** (Ogami, Amano, Nara,
Tsuruoka, IPSJ 2023 ; prolongée par la thèse MJ-DLVAT, 2025), contre ~30× rapporté
en poker pour AIVAT (arXiv 2605.30094). Ne pas attendre de miracle d'un baseline.

**Conséquence de conception** : (a) sortir l'apprentissage de représentation du
signal bruité, (b) réduire ce que le signal bruité doit enseigner, (c) ne gagner
que des variances *sans biais*.

## 2. Ce que dit la littérature (et ce que fait ce patch)

| Idée | Source | Statut ici |
|---|---|---|
| Tâches auxiliaires denses | UNREAL (Jaderberg 2017, arXiv 1611.05397) ; Mortal : perte de rang final auxiliaire (poids 0.2 d'après les notes de lecture du code) | **Implémenté** (`auxiliary.py`) |
| Labels cachés du simulateur comme supervision (belief) | Belief-grounded networks (cités par Baisero & Amato) ; VLOG (Han et al., ICLR 2022, testé sur Mahjong) | **Implémenté** sous forme simple (supervisé, pas variationnel) |
| Critique/baseline à information privilégiée | PerfectDou (arXiv 2203.16406) ; Suphx (oracle) | **Implémenté** comme *features de baseline* (`priv.py`) |
| Biais des critiques asymétriques | Baisero & Amato 2022 (arXiv 2105.11674) : critique d'**état seul** biaisé ; **historique+état** non biaisé. Lambrechts et al. 2025 (arXiv 2509.26000) : tout signal privilégié convient s'il est joint à l'historique | **Respecté** : features = f(obs, état caché à l'instant t), jamais de l'action |
| Corrections de chance (AIVAT) | Burch et al. 2018 (arXiv 1612.06915) | Non implémenté : gain démontré faible au Mahjong (14 %) |
| RL hors ligne sur logs humains (DQN + CQL) | Mortal (Equim-chan) ; Suphx pour la récompense GRP | **Non implémenté** — voir §6 |
| Garde-fous : région de confiance, ancre SL, CRN/duplicate | AlphaStar (KL vers humain) ; PEGASUS ; déjà dans RL2 | Déjà là, réutilisés |

## 3. Conception

```
blocs gelés (SL)  |  blocs REP (K)             |  blocs PPO (train_blocks) + tête
------------------+----------------------------+---------------------------------
aucun gradient    |  gradient AUXILIAIRE seul  |  gradient PPO (bruité) + KL-SL
                  |  + distillation KL         |
```

* **Têtes auxiliaires** lisent les features à la sortie des blocs REP. Cibles
  (exactes, denses, sans chance future) : `oh` mains concélées des 3 adversaires,
  `wt` tuiles attendues par un adversaire tenpai non furiten (= `_danger_labels`),
  `tp` adversaire tenpai, `rk` rang final (bruité → poids faible).
* **Les blocs REP ne reçoivent jamais le gradient PPO** (ils sont dans le
  préfixe `no_grad` de `RLPolicy`) : rôles séparés, le bruit PPO ne peut pas
  les abîmer. Testé bit à bit (T4).
* **Préservation du comportement** : pendant l'étape REP, perte
  `aux_weight·L_aux + rep_kl·KL(π_avant ‖ π_après)` avec arrêt anticipé si la
  KL dépasse `1.5·rep_kl_max`. La représentation s'enrichit sans que la politique
  dérive ; PPO décide ensuite s'il exploite la nouvelle information.
* **Échauffement** (`--aux-warmup`, défaut 10 updates) : seules les têtes
  apprennent, tronc intact. Elles sont initialisées au taux de base (biais =
  logit du taux de base) pour ne pas envoyer de gradient énorme au tronc.
  Cette phase est aussi une **sonde linéaire** : elle mesure ce que le SL encode
  *déjà* de l'état caché.
* **Baseline informée** (`--priv-baseline`) : 8 features dérivées de l'état caché
  (nb d'adversaires tenpai, plus petit shanten adverse, tuiles attendues,
  types dangereux en main, part de défausses dangereuses, existence d'une
  défausse sûre, nb de dama…) ajoutées à la baseline ridge. Sans biais (cf. §2).
  Coût ~1 ms/décision.

### La métrique qui n'est pas noyée dans le bruit

`aux[oh=… wt=… tp=… rk=…]` dans les logs = **gain** = `1 − perte/perte_prior`,
mesuré sur le batch **frais avant tout apprentissage dessus** (hors-échantillon),
où `perte_prior` = prédicteur constant au taux de base glissant (EMA des batchs
précédents). C'est la fraction d'incertitude sur l'état caché que le tronc
retire. Contrairement à `delta_rank ± 0.04`, elle bouge nettement en quelques
dizaines d'updates. `n/a` = trop peu de positifs dans le batch pour conclure.
`klT` = KL réelle avant/après l'étape REP ; `rd` = dérive relative des blocs REP ;
`W` = échauffement ; `*` = étape arrêtée par `--rep-kl-max`.

## 4. Protocole conseillé

```bat
:: 0. baseline informée seule (gratuit) : regarder ev= dans les logs vs avant
python -m mahjong_ai.rl2.train <tes options habituelles> --priv-baseline

:: 1. SONDE : têtes seules sur tronc gelé (~20 updates) -> que sait déjà le SL ?
python -m mahjong_ai.rl2.train <...> --aux-weight 1 --rep-blocks 0 --aux-warmup 999

:: 2. ENRICHISSEMENT : blocs REP entraînés par l'auxiliaire
python -m mahjong_ai.rl2.train <...> --aux-weight 1 --rep-blocks 3 ^
    --aux-warmup 10 --rep-lr 3e-6 --rep-kl 1.0 --rep-kl-max 0.005
```

Lecture : en 1, `wt`/`tp` plafonnent à un gain g0. En 2, il faut voir le gain
monter **au-dessus de g0** sans que `klSL`, `agree` ni l'EVAL se dégradent. Si le
gain ne monte pas : `--rep-lr` ×3, ou `--rep-blocks` +2. Si `*` apparaît presque
tout le temps : `--rep-kl-max` trop strict ou `--rep-lr` trop haut. Critère
d'arrêt honnête : gain auxiliaire qui monte **et** delta_rank non significativement
négatif ; ne pas conclure sur le seul delta_rank (±0.04).

Mode distribué : inchangé (`--serve`/`--local-workers`) ; les labels sont
capturés côté workers et les blocs REP sont synchronisés avec les poids.
Checkpoints : `latest.pt`/`best.pt` portent en plus `aux`/`aux_cfg` ; l'export
(`rl2.export`) reste un `SuphxModel` standard (blocs REP inclus, têtes écartées).

## 5. Limites — à lire

* **Aucune preuve de gain de force.** Validé : mécanique, isolation des
  gradients, absence de gain fantôme, non-régression (tests). Non validé :
  que le jeu *s'améliore*. Les tests tournent sur de petits réseaux aléatoires
  (CPU) ; la métrique de gain doit être lue sur ton vrai SL.
* Enrichir la représentation ne change le jeu que si les blocs PPO savent
  s'en servir : l'effet, s'il existe, passera par PPO, donc lentement.
* La baseline informée peut très bien rester proche de 0 d'EV (cf. 14 %).
* `rk` est un label par partie (fortement corrélé entre décisions d'une même
  partie) : mesure bruitée avec peu de parties/update.

## 6. Étapes suivantes, par levier décroissant

1. **Mettre les mêmes labels dans le SL.** Les logs Tenhou contiennent les mains
   de tous les joueurs : `oh/wt/tp` y sont gratuits, à l'échelle de 50 M
   décisions, très au-delà de ce que le RL peut générer. Il faut ajouter ces
   labels dans `mjai_parser` (re-parse du cache) et des têtes auxiliaires dans
   `train_unified_sl`. C'est probablement le plus gros gain de représentation.
2. **RL hors ligne façon Mortal** (DQN + CQL + rang auxiliaire sur logs humains,
   récompense GRP) : exige un cache avec retours/transitions suivantes.
   Mise en garde de l'auteur de Mortal : les méthodes hors ligne sont
   inadaptées aux données auto-générées.
3. **Oracle guiding variationnel (VLOG)** : plus puissant que l'auxiliaire
   supervisé, mais casse l'invariant « politique = SL au pas 0 ».
4. Étendre RL à riichi/appels (Suphx ne fait du RL que sur discard).
