# RL2 — fine-tuning RL d'un SL discard **sans dérive**

Nouveau pipeline (`mahjong_ai/rl2/`) écrit de zéro. Il réutilise uniquement le
moteur de jeu (`GameEnv`), le GRP et les têtes SL figées ; tout le reste
(policy, collecte, avantages, update, évaluation, garde-fou) est neuf.

## 1. Pourquoi l'ancien RL dégradait le SL (lecture du code + de vos propres notes)

Je n'ai pas vos checkpoints ni vos logs : ce qui suit vient du code de
`mahjong_ai/rl/` et des commentaires du dépôt (ANALYSE_RL.md, patches v10-v22).

1. **Aucun frein effectif à la dérive.** Défauts de `rl/train.py` :
   `--lr 1e-4` sur les ~7 M paramètres, `--kl-coef 0.0`, `--target-kl 0.0`
   (early-stop désactivé), 4 epochs. Seul le clip PPO (0.2 *par échantillon*)
   limite le pas, ce qui autorise ~0.02 de KL **par update** (vos notes sur
   `rl_nooracle_v1` : « kl~+0.02 PAR update, 3856 updates »).
2. **Gradient quasi-pur bruit + optimiseur invariant d'échelle.** Vos mesures :
   99 % de la variance du reward est de la chance inter-manches, EV du critic
   ≈ 0. Or `compute_advantages` normalise **chaque batch** par son écart-type
   et Adam normalise le gradient : même un batch sans aucun signal produit un
   pas de taille constante dans une direction aléatoire → marche aléatoire dans
   l'espace des poids autour d'un optimum SL étroit = dégradation monotone.
3. **Canaux oracle dans la policy.** 4 canaux ajoutés, init Kaiming×0.25 :
   en phase 1 (γ=1) la policy diffère du SL dès le pas 0 (l'accord « = 1.000 »
   de `sl_agreement` n'est vrai qu'avec oracle nul), puis la phase 2/3 retire
   l'information qu'elle a appris à exploiter → décalage train/déploiement.
4. **Critic profond sur ~2 000 cibles distinctes** (`G_t` constant par manche) :
   il mémorise (cfit 0.10→0.02, EV −0.44 dans vos notes v2.2), donc la baseline
   critic ajoute de la variance ; le repli batch-mean fait tourner « v1 + KL ».
5. **Désaccord échantillonnage / déploiement.** Le siège RL joue en
   échantillonnant T=1 contre des SL en argmax, puis on déploie en argmax : le
   gradient contient une grosse composante « devenir plus déterministe »,
   sans rapport avec le niveau de jeu.
6. **Mesure de progrès trop bruitée** : mean_rank sur 400 parties = ±0.11 (IC95)
   — impossible de distinguer une dégradation lente d'un progrès.

## 2. Ce que fait rl2

| Problème | Réponse |
|---|---|
| Policy ≠ SL au pas 0 | Même archi, **mêmes 279 canaux**, pas d'oracle : KL=0, accord 100 % au départ (test T1). Export = simple copie. |
| Dérive libre | **Tronc gelé**, seuls les `--train-blocks` derniers blocs + tête s'entraînent (défaut 3 → ~1.2 M de paramètres au lieu de 6.7 M) ; **BN toujours en eval** (stats jamais touchées, test T2). |
| Pas non borné | LR 3e-6, PPO-clip 0.1, **early-stop à 1.5×target_kl** (0.003), `--epochs 2`. |
| Pas d'ancre | **Pénalité KL(π‖SL) exacte** (34 actions) dont le coefficient s'adapte pour tenir `--kl-target` 0.01 : la policy reste dans une boule autour du SL. |
| Normalisation par batch | Avantages divisés par un écart-type en **moyenne mobile** : un batch de bruit donne un petit gradient. |
| Critic mémorisant | **Baseline ridge** (forme close, ~170 features polynomiales : contexte de manche + shanten/riichi/mur/dora), ajustée sur le passé et appliquée au batch frais → l'EV affichée (`ev=`) est honnête. Dépend de l'état seulement → gradient non biaisé. |
| Sampling ≠ argmax | La policy EST softmax(logits/T) (`--temperature 0.8`) : on échantillonne, optimise et mesure la KL sur la même loi. |
| Évaluation bruitée | **Évaluation appariée** vs SL : mêmes graines (le moteur n'utilise son RNG que pour la donne), mêmes sièges, adversaires SL déterministes → mêmes donnes, différence de rang partie par partie. Candidat == SL ⇒ delta = 0 exactement (test T7). |
| Divergence silencieuse | **Garde-fou** : si `delta + 2·SE < 0` (significativement pire que le SL) → rollback sur `best`, reset Adam, LR/2 ; 3 strikes → arrêt. `best.pt` n'existe que si un candidat a battu le SL. |

Rewards : delta GRP par manche + **correction terminale** (Σ rewards = reward
de rang vrai, test T3). `--rho 0` (manche seule, conforme au papier et à votre
mesure « les manches futures sont du bruit »).

## 3. Utilisation

```bash
python -m mahjong_ai.rl2.train \
    --sl-discard checkpoints/sl_tonpusen_light/discard.pt \
    --sl-frozen  checkpoints/sl_tonpusen_light \
    --grp-checkpoint checkpoints/grp_tonpusen.pt \
    --output-dir checkpoints/rl2_run1 \
    --n-envs 16 --games-per-update 96 --total-updates 2000 \
    --eval-every 20 --eval-games 400 \
    --final-export checkpoints/rl2_run1/export      # dossier format SL
```

Reprise : `--resume checkpoints/rl2_run1/latest.pt` (le SL de départ reste
l'ancre KL et la référence d'évaluation).

### Lire les logs
```
[upd  37] n=6811 rk=2.41 G.sd=6.9 ev=+0.04(ridge) klold=0.0021 klSL=0.0094
          agree=0.972 H=1.31 clip=0.03 gn=0.4 steps=26 beta=0.1 drift=3.1e-03
[EVAL 40] rank cand=2.470 SL=2.502  delta=+0.032+-0.021 identiques=0.61
```
* `klSL` doit rester ≲ `--kl-target` ; `agree` (accord top-1 avec le SL) ne doit
  pas s'effondrer (< 0.90 = trop loin) ; `H` ne doit pas tomber < ~0.5.
* `ev` : fraction de variance retirée par la baseline (honnête, hors-échantillon).
* `delta` (> 0 = mieux que le SL) ± SE : **la seule vraie mesure de progrès**.
  `rk=` pendant l'entraînement est bruité (sampling) : ne pas s'y fier.
* `identiques` : part des parties strictement identiques au SL.

### Réglages si ça ne bouge pas / si ça bouge trop
* trop peu : `--kl-target 0.02`, `--train-blocks 6`, `--lr 6e-6` (un seul à la fois) ;
* trop : `--lr 1.5e-6`, `--train-blocks 1`, `--kl-target 0.005`.
* `--learner-seats 4` : self-play, 4× plus de décisions par partie (adversaires =
  SL pour les autres sièges si <4) ; l'évaluation reste vs SL.

## 4. Limites honnêtes
* À ~100 parties/update le rapport signal/bruit du gradient reste faible :
  rl2 garantit surtout **de ne pas dégrader** et de **mesurer** proprement ;
  attendez-vous à des gains modestes qui se détectent sur des centaines
  d'updates (d'où l'évaluation appariée et `best.pt`).
* Seule la tête *discard* est entraînée ; riichi/chi/pon/kan = SL figés, ron = oui.
* La sélection de `best` sur plusieurs évaluations a un léger biais d'optimiste :
  ré-évaluez le candidat final sur des graines neuves (`paired_eval`) avant de
  le déployer.
* Pistes si le signal reste trop faible : baseline contrefactuelle appariée
  (rejouer chaque manche avec le SL sur la même donne), pool d'adversaires.

Tests : `python -m mahjong_ai.test_rl2` (checkpoints factices, CPU, ~3 min).
