# mahjong_aiV2 — canaux supplémentaires + architecture FTT (voie Miai)

Couche **additive** sur le dépôt : aucun fichier rl2/rl3/moteur n'est modifié
par l'import ; tout vit dans `mahjong_ai/v2/` + deux fichiers de test.
Inspiration directe : **Mortal v4** (encodage, `obs_repr.rs`) et **Miai/FTT**
(Fan, Chang, Farina — moteur `nanomena/mikiri`, papier
[arXiv 2611.35759](https://arxiv.org/abs/2611.35759)).

## 0. Ce que contient la V2

| Brique | Fichier | Ce que ça apporte |
|---|---|---|
| 118 canaux supplémentaires (obs 279 → **397**) | `v2/features.py` | l'ordre et la récence des rivières, fenêtre positionnelle, shanten/attentes calculés, tuiles visibles, furiten temporaire, tuile de riichi, appels par siège d'origine — les 5 manques identifiés face à Mortal |
| Adaptation de poids 279→397 + policy V2 | `v2/model.py` | charge un checkpoint SL 279 tel quel ; policy V2 == SL **exactement au pas 0** (nouveaux canaux à zéros) |
| Field-Time Transformer | `v2/ftt.py` | l'architecture FTT du papier Miai adaptée au riichi : attention temporelle RoPE fenêtrée par champ + attention entre champs + cache KV (inférence pas à pas au coût d'un LSTM) |
| Pont moteur | `v2/integrate.py` | `augment_req` (obs 279→397 à la volée) et `record_round_fields` (grille de champs pour le FTT) |

## 1. Installation

Copier dans le dépôt (PowerShell, depuis `mahjong_aiV2\`) :

```powershell
Copy-Item -Recurse -Force .\mahjong_ai\v2  D:\MahjongF\mahjong_ai\v2
Copy-Item -Force .\mahjong_ai\test_v2_features.py D:\MahjongF\mahjong_ai\
Copy-Item -Force .\mahjong_ai\test_v2_ftt.py      D:\MahjongF\mahjong_ai\
```

Vérifications (CPU, ~1 min) :

```powershell
python -m mahjong_ai.test_v2_features   # 9/9 OK
python -m mahjong_ai.test_v2_ftt        # 6/6 OK
```

Validées sur ce dépôt de travail : **9/9 + 6/6** (shanten/attentes, récence,
fenêtre positionnelle, mode riche↔obs, capture défensive, déterminisme ;
cache KV == forward dont fenêtre < T, causalité, gradients, adapt 279→397).

## 2. Les 118 canaux (registre `V2_GROUPS`, apposés après les 279)

| Groupe | n | Contenu | Mode obs* |
|---|---|---|---|
| `recency_all` | 4 | carte de récence des défausses, `exp(-0.2·(T−1−t))` façon Mortal (t = indice dans la rivière du siège, T = max global) | ✅ |
| `recency_tedashi` | 4 | idem, tedashi uniquement (lecture de structure de main) | ✅ |
| `recency_riichi` | 4 | idem, tuile de déclaration de riichi | ❌ |
| `pos_window` | 80 | 10 dernières défausses par siège × 2 canaux (tuile, tsumogiri), ancien→récent | ✅ |
| `riichi_tile` | 4 | identité one-hot de la tuile de riichi (suji/kabe) | ❌ |
| `furiten_temp` | 1 | furiten TEMPORAIRE (broadcast) | ❌ |
| `shanten` | 7 | shanten (standard/chiitoi/kokushi), buckets 0..6 (broadcast) | ✅ |
| `waits` | 1 | carte des attentes | ✅ |
| `tiles_seen` | 1 | copies visibles par tuile / 4 (main+rivières+melds+dora) | partiel |
| `melds_source` | 12 | tuiles appelées par siège × origine relative gauche/face/droite | ❌ |

\* mode obs = calculable dès maintenant depuis `req['obs']` +
`round_env._discard_hist` (attribut **confirmé** du dépôt). Les groupes ❌
valent zéro avec un avertissement affiché **une seule fois** par groupe.

Deux modes d'appel :
* `encode_from_obs(obs279, discard_hist, seat, riichi_turns=…, melds=…, dora_indicators=…, furiten_temp=…)` — le mode immédiat ;
* `capture_v2_state(env, seat)` + `encode_v2(st)` — le mode riche (lit
  `round_env.hands` et `_discard_hist` confirmés, cherche les autres parmi
  des noms candidats, renvoie `missing`).

**Brancher les champs manquants** : il suffit d'exposer côté moteur 4 champs
(candidats déjà sondés : `melds`/`fuuro`/`call_hist`, `dora_indicators`,
`riichi_turns` (tour de déclaration du riichi par siège), `furiten_temp`) et
de les passer à `augment_req`/`encode_from_obs`. Jusque-là, ~93/118 canaux
fonctionnent dès le premier run.

## 3. Intégration RL — 3 points de patch (documentés, non appliqués ici)

**P1 — collector** (`mahjong_ai/rl2/collector.py`), juste après le bloc
pré-décision `[danger]` (repère : `req['_dealin'] = (aux['wt'] > 0)`) —
**uniquement pour les sièges learner** : les adversaires jouent avec leurs
réseaux SL 279 ; leur obs ne doit PAS être étendue. Placé après le bloc
danger, il laisse aussi la tête de danger et l'oracle consommer l'obs 279
attendue (danger_head_cal.pt et GRP restent inchangés) :

```python
# [v2] obs 279 -> 397 AVANT la décision learner (policy, transitions et
# ancre KL voient la même obs étendue) ; adversaires et hooks 279 intacts
if v2_augment and req['seat'] in slot.learners:   # drapeau du train
    from mahjong_ai.v2.integrate import augment_req
    augment_req(req, slot.env.round_env, req['seat'])
```

**P2 — policy** (`mahjong_ai/rl3/train.py`), à la construction : remplacer
`RLPolicy(...)` par `V2RLPolicy(...)` (même interface : `act`, `calls`,
`train_blocks`, ref figée pour l'ancre KL) quand `--v2-channels` est passé ;
`V2RLPolicy` charge le SL 279 via `load_state_any_v2` (expansion zéros).

**P3 — export/inférence** : le checkpoint V2 garde le format du dépôt
(clé `policy` 397 canaux) ; le sniffer/autoplayer doit appeler
`augment_req` avant chaque décision pour produire l'obs 397.

**P4 — probe** (`mahjong_ai/rl3/probe.py`) : la sonde rejoue des reqs 279 et
les donne à MANGER à la policy candidate — si elle devient V2, la sonde doit
aussi appeler `augment_req` sur ses reqs rejouées (siège learner). Sinon :
lancer le run sans la sonde au début, elle n'est pas bloquante pour le
protocole (kl-target-max et évals appariées suffisent au best tracking).

Règle d'or du dépôt conservée : au pas 0, **policy V2 == SL** (seule la
première convolution change, par ajout de 118 colonnes de poids nuls —
`adapt_weights_279_to_v2`).

## 4. Le Field-Time Transformer (`v2/ftt.py`)

Réimplémentation du §3 du papier FTT, adaptée au riichi :

* **Champs (K=11)** : main ; rivière soi ; rivières P1-P3 (relatif) ;
  melds soi ; melds P1-P3 ; dora ; méta (global). Chaque pas de décision,
  chaque champ reçoit la SOMME des embeddings de ses tokens (eq. 3.1) +
  ancrage de champ `p_k`.
* **Blocs ×L** : attention temporelle causale **fenêtrée (W=48) avec RoPE**
  le long de l'historique de chaque champ → attention de champ entre les 11
  champs du pas → FFN SwiGLU. RMSNorm pré-norme. Config réelle
  (d=256, L=8, têtes=8) : **7.77 M paramètres** — même ordre que votre CNN
  (6.7 M).
* **Cache KV** par sous-couche temporelle : `init_cache()` + `step()` =
  inférence incrémentale pas à pas, **égalité vérifiée par test avec le
  forward complet** (2 configs, dont fenêtre < longueur).
* **Lecture d'action par champ** (eq. 3.5) : 34 défausses lues sur le champ
  main, 4 appels sur le champ global.
* **Tokenisation** : event (11 types) × tuile (34 + none) × 2 drapeaux
  (aka, tsumogiri/riichi) → vocab 1 628. `FieldRecorder` + `record_round_fields`
  construisent la grille depuis un `V2State` par décision.

**Entraînement (recette du papier, Appendix C)** : VRPO — clip ε=0.2 +
pénalité KL inverse κ=0.02 dans l'objectif clipé, λ=0.95, récompense
terminale non escomptée, Muon (momentum 0.95, wd 0.01) pour les matrices de
poids + Adam (0.9, 0.999, sans wd) pour embeddings/normes/biais, clip de
gradient 1, un epoch acteur + un epoch critique sur 16 minibatchs, LR
décroissant après T, **EMA des poids (0.999) pour l'éval**. Fragments :
mémoire portée au premier pas, sans gradient dans la mémoire, jamais
d'attention à travers une frontière d'épisode — compatible avec vos
« derniers blocs » PPO : la mémoire = cache KV reconstruit par manche.

**Usage immédiat** : `test_v2_ftt.py` (tests). **Usage en entraînement** :
phase 2 — un collecteur qui enregistre la grille de champs par décision
(`record_round_fields` est prêt) et remplace la policy CNN par `FTTPolicy`.
Ne pas mélanger avec le run RL en cours (279 c).

## 5. Recette de génération suivante (ordre recommandé)

1. **V2-canaux en SL** : convertir puis fine-tuner chacun des 5 réseaux SL
   (données Tenhou Hôû/tonpuu existantes, LR réduit ~×0.3, ~20-30 % du
   schedule d'origine) → `sl_unified_v2\` :
   `python -m mahjong_ai.v2.convert checkpoints\sl_unified checkpoints\sl_unified_v2`
   puis appliquer `sl_v2_channels.patch` au dossier `mahjong_ai/sl/`
   (parse obs 397, cache version 3, warm-start adapté 279→397 — commande
   complète dans LISEZMOI_SL_V2.md) et fine-tuner les 5 têtes.
   **Indispensable avant le RL** : avec
   `train_blocks=3`, la conv1 est gelée en RL — si ses 118 colonnes
   restent à zéros (SL 279 converti sans ré-entraînement), les nouveaux
   canaux sont inertes pour toujours.
2. **RL sur obs 397** : relancer le protocole rl3 (mêmes garde-fous :
   kl-target-max 0.04, évals appariées 800, best tracking). Hypothèse à
   tester : le plateau ~+0.086 et l'érosion d'`agree` viennent en partie de
   l'ordre perdu — les canaux récence/fenêtre le réintroduisent directement
   dans la policy (et aident les 4 têtes d'appels, pauvres en données).
3. **FTT** : prototype en parallèle sur les mêmes données (behavior
   cloning d'abord, puis VRPO), comme voie d'avenir — c'est l'architecture
   que Miai a montrée échantillon-efficace (SOTA Hanabi, ablation : sans
   attention temporelle, l'ordre est perdu et le score chute).

## 6. Limites honnêtes

* Les groupes ❌ du tableau §2 valent zéro tant que le moteur n'expose pas
  4 champs (melds, dora, riichi_turns, furiten) — jamais d'invention silencieuse ;
  l'avertissement unique dit lequel manque.
* Le shanten/attentes est auto-contenu et testé (standard, chiitoi,
  kokushi, tanki/ryanmen, agari), mais il ne remplace pas le lookahead DFS
  du dépôt (80 canaux, toujours désactivés) — décision à prendre à part.
* `V2RLPolicy` réplique l'interface `RLPolicy` ; le branchement P1/P2 est
  documenté mais **non appliqué** au code rl2/rl3 existant (aucun fichier
  existant n'a été modifié dans ce paquet).
* Le FTT n'a pas encore de boucle RL complète branchée sur rl3 (phase 2) ;
  architecture, cache et tests sont prêts.
* Aucune preuve de gain de force : c'est le même statut que rl3 à sa
  création — la non-régression se jugera sur `[EVAL] delta ± SE`.
