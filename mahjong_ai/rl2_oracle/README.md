# RL2 avec guidage oracle

Ce package est un nouveau trainer local, séparé de `mahjong_ai.rl` et
`mahjong_ai.rl2`. Il réutilise le PPO, l'estimateur d'avantage et l'évaluation
appariée de RL2, mais donne temporairement à l'acteur les quatre plans oracle
du simulateur : trois mains adverses et le mur caché.

## Garanties

- L'initialisation par défaut (`--oracle-init zero`) reproduit les logits SL
  exactement quand les plans oracle sont nuls.
- Seuls les quatre poids oracle de la convolution d'entrée, les blocs PPO
  choisis et la tête discard sont entraînables. Les poids d'entrée SL restent
  gelés.
- Le taux `gamma` est 1 au début, décroît linéairement, puis reste à 0.
- À chaque évaluation, le trainer mesure le candidat apparié au SL avec
  `gamma=1` (`[EVAL-ORACLE]`) puis avec `gamma=0` (`[EVAL0]`). Le SL de
  référence reste sans oracle; seul le résultat `gamma=0` pilote `best.pt`,
  le rollback et l'export, car c'est la policy déployable.
- Les logs `[upd]` séparent les temps muraux de collecte, construction du
  batch, update PPO, synchronisation worker et mesures; `[EVAL-ORACLE]` et
  `[EVAL0]` affichent chacune leur durée séparément.
- `latest.pt` / `best.pt` conservent les poids oracle. `best.pt` n'est écrit
  qu'après un delta de rang positif en évaluation appariée. `--final-export`
  écrit alors une policy `discard.pt` standard sans les quatre colonnes oracle;
  sans gain positif, aucun export candidat n'est produit.
- Cette première version utilise les environnements vectorisés locaux (`--n-envs`),
  ou le système de workers distribués de RL2 (`--serve`).

## Exemple

Depuis la racine du dépôt :

```powershell
python -m mahjong_ai.rl2_oracle.train `
  --sl-discard export\export_new_sl\discard.pt `
  --sl-frozen export\export_new_sl `
  --grp-checkpoint checkpoints\grp_tonpusen.pt `
  --output-dir checkpoints\rl2_oracle_run1 `
  --reward-mode grp --train-blocks 3 `
  --lr 3e-6 --lr-oracle 3e-4 --beta-ref 0.02 --beta-min 0.001 `
  --oracle-frac 0.30 --transition-frac 0.40 `
  --total-updates 2000 --eval-every 20 --eval-games 400 `
  --serve 0.0.0.0:16383 --local-workers 2 --worker-n-envs 16 `
  --min-workers 2 --max-staleness 0 `
  --final-export checkpoints\rl2_oracle_run1\export\discard.pt
```

`--lr-oracle` donne aux 4 colonnes oracle un lr dédié (groupes Adam
séparés) : à lr uniforme 3e-6 ces paramètres neufs restent à leur
initialisation (cf. `probe_oracle` section [1] et le budget Adam). Le log
`[upd]` affiche `klSL1` = KL(pi‖SL) mesurée sur les états d'entraînement
(oracle présent) : c'est l'indicateur de réveil de la voie oracle. Diagnostic
complet, recette et critères de passage : `RECOMMANDATIONS.md` de ce dossier.

Le checkpoint exporté est évalué et déployé sans oracle. Le trainer entraîne
uniquement la policy discard; les autres têtes SL restent figées, comme dans
RL2. Reprendre avec `--resume checkpoints\rl2_oracle_run1\latest.pt` ; les
poids et le compteur d'updates sont restaurés, mais l'état Adam repart de zéro.

## Validation indépendante avec oracle

Depuis la racine du dépôt, le validateur RL2 accepte un checkpoint oracle
avec `--oracle-gamma 1`. Le candidat voit l'oracle complet; la référence SL
ne le voit jamais. Utiliser des graines jamais vues pendant l'entraînement ni
les évaluations intermédiaires.

```powershell
python -m mahjong_ai.rl2.validate `
  --sl-discard checkpoints\sl_unified\discard.pt `
  --sl-frozen checkpoints\sl_unified `
  --checkpoint checkpoints\rl2_oracle_workers\latest.pt `
  --oracle-gamma 1 `
  --games 6000 --block 2000 --seed-base 888000000 `
  --journal checkpoints\rl2_oracle_workers\validate_oracle.jsonl `
  --serve 0.0.0.0:16384 `
  --local-workers 5 --worker-n-envs 16 --min-workers 5 `
  --max-staleness 0
```

Le journal permet de reprendre cette validation après une interruption en
relançant la même commande. Pour mesurer le comportement sans oracle du même
checkpoint, utiliser `--oracle-gamma 0` (et un autre fichier `--journal`).

## Workers distribués

Le trainer réutilise le Hub/worker de RL2. `--local-workers 2` lance deux
processus workers sur la machine du learner; `--worker-n-envs` règle les
parties entrelacées par processus. `--serve` sans workers locaux attend les
workers distants et affiche leur commande de connexion avec la clé partagée.
Les workers exécutent `python -m mahjong_ai.rl2.worker`; le protocole leur
transmet la configuration oracle et le `gamma` de chaque tâche, et synchronise
les poids entraînables du modèle à 283 canaux.
Toutes les machines doivent utiliser une version du dépôt qui contient le
support oracle de `mahjong_ai.rl2.worker`.

Le protocole worker n'est pas chiffré. Utiliser un réseau privé, un VPN ou un
tunnel SSH; ne pas exposer le port directement à Internet.

## Tests

```powershell
python -m mahjong_ai.rl2_oracle.test_oracle
```
