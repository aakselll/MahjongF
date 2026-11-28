# RL2 distribué (plusieurs machines / cloud)

Un **learner** (celui qui apprend, comme aujourd'hui) + **N workers** (machines
qui jouent les parties). Bibliothèque standard Python uniquement : aucune
dépendance en plus (pas de Ray, pas de MPI).

```
learner (train.py --serve)  ◄── les workers se connectent (sortant) ──  worker × N
  • publie les poids (~3 Mo/update avec --train-blocks 6)
  • reçoit les parties jouées (~0,5 Ko / décision après compression)
  • fait l'update PPO, l'évaluation appariée, le garde-fou
```

## Ce que ça apporte (et ce que ça n'apporte pas)

Une partie est jouée pas à pas (≈ 560 décisions successives), donc **la latence
d'une partie ne baisse pas** avec plus de machines. Ce qui augmente, c'est le
**nombre de parties jouées en même temps** : 8 workers × 48 parties = 384
parties dans le temps qu'une machine met pour 48.

→ La bonne façon de s'en servir est d'**augmenter `--games-per-update`
proportionnellement au nombre de workers** (batch plus grand = gradient moins
bruité, c'est justement votre facteur limitant), et non de faire les mêmes 32
parties plus vite. L'évaluation (`--eval-games`) et `validate` (8000 parties)
se distribuent aussi : c'est là que le gain de temps est immédiat.

Mesurez : chaque ligne `[upd]` affiche `[collecte Xs | update Ys | workers N]`.
Le temps d'update (sur le GPU du learner) est le plancher incompressible ;
quand `collecte` ≈ `update`, ajouter des workers ne sert plus à rien.

## Démarrage rapide

**1. Sur le learner** (votre PC ou une VM), même commande qu'avant + 3 options :

```powershell
python -m mahjong_ai.rl2.train --sl-discard checkpoints/sl_tonpusen_la/discard.pt --sl-frozen checkpoints/sl_tonpusen_la --grp-checkpoint checkpoints/grp_tonpusen.pt --resume checkpoints/rl2_run6/latest.pt --output-dir checkpoints/rl2_run7 --lr 3e-5 --train-blocks 6 --kl-target 0.08 --learner-seats 4 --games-per-update 256 --minibatch 4096 --serve 0.0.0.0:16383 --min-workers 1 --eval-every 100 --eval-games 2400 --total-updates 300
```

Il affiche la **clé** et la **commande exacte** à lancer sur les workers
(`--authkey MACLE` pour fixer la vôtre). `--local-workers 1` fait aussi jouer
la machine du learner pendant la collecte.

**2. Sur chaque machine worker** : code installé (voir §Installation), puis

```bash
export RL2_AUTHKEY=<clé affichée>          # PowerShell : $env:RL2_AUTHKEY="<clé>"
python -m mahjong_ai.rl2.worker --host <IP-du-learner> --port 5555 --procs 2 --n-envs 48
```

Rien d'autre : **aucun checkpoint à copier**. Le learner envoie au worker les
modèles SL, têtes, GRP, adversaires et poids initiaux à la 1re connexion (mis en
cache par hash dans `~/.rl2_worker_cache`, donc téléchargés une seule fois).

**3. Validation distribuée** (8000 parties en quelques minutes avec des workers) :

```powershell
python -m mahjong_ai.rl2.validate --sl-discard ... --sl-frozen ... --checkpoint checkpoints/rl2_run7/latest.pt --games 8000 --serve 0.0.0.0:5555 --min-workers 4
```

## Installation d'un worker

Il suffit du **code** et des mêmes paquets Python que votre PC :

1. Copiez le dossier `mahjong_ai/` de votre PC (sans `checkpoints/`) sur la
   machine, plutôt qu'un `git clone` : vous aurez exactement vos patches.
2. `pip freeze > req.txt` sur votre PC, puis `pip install -r req.txt` sur le worker
   (PyTorch avec CUDA si la VM a un GPU).
3. Même version mineure de Python que le learner si possible (ex. 3.12 partout).

Un worker **GPU** est le plus rentable : le moteur de jeu est du Python
mono-cœur, donc `--procs N` (un processus par cœur disponible, GPU partagé).
Un worker **CPU seul** fonctionne mais est beaucoup plus lent par partie (le
réseau de 16 blocs tourne sur CPU ; c'est une estimation, non mesurée).

## Réseau et sécurité (important)

* Seul le **learner** ouvre un port ; les workers se connectent vers lui.
* L'authentification est une clé partagée (HMAC) **avant** tout échange. Le
  trafic **n'est pas chiffré** et les messages utilisent `pickle` : ne jamais
  exposer le port à Internet. Au choix :
  * **Tailscale** (gratuit, le plus simple) sur le learner et les workers, puis
    `--host <IP 100.x du learner>` ;
  * ou un **tunnel SSH** : `ssh -N -L 5555:localhost:5555 vous@learner` depuis
    chaque worker, puis `--host 127.0.0.1` ;
  * ou, si le learner est lui-même dans le cloud, un *security group* qui
    n'autorise le port que depuis les IP privées/publiques des workers.
* Learner sous Windows : autorisez Python dans le pare-feu Windows pour ce port.

## Pannes et reprise

* Worker coupé / instance *spot* reprise : sa tâche est remise en file et
  rejouée par un autre worker (testé : résultats identiques).
* Learner redémarré : les workers retentent la connexion (jusqu'à
  `--give-up` 1800 s), repartent des poids initiaux du nouveau run.
* Le learner sauvegarde `latest.pt` / `best.pt` comme avant ; `--resume` marche.

## `--max-staleness`

* `0` (défaut) : strictement on-policy ; les workers attendent pendant l'update.
* `1` ou `2` : les workers continuent de jouer pendant l'update ; les parties
  jouées avec des poids vieux de 1 (ou 2) updates sont acceptées, plus vieilles
  jetées. Gain de débit quand `update` n'est plus négligeable devant `collecte`.
  Les log-probs du comportement sont stockées et le PPO les utilise (clip +
  KL), mais **l'effet sur la qualité d'apprentissage n'est pas validé** : seul le
  mécanisme est testé. Comparez avec `0` avant d'y recourir sur un gros run.

## Réglages à reconsidérer quand on grossit le batch (non validés)

* `--minibatch` : proportionnel au batch (≈ batch / 16) pour garder ~15-20 pas
  par update ; sinon un gros batch fait beaucoup plus de pas à `lr` égal.
* `--lr` : un batch moins bruité autorise peut-être un `lr` plus grand ; à tester
  un seul changement à la fois, avec `validate` comme juge.
* RAM du learner : ≈ 20 Ko/décision en mémoire (256 parties × 4 sièges ≈ 1,5 Go).

## Ce qui est testé / non testé

Testé (`python -m mahjong_ai.test_rl2_dist`, localhost, vrais sous-processus,
modèles factices CPU) : évaluation distribuée **identique** à la locale ;
publication des poids ; collecte train ; worker tué en cours de tâche ; mauvaise
clé refusée ; `train --serve` bout en bout (staleness 0 et 1, pool d'adversaires) ;
`validate --serve` identique au local.

**Non testé** : vrai réseau cloud, workers GPU, learner Windows + workers Linux,
latences élevées, très gros batchs. Premier essai conseillé : 1 learner + 1-2
workers, quelques updates, avant de monter en charge.
