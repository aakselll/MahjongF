# ftt.py `step_ring` vectorisé (fix ringvec v1)

## Diagnostic (mesuré sur ton run VRPO, it 101-103)

| Mesure | Valeur | Lecture |
|---|---|---|
| forward serveur | 454.7-547.6 s / itération | **93 % du temps de collecte** |
| par pas batché | 547.6 s / 5483 pas = **99.9 ms** | cible unique du fix |
| remplissage des lots | moy 6.4-6.8 / 48 (4×workers) | conséquence du RTT, pas la cause |
| décisions/s effectives | 64 | 15.5 ms/décision au lieu de 0.2-0.5 visés |
| itération totale | 599-707 s, dont collecte 494-590 s (79-83 %) | politique 10 %, critiqueur 5.5 % |

La collecte n'est pas bridée par les workers (moteur + files = 1.2
ms/décision) ni par le GPU calcul : elle est bridée par le **nombre de
lancements de kernels** de `step_ring` — la boucle Python sur les 11 champs
(11 écritures d'anneau + 11 masques + 11 softmax + 11 matmul par couche,
× 8 couches ≈ 1600 ops tensorielles par pas, ~15-40 µs de latence de
lancement chacune sous Windows/WDDM).

## Le fix

`step_ring` vectorisé (mathématiquement identique, signature inchangée) :

1. **Écriture d'anneau** : 22 écritures par couche (k et v × 11 champs) →
   2 écritures par couche par indexation avancée `[:, rows, :, slot_cur]`
   (résultat (Breq,K,h,dh), sémantique identique).
2. **Attention** : 11 matmul/softmax par couche → 1 einsum
   `bkhd,kbhwd->kbhw` + 1 einsum `kbhw,kbhwd->bkhd` (bmm batché unique
   côté GPU), `out` appliqué une fois sur (B,K,d).
3. **pos + masque de fenêtre** : écrits/calculés UNE fois par pas (hors
   boucle couches) au lieu de 8×11 fois — le masque est le même pour
   toutes les couches.
4. `_rope` : cache du vecteur `inv` par (dh, device) — évite ~16
   allocations arange/pow par pas.

Décompte : ~1600 → ~450 ops tensorielles par pas (~3.5x moins de
lancements). Sur GPU launch-bound, le pas attendu passe de ~100 ms à
~30-40 ms ; le RTT baissant, le remplissage des lots monte en plus.

## Validation (faite ici, torch 2.16 CPU)

- `python test_ftt_ring.py` (TON test, inchangé) : **PASS** sur les 4
  blocs T1-T4, écart max 3.6e-7 (tolérance 2e-5) — équivalence exacte
  avec le chemin per-seat `step()`, wrap et resets inclus.
- `git apply --check` / `patch -p1 --dry-run` : s'applique proprement.
- Bench CPU (d=256, L=8, B=48) : 174→141 ms/pas — trompeur, le CPU est
  calcul-bound sur les einsums là où le GPU est launch-bound ; la métrique
  qui compte est le décompte d'ops (3.5x) et la mesure sur TA carte.

## Installation

```powershell
cd D:\MahjongF
Copy-Item mahjong_ai\v2\ftt.py mahjong_ai\v2\ftt.py.bak -Force
Copy-Item <chemin_du_pack>\ftt.py mahjong_ai\v2\ftt.py -Force
python test_ftt_ring.py        # doit finir par « ÉQUIVALENCE step_ring : PASS »
```

(Reste identique si tu avais des modifs locales : compare d'abord avec
`git diff -- mahjong_ai/v2/ftt.py`. Le patch seul :
`patch -p1 < ftt_ringvec_v1.patch` dans la racine du dépôt.)

## Relance et vérification

```powershell
python -m mahjong_ai.miai.train --init-agent checkpoints\miai_sl\agent.pt `
    --out-dir checkpoints\miai_vrpo --iterations 2000 `
    --games-per-iter 64 --workers 24 --device cuda
```

- `--workers 24` (au lieu de 12) : les workers sont moteur-seul (~2 % CPU
  chacun, ~150 Mo RAM), ça double le remplissage des lots sans toucher au
  code. 32 si la RAM suit.
- Vérifie sur la ligne `[miai] serveur:` : `forward X s` divisé par le
  nombre de pas batchés = ms/pas — c'est LE chiffre à comparer (99.9 ms
  avant). Et `moy X/pas` doit monter (RTT plus court).
- Recompile pas nécessaire ; le serveur recharge la politique par mtime,
  le code Python se recharge au redémarrage du processus.

## Attendu (ordres de grandeur, à mesurer)

| Phase | avant | après (prédiction) |
|---|---|---|
| ms/pas batché | ~100 | ~30-40 |
| collecte | 490-590 s | ~180-300 s (fill en plus si workers 24) |
| itération totale | 600-710 s | ~300-420 s |

Si le ms/pas ne baisse pas comme prévu, renvoie une ligne
`[miai] serveur: …` + `[miai] timings it N: …` — le prochain levier est le
compactage des lignes dormantes (calcul sur Breq au lieu de 4×workers) puis
le retrait du save/reload de rollout_policy.pt (~2-3 s/it).

## Note sur les stats qui « ne changent pas »

`rank=2.500` dans `[iter N]` est **structurellement constant** en self-play
4 joueurs : moyenne des rangs 1-4 = 2.5 par construction. Idem pour la
moyenne des scores de l'[EVAL] self-play (~25k). La progression réelle se
lit sur `kl_r` (ancre SL, 0.005-0.025 = sain), `clip`, `adv`, `qv` — et
plus tard sur une éval contre un adversaire FIGÉ (ex. le checkpoint SL),
sinon rien ne pourra jamais bouger ces deux stats.
