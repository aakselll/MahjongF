# Sniffer FTT — agent MIAI dans le sniffer (LISEZMOI)

`sniffer_ftt.py` est un addon mitmproxy qui remplace l'inference Suphx CNN
par l'agent **FTT** (`mahjong_ai/miai`, checkpoints `miai_v1`) dans le
sniffer Majsoul. L'ancien sniffer (`sniffer_suphx.py`) reste intact et
utilisable en parallele : les deux addons partagent la machine a etats.

## 1. Installation

```powershell
# depuis le dossier dezippe
Copy-Item sniffer_ftt.py D:\MahjongF\mahjong_ai\
git add mahjong_ai/sniffer_ftt.py ; git commit -m "sniffer FTT (agent miai)"
```

## 2. Lancement

```powershell
cd D:\MahjongF
$env:FTTS_AGENT  = "checkpoints\miai_vrpo\agent_ema.pt"   # REQUIS
$env:FTTS_DEVICE = "cpu"        # ou "cuda"
# optionnel : $env:MIAI_ENABLE = "1"  (options Mikiri en plus)
mitmdump -s mahjong_ai/sniffer_ftt.py
```

`agent_ema.pt` (fusion EMA 0.999) est recommande pour l'inference ;
`agent.pt` (poids courants) fonctionne aussi. Le checkpoint doit etre au
format `miai_v1` (celui de `save_checkpoint` : sl_pretrain et train).

## 3. Ce qui change / ce qui est repris

Repris a l'identique du sniffer Suphx : parsing Majsoul + GameState, masques
de legalite, agari rule-based (RON/ZIMO), affichage par tete, autoplayer,
moteur Mikiri optionnel. Nouveau : la decision passe par
`SeatRecorder` (deltas d'evenements par siege) + `agent.step_seat` (cache KV
par siege), avec **sequence de pas alignee sur l'ordre des requetes
GameEnv** (`envs/multi_agent.py`) pour l'alignement RoPE :

| Tour | Pas FTT (ordre) |
|---|---|
| Propre | KONG (ankan/kakan si offert) -> RIICHI (si legal) -> DISCARD |
| Appel | RON (rule-based, sans pas) -> KONG daiminkan -> PONG -> CHOW |

Apres KONG oui ou RIICHI oui : pas de pas supplementaire (rinshan /
defaussee forcee), comme en training. Fragments = manches : recorder et
caches KV remis a zero a chaque `ActionNewRound`.

## 4. Validation (smoke test bac a sable, checkpoint factice)

- checkpoint miai_v1 save/load roundtrip OK ;
- decision DISCARD (tenpai menzen) : 1 pas, affichage normalise, action ;
- decision CALL avec pon legal : **1 pas pong** ajoute au recorder ;
- KONG->RIICHI->DISCARD respecte (kan oui / riichi oui court-circuitent) ;
- `ActionNewRound` : recorder recree, caches KV vides ;
- kwargs recorder conformes : rivieres `(tile, tsumogiri)` depuis
  `state._discard_hist`, melds avec `src` reconstruit, `riichi_turns`
  reconstruits depuis les trames `is_liqi`, scores/round/honba/kyoutaku.

## 5. Ecarts documentes (voir docstring du module)

1. chi : tuiles triees par le sniffer — le token "tuile appelee" du recorder
   peut differer de l'ordre mjai si la tuile claimee n'est pas la plus basse.
2. Le pas RIICHI fournit aussi les logits servant au choix de la tuile
   riichi (`_best_riichi_discard`) — ce pas n'a pas de tete defausse
   supervisee en training (heuristique, comme cote Suphx).
3. `state.melds` ne stocke pas le `src` ni la mutation pon->shouminkan :
   reconstruits par diff de trames (pseudo-kakan emis sur la mutation).

## 6. Depannage

- `FTTS_AGENT manquant / introuvable` : exporter le chemin du checkpoint.
- `[ERREUR] FTT decide_probs` : verifier que le checkpoint vient bien du
  pipeline miai (`miai_v1`) et non d'un ancien export Suphx.
- Inference lente au premier coup : compilation/inline du modele torch,
  normal. Sur CPU compter quelques dizaines de ms par pas apresechauffage.
