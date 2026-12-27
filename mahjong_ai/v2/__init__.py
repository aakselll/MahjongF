"""mahjong_ai.v2 — génération V2 : canaux supplémentaires + architecture FTT.

Deux briques indépendantes :

  * features.py  : 118 canaux supplémentaires (ordre/récence des rivières,
    fenêtre positionnelle, shanten/attentes, tuiles visibles, furiten
    temporaire, tuile de riichi, appels par siège d'origine) → obs 397.
  * ftt.py       : Field-Time Transformer (Fan & Farina, arXiv 2611.35759)
    adapté au riichi — attention temporelle fenêtrée RoPE par champ +
    attention entre champs, cache KV pour l'inférence incrémentale.

Aucun fichier rl2/rl3 n'est modifié par l'import : l'intégration passe par
integrate.py (fonctions d'augmentation + policy V2) documentée dans
LISEZMOI_V2.md. Voir aussi test_v2_features.py / test_v2_ftt.py.
"""
