"""rl2 : pipeline RL de FINE-TUNING d'un modèle SL discard (mahjong riichi).

Conçu pour ne PAS dériver : policy 279 canaux (identique au SL, pas d'oracle),
région de confiance explicite (KL vers le SL), tronc gelé, évaluation
appariée avec garde-fou et rollback. Voir mahjong_ai/RL2.md.
"""
