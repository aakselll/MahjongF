"""RL3 — techniques Mikiri appliquées à l'apprentissage du modèle rl2.

Modules :
    placement  — BotScoring : bonus de placement (uma) au reward terminal
    session    — export/restauration d'une manche (rng + état + trace)
    probe      — sonde contrefactuelle top-k (métrique sans bruit de chance)
    temporal   — encodeur de séquences + tête de valeur par bins (parallèle)
    collector  — R3Collector : proxy d'interception, trace, sonde, seq
    advantage  — R3AdvantageEstimator : features sonde/séquence dans la ridge
    train      — orchestrateur : python -m mahjong_ai.rl3.train

Tous les drapeaux sont OFF par défaut : défauts = boucle rl2 exacte.
Voir rl3/README.md pour la conception, le protocole et les limites.
"""
from mahjong_ai.rl3.placement import BotScoring, PROFILES
from mahjong_ai.rl3.collector import R3Collector
from mahjong_ai.rl3.advantage import R3AdvantageEstimator

__all__ = ['BotScoring', 'PROFILES', 'R3Collector', 'R3AdvantageEstimator']
