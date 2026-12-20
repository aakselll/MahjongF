"""Bonus de placement façon Mikiri (BotScoring, nanomena/mikiri).

Mikiri score les options d'un bot en « pt » : au reward de rang s'ajoute un
BONUS DE PLACEMENT par classement final (les bots A/B/C de mikiri.json
diffèrent par ces bonus ; le bot B à 4 joueurs vaut une uma du type
+45/+15/-15/-45 pt). C'est le même mécanisme que l'uma des règles Tenhou :
la valeur d'une option dépend non seulement du rang mais de l'écart de score.

Ce module transpose l'idée à l'apprentissage RL2/RL3 : le reward terminal
d'une partie peut valoir RANK_REWARDS[rank] + bonus[rank], le bonus étant
exprimé dans l'unité de score du moteur (raw_round_rewards = paiements /1000 ;
une uma Tenhou de ±45 pt = ±4.5 dans cette unité). La somme des rewards de
manche reste une quantité potentielle (Σ r_k = reward de rang + bonus de
placement) : le shaping GRP n'est pas biaisé, l'objectif change de façon
INTENTIONNELLE (apprendre à protéger un classement large, pas seulement
le rang).

Profils (défaut 'none' = comportement rl2 exact) :
    none      (0, 0, 0, 0)                 -- rl2 inchangé
    uma_half  (+2.25, +0.75, -0.75, -2.25) -- uma /2 en unités moteur
    uma       (+4.5, +1.5, -1.5, -4.5)     -- uma classique ±45/±15 pt
    mikiri_b  (+4.5, +1.5, -1.5, -4.5)     -- bot B mikiri (4 joueurs)
    big       (+9.0, +3.0, -3.0, -9.0)     -- pression de placement forte
"""
from mahjong_ai.training.game_env import RANK_REWARDS

# unité : raw_round_rewards (paiements réels /1000, bâtons compris) ;
# ±45/±15 pt Tenhou = ±4.5/±1.5 ici.
# profils en pt Tenhou par rang ; conversion en unité moteur :
# bonus = pt × points_per_pt (1 pt = 100 points = 0.1 unité moteur,
# l'unité du moteur étant le paiement /1000). Uma classique ±45/±15 pt
# -> ±4.5/±1.5 en unité moteur.
PROFILES = {
    'none': (0.0, 0.0, 0.0, 0.0),
    'uma_half': (22.5, 7.5, -7.5, -22.5),
    'uma': (45.0, 15.0, -15.0, -45.0),
    'mikiri_b': (45.0, 15.0, -15.0, -45.0),
    'big': (90.0, 30.0, -30.0, -90.0),
}


class BotScoring:
    """Bonus de placement par rang final + conversion en unité moteur."""

    def __init__(self, profile='none', points_per_pt=0.1, custom=None):
        """points_per_pt : 1 pt Tenhou = 0.1 en unité moteur (paiements /1000).
        custom : tuple (r1, r2, r3, r4) en pt Tenhou, écrase le profil."""
        if custom is not None:
            if len(custom) != 4:
                raise SystemExit("--place-custom attend 4 valeurs (r1..r4)")
            pts = tuple(float(v) for v in custom)
        elif profile in PROFILES:
            pts = PROFILES[profile]
        else:
            raise SystemExit(f"profil de placement inconnu '{profile}' "
                             f"(parmi {sorted(PROFILES)})")
        self.profile = profile
        self.place_pt = pts                       # pt Tenhou par rang
        self.points_per_pt = float(points_per_pt)
        self.bonus = tuple(p * self.points_per_pt for p in pts)

    def bonus_rank(self, rank):
        """Bonus (unité moteur) pour le rang 1..4."""
        return self.bonus[int(rank) - 1]

    def game_reward(self, rank):
        """Reward terminal complet : rang + bonus de placement."""
        return float(RANK_REWARDS[int(rank)]) + self.bonus_rank(rank)

    def active(self):
        return any(b != 0.0 for b in self.bonus)

    def describe(self):
        return (f"place={self.profile} pt={self.place_pt} "
                f"(moteur {self.bonus})")
