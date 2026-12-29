"""Pipeline RL MIAI : FTT (Field-Time Transformer) + VRPO.

Réécriture complète du pipeline RL suivant l'architecture MIAI/mikiri
(recette du papier FTT arXiv 2611.35759, implémentation de référence
marvel/AtaraxosAI) :

  * model.py      : agent FTT + critiqueur central Q + config papier ;
  * optim.py      : Muon + AdamW + EMA (ports marvel) ;
  * fields.py     : grilles de tokens par siège (moteur et mjai) ;
  * gae.py        : GAE sur Q (gamma=1, lambda=0.95) ;
  * losses.py     : surrogate PPO clippé + KL inverse (kappa) + Huber Q ;
  * buffer.py     : trajectoires (fragments = manches) + replay cyclique ;
  * collector.py  : self-play multiprocess, cache KV par siège ;
  * train.py      : boucle VRPO complète + CLI ;
  * sl_pretrain.py: warm-start supervisé sur logs mjai.

Modules rl2/rl3 restent inchangés : miai/ est la nouvelle branche RL.
"""
