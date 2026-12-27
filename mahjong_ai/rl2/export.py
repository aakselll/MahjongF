"""Export d'un checkpoint rl2 au format "dossier SL" (discard.pt + têtes).

La policy rl2 a déjà les 279 canaux du SL : l'export est une simple copie
(aucune adaptation de canaux, contrairement à l'ancien pipeline à 283 canaux).
"""
import argparse
import os
import shutil

import torch

from mahjong_ai.agents.suphx_cnn import N_CHANNELS


def export(ckpt, out_dir, sl_frozen_dir=None):
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    sd = ck.get('model_state_dict') or ck['policy']
    cfg = dict(ck.get('config', {}))
    cfg.setdefault('in_channels', N_CHANNELS)
    # tolère un chemin de FICHIER (.../export/discard.pt) : on exporte dans
    # son dossier parent (l'ancien comportement créait un dossier nommé
    # 'discard.pt', piège à confusion).
    if out_dir.endswith('.pt'):
        out_dir = os.path.dirname(out_dir) or '.'
    os.makedirs(out_dir, exist_ok=True)
    torch.save({'model_state_dict': sd, 'head_type': 'discard',
                'config': cfg, 'rl2_step': ck.get('step')},
               os.path.join(out_dir, 'discard.pt'))
    # [RL3-calls] têtes d'appels entraînées si présentes, sinon copies du SL
    call_nets = ck.get('call_nets') or {}
    call_cfg = ck.get('rl3_calls') or {}
    written = ['discard.pt']
    for h in ('riichi', 'chow', 'pong', 'kong'):
        out = os.path.join(out_dir, f'{h}.pt')
        if h in call_nets:
            hc = dict(call_cfg.get(h, {}).get('arch') or {})
            torch.save({'model_state_dict': call_nets[h], 'head_type': h,
                        'config': hc, 'rl2_step': ck.get('step')}, out)
            written.append(f'{h}.pt (RL)')
        elif sl_frozen_dir:
            src = os.path.join(sl_frozen_dir, f'{h}.pt')
            if os.path.isfile(src):
                shutil.copy2(src, out)
                written.append(f'{h}.pt (SL)')
    print(f"[export] -> {out_dir} : {', '.join(written)}", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--sl-frozen', default=None)
    a = p.parse_args()
    export(a.checkpoint, a.out_dir, a.sl_frozen)
