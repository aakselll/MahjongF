"""Convertit un checkpoint SL 279 en checkpoint V2 397 (conv1 étendue, zéros).

Au pas 0 la policy V2 est EXACTEMENT la policy SL : seules les 118 colonnes
nouvelles de la première convolution sont à zéros (adapt_weights_279_to_v2).
Le format du checkpoint est conservé ('model_state_dict' ou 'policy') ; la
config reçoit un marqueur {'v2': {...}} sans toucher aux champs existants.

Usage (PowerShell, depuis D:\\MahjongF) :
    python -m mahjong_ai.v2.convert checkpoints\\sl_unified\\discard.pt ^
           checkpoints\\sl_unified_v2\\discard.pt
    # ou tout un dossier de réseaux SL :
    python -m mahjong_ai.v2.convert checkpoints\\sl_unified checkpoints\\sl_unified_v2
"""
import sys
from pathlib import Path

import torch

from mahjong_ai.v2.features import N_BASE, V2_IN_CHANNELS
from mahjong_ai.v2.model import adapt_weights_279_to_v2


def convert_file(src: Path, dst: Path) -> None:
    ck = torch.load(src, map_location='cpu', weights_only=False)
    if 'model_state_dict' in ck:
        key = 'model_state_dict'
    elif 'policy' in ck:
        key = 'policy'
    else:
        raise SystemExit(f"{src}: clés inattendues {list(ck)}")
    sd = dict(ck[key])
    n_conv = sum(1 for k, v in sd.items()
                 if k.endswith('input_conv.weight') and v.ndim == 4
                 and v.shape[1] == N_BASE)
    if n_conv == 0:
        already = any(k.endswith('input_conv.weight') and v.ndim == 4
                      and v.shape[1] == V2_IN_CHANNELS for k, v in sd.items())
        print(f"[convert] {src.name}: conv1 {N_BASE}c absente "
              f"({'déjà 397 — copie' if already else 'layout inconnu — copie'})")
        new_sd = sd
    else:
        new_sd = adapt_weights_279_to_v2(sd)
        print(f"[convert] {src.name}: conv1 279 -> 397 "
              f"({n_conv} entrée(s), 118 colonnes à zéros)")
    out = dict(ck)
    out[key] = new_sd
    cfg = dict(out.get('config', {}) or {})
    cfg['v2'] = {'extra_channels': V2_IN_CHANNELS - N_BASE,
                 'in_channels': V2_IN_CHANNELS,
                 'layout': 'V2_GROUPS v1 (LISEZMOI_V2.md §2)'}
    out['config'] = cfg
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)
    print(f"[convert]   -> {dst}")


def main(argv) -> None:
    if len(argv) != 3:
        print(__doc__)
        sys.exit(2)
    src, dst = Path(argv[1]), Path(argv[2])
    if src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        pts = sorted(src.glob('*.pt'))
        if not pts:
            raise SystemExit(f"{src}: aucun .pt trouvé")
        for p in pts:
            convert_file(p, dst / p.name)
    else:
        convert_file(src, dst)


if __name__ == '__main__':
    main(sys.argv)
