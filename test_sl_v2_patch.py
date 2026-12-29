"""Test bout-en-bout du patch SL V2 : parse mjai -> obs 397 -> cache -> meta.

Scenario synthetique : pov0 defausse 1m, pov1 PON (src=pov0), pov1 riichi
(tour 1), defausses suivantes. Verifications :
  S1  obs (279,34) sans v2, (397,34) avec v2
  S2  riichi_tile / recency_riichi du siege 1 sur le 9s (tour 1)
  S3  melds_source du siege 1 : tuile 1m, source relative 3 (kamicha)
  S4  tiles_seen compte les melds
  S5  _parse_one_file : 2-tuple -> 279 (compat), 3-tuple -> 397 uint8
  S6  PolicyDataset v2 : cache -> meta 397/version 3, samples (397,34)
  S7  PolicyDataset legacy sur un cache V2 -> RuntimeError (protection)
  S8  load_multitask_samples : arrays (cap, 397, 34)
"""
import os
import pickle
import sys
import tempfile

import numpy as np
import zstandard as zstd

sys.path.insert(0, os.getcwd())  # lancer depuis la racine du depot

from mahjong_ai.sl.mjai_parser import events_to_samples_all_povs
from mahjong_ai.sl.dataset import PolicyDataset, discover_files, _parse_one_file
from mahjong_ai.sl.multitask_data import (
    check_cache_meta, load_multitask_samples)

IDX = 0  # tuile 1m


def game_events():
    tehais = [
        ["1m", "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
         "1p", "2p", "3p"],
        ["1m", "1m", "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s",
         "9s", "1p", "4p"],
        ["2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "1m", "9m",
         "1s", "9s", "E"],
        ["N", "N", "W", "W", "P", "P", "1m", "2m", "3m", "4m",
         "5m", "6m", "7m"],
    ]
    return [
        {"type": "start_game", "names": ["a", "b", "c", "d"]},
        {"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "oya": 0,
         "honba": 0, "scores": [25000] * 4, "tehais": tehais,
         "dora_marker": "P"},
        {"type": "tsumo", "actor": 0, "pai": "9p"},
        {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False},
        {"type": "pon", "actor": 1, "pai": "1m",
         "consumed": ["1m", "1m"]},
        {"type": "dahai", "actor": 1, "pai": "9s", "tsumogiri": False},
        {"type": "tsumo", "actor": 2, "pai": "W"},
        {"type": "dahai", "actor": 2, "pai": "W", "tsumogiri": True},
        {"type": "tsumo", "actor": 3, "pai": "N"},
        {"type": "dahai", "actor": 3, "pai": "N", "tsumogiri": True},
        {"type": "tsumo", "actor": 0, "pai": "8p"},
        {"type": "dahai", "actor": 0, "pai": "8p", "tsumogiri": True},
        {"type": "tsumo", "actor": 1, "pai": "1p"},
        {"type": "reach", "actor": 1},
        {"type": "dahai", "actor": 1, "pai": "9s", "tsumogiri": False},
        {"type": "reach_accepted", "actor": 1},
        {"type": "tsumo", "actor": 2, "pai": "P"},
        {"type": "dahai", "actor": 2, "pai": "P", "tsumogiri": True},
        {"type": "end_kyoku"},
        {"type": "end_game"},
    ]


def write_zst(path):
    lines = "\n".join(
        __import__("json").dumps(e) for e in game_events()).encode()
    with open(path, "wb") as fh:
        with zstd.ZstdCompressor().stream_writer(fh) as w:
            w.write(lines)


def main():
    events = game_events()

    # S1 : formes
    s279, fmt = events_to_samples_all_povs(events, v2=False)
    s397, _ = events_to_samples_all_povs(events, v2=True)
    assert fmt == "hanchan", fmt
    assert all(np.asarray(o).shape == (279, 34) for o, _, _, _ in s279)
    assert all(np.asarray(o).shape == (397, 34) for o, _, _, _ in s397)
    assert len(s397) == len(s279)  # memes labels, obs elargies
    print(f"S1 ok : {len(s279)} samples 279, {len(s397)} samples 397")

    # S2 : riichi du siege 1 (tour 1) -> 9s (idx 26) dans riichi_tile (92..95)
    # et recency_riichi (8..11), sur les decisions du POV 1 APRES le reach.
    # On cherche parmi TOUS les samples (l'ordre des POV est celui du replay).
    n_riichi = n_meld = n_seen = 0
    for o, a, act, _ in s397:
        v2 = np.asarray(o)[279:]
        n_riichi += (v2[93, 26] == 1.0) + (v2[9, 26] == 1.0)
        n_meld += (v2[111, IDX] == 1.0)
        n_seen += (v2[105, IDX] == 1.0)
    assert n_riichi >= 2, ("riichi_tile/recency_riichi", n_riichi)
    print(f"S2 ok : riichi_tile/recency_riichi siege 1 = 9s "
          f"({n_riichi} canaux actifs)")

    # S3 : melds_source siege 1, source 0 -> rel=(0-1)%4=3 (kamicha),
    # rows melds_source = 106..117 ; s=1 -> rows 109..111, rel 3 -> 111
    assert n_meld >= 1, ("melds_source", n_meld)
    print(f"S3 ok : melds_source pon (1m x3, kamicha) ({n_meld} obs)")

    # S4 : tiles_seen inclut le pon : hand0 2 + meld 3 + hand2 1 + hand3 1 = 7
    # -> clippe a 1.0
    assert n_seen >= 1, ("tiles_seen", n_seen)
    print(f"S4 ok : tiles_seen avec melds ({n_seen} obs)")

    with tempfile.TemporaryDirectory() as td:
        gz = os.path.join(td, "game.mjai.json.zst")
        write_zst(gz)

        # S5 : _parse_one_file, 2-tuple (compat 279) puis 3-tuple (V2)
        fid, smp, _ = _parse_one_file((0, gz))
        assert smp and np.asarray(smp[0][0]).shape == (279, 34)
        fid, smp, _ = _parse_one_file((0, gz, True))
        assert smp and np.asarray(smp[0][0]).shape == (397, 34)
        assert smp[0][0].dtype == np.uint8
        o8 = np.asarray(smp[0][0])
        assert o8[279:].max() == 255 and o8[279:].min() >= 0
        print("S5 ok : _parse_one_file 2-tuple->279, 3-tuple->397 uint8")

        # S6 : PolicyDataset V2 -> cache + meta
        cdir = os.path.join(td, "cache_v2")
        files = discover_files(td, max_files=None)
        files = [f for f in files if f.endswith(".zst")]
        ds = PolicyDataset(files, "discard",
                           cache_path=os.path.join(cdir, "samples_all.pkl"),
                           verbose=False, parse_workers=1, max_samples=None,
                           v2_channels=True)
        assert ds.n_channels == 397
        assert ds.samples[0][0].shape == (397, 34)
        with open(os.path.join(cdir, "_meta.pkl"), "rb") as f:
            meta = pickle.load(f)
        assert meta["n_channels"] == 397 and meta["sample_version"] == 3
        shards, n_ch = check_cache_meta(cdir)
        assert n_ch == 397 and len(shards) >= 1
        print("S6 ok : cache V2 (meta 397/3), samples (397,34)")

        # S7 : legacy sur un cache V2 -> refuse
        try:
            PolicyDataset(files, "discard",
                          cache_path=os.path.join(cdir, "samples_all.pkl"),
                          verbose=False, parse_workers=1, max_samples=None,
                          v2_channels=False)
            raise AssertionError("legacy sur cache V2 aurait du echouer")
        except RuntimeError as e:
            assert "incompatible" in str(e)
        print("S7 ok : cache V2 refuse en --legacy-279")

        # S8 : load_multitask_samples -> arrays (cap, 397, 34)
        caps = {"discard": 50, "riichi": 50, "chow": 50, "pong": 50,
                "kong": 50}
        data = load_multitask_samples(cdir, caps, seed=42, verbose=False)
        for h, d in data.items():
            if len(d["labels"]):
                assert d["obs"].shape[1:] == (397, 34), (h, d["obs"].shape)
        print("S8 ok : load_multitask_samples (n,397,34)")

    print("\n8/8 OK")


if __name__ == "__main__":
    main()
