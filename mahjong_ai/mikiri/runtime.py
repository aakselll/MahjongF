# Binding ctypes Mikiri VENDU (copie conforme de Miai Riichi Viewer).
# Source : https://github.com/nanomena/mikiri (bindings/python/mikiri),
# version livree dans Miai-Riichi-Viewer-0.93.build261219 (resources/app).
# Licence MIT du moteur et du binding : voir miai_engine/Licenses/Mikiri-MIT.txt.
# Copie vendue telle quelle ; le sniffer importe mahjong_ai.mikiri.
"""Zero-GIL Python ctypes binding over ``libmikiri_c``.

Every C call via ``ctypes.CDLL`` releases the Python GIL automatically, allowing
true multi-threaded server inference sharing one immutable ``MikiriModelHandle``.
"""

from __future__ import annotations

import ctypes
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen = True)
class BotScoring:
    """Finish bonuses in raw points and conversion of an option value to pt."""
    place_points: tuple[float, ...]
    points_per_pt: int
    _pt_per_unit: float

    def pt(self, value: float) -> float:
        return value * self._pt_per_unit


class _CModelInfo(ctypes.Structure):
    _fields_ = [
        ("layers", ctypes.c_int32),
        ("width", ctypes.c_int32),
        ("keys", ctypes.c_int32),
        ("tile_keys", ctypes.c_int32),
        ("slots", ctypes.c_int32),
        ("cell_vocab", ctypes.c_int32),
        ("tile_families", ctypes.c_int32),
        ("global_actions", ctypes.c_int32),
        ("actions", ctypes.c_int32),
        ("window", ctypes.c_int32),
        ("players", ctypes.c_int32),
        ("physical_tiles", ctypes.c_int32),
        ("has_outcome", ctypes.c_int32),
        ("ending_classes", ctypes.c_int32),
        ("opponents", ctypes.c_int32),
        ("tile_danger_classes", ctypes.c_int32),
        ("value_bins", ctypes.c_int32),
        ("value_min", ctypes.c_float),
        ("value_max", ctypes.c_float),
        ("temperature_unit", ctypes.c_float),
    ]


class _CRingInfo(ctypes.Structure):
    _fields_ = [
        ("temporal_kv_heads", ctypes.c_int32),
        ("temporal_head_dim", ctypes.c_int32),
        ("is_bf16", ctypes.c_int32),
        ("model_sha256", ctypes.c_uint8 * 32),
    ]


@dataclass(frozen = True)
class MikiriModelInfo:
    layers: int
    width: int
    keys: int
    tile_keys: int
    slots: int
    cell_vocab: int
    tile_families: int
    global_actions: int
    actions: int
    window: int
    temporal_kv_heads: int
    temporal_head_dim: int
    is_bf16: bool
    players: int
    physical_tiles: int
    has_outcome: bool
    ending_classes: int
    opponents: int
    tile_danger_classes: int
    value_bins: int
    value_support: tuple[float, float]
    temperature_unit: float
    model_sha256: bytes


@dataclass(frozen = True)
class MikiriOutput:
    logits: np.ndarray
    probabilities: np.ndarray
    outcome_action_probs: np.ndarray | None
    outcome_tile_danger: np.ndarray | None
    outcome_value_probs: np.ndarray | None
    outcome_temperature: np.ndarray | None


class MikiriLibrary:
    """Loaded ``libmikiri_c`` shared library with typed C ABI signatures."""

    def __init__(self, library_path: Path | str) -> None:
        self._workspace_lock = threading.Lock()
        self._idle_workspaces: list[int] = []
        self._models = 0
        self.path = Path(library_path)
        self._lib = ctypes.CDLL(str(self.path))
        vp = ctypes.c_void_p
        i16p = ctypes.POINTER(ctypes.c_int16)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        f32p = ctypes.POINTER(ctypes.c_float)

        self._lib.mikiri_last_error.argtypes = []
        self._lib.mikiri_last_error.restype = ctypes.c_char_p
        self._lib.mikiri_bot_id.argtypes = [ctypes.c_int32, ctypes.c_size_t]
        self._lib.mikiri_bot_id.restype = ctypes.c_char_p
        doubles = ctypes.POINTER(ctypes.c_double)
        self._lib.mikiri_bot_scoring_v2.argtypes = [ctypes.c_int32, ctypes.c_char_p, doubles, ctypes.POINTER(ctypes.c_int32), doubles]
        self._lib.mikiri_bot_scoring_v2.restype = ctypes.c_int32
        self._lib.mikiri_load_bots.argtypes = []
        self._lib.mikiri_load_bots.restype = ctypes.c_int32
        if self._lib.mikiri_load_bots():
            raise RuntimeError(self.last_error())

        self._lib.mikiri_model_load_file.argtypes = [ctypes.c_char_p]
        self._lib.mikiri_model_load_file.restype = vp

        self._lib.mikiri_model_load_bytes.argtypes = [u8p, ctypes.c_size_t]
        self._lib.mikiri_model_load_bytes.restype = vp

        self._lib.mikiri_model_destroy.argtypes = [vp]
        self._lib.mikiri_model_destroy.restype = None

        self._lib.mikiri_model_info.argtypes = [vp, ctypes.POINTER(_CModelInfo)]
        self._lib.mikiri_model_info.restype = ctypes.c_int32

        self._lib.mikiri_model_ring_info.argtypes = [vp, ctypes.POINTER(_CRingInfo)]
        self._lib.mikiri_model_ring_info.restype = ctypes.c_int32

        self._lib.mikiri_ring_create.argtypes = [vp]
        self._lib.mikiri_ring_create.restype = vp

        self._lib.mikiri_ring_wrap_external.argtypes = [
            vp, u8p, ctypes.c_size_t, ctypes.c_int64, ctypes.c_char_p,
        ]
        self._lib.mikiri_ring_wrap_external.restype = vp

        self._lib.mikiri_ring_clone.argtypes = [vp]
        self._lib.mikiri_ring_clone.restype = vp

        self._lib.mikiri_ring_reset.argtypes = [vp]
        self._lib.mikiri_ring_reset.restype = None

        self._lib.mikiri_ring_position.argtypes = [vp]
        self._lib.mikiri_ring_position.restype = ctypes.c_int64

        self._lib.mikiri_ring_valid_length.argtypes = [vp]
        self._lib.mikiri_ring_valid_length.restype = ctypes.c_int32

        self._lib.mikiri_ring_storage_bytes.argtypes = [vp]
        self._lib.mikiri_ring_storage_bytes.restype = ctypes.c_size_t

        self._lib.mikiri_ring_destroy.argtypes = [vp]
        self._lib.mikiri_ring_destroy.restype = None

        self._lib.mikiri_workspace_create.argtypes = []
        self._lib.mikiri_workspace_create.restype = vp

        self._lib.mikiri_workspace_destroy.argtypes = [vp]
        self._lib.mikiri_workspace_destroy.restype = None

        step_args = [
            vp, vp, vp, i16p, u8p, ctypes.c_int32, ctypes.c_int32,
            f32p, f32p, f32p, f32p, f32p, f32p,
        ]
        self._lib.mikiri_advance_v2.argtypes = step_args
        self._lib.mikiri_advance_v2.restype = ctypes.c_int32

        self._lib.mikiri_probe_v2.argtypes = step_args
        self._lib.mikiri_probe_v2.restype = ctypes.c_int32

        self._lib.mikiri_advance_batch_v2.argtypes = [
            vp, ctypes.POINTER(vp), ctypes.c_int32, vp, i16p, u8p, ctypes.c_int32,
            ctypes.c_int32, f32p, f32p, f32p, f32p, f32p, f32p,
        ]
        self._lib.mikiri_advance_batch_v2.restype = ctypes.c_int32

        i32p = ctypes.POINTER(ctypes.c_int32)
        u16p = ctypes.POINTER(ctypes.c_uint16)
        i8p = ctypes.POINTER(ctypes.c_int8)
        u64p = ctypes.POINTER(ctypes.c_uint64)

        self._lib.mikiri_projector_create_v2.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p, i32p,
        ]
        self._lib.mikiri_projector_create_v2.restype = vp
        self._lib.mikiri_projector_destroy.argtypes = [vp]
        self._lib.mikiri_projector_destroy.restype = None
        self._lib.mikiri_projector_step.argtypes = [vp, ctypes.c_char_p, ctypes.c_int32, i16p, u8p]
        self._lib.mikiri_projector_step.restype = ctypes.c_char_p

        self._lib.mikiri_session_create_v2.argtypes = [
            vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32,
        ]
        self._lib.mikiri_session_create_v2.restype = vp

        self._lib.mikiri_session_destroy.argtypes = [vp]
        self._lib.mikiri_session_destroy.restype = None

        self._lib.mikiri_session_reset_hand.argtypes = [vp]
        self._lib.mikiri_session_reset_hand.restype = None

        self._lib.mikiri_session_cache_bytes.argtypes = [vp]
        self._lib.mikiri_session_cache_bytes.restype = ctypes.c_size_t

        self._lib.mikiri_session_export_cache.argtypes = [vp, vp, ctypes.c_size_t]
        self._lib.mikiri_session_export_cache.restype = ctypes.c_int32

        self._lib.mikiri_session_import_cache.argtypes = [vp, ctypes.c_char_p, ctypes.c_size_t]
        self._lib.mikiri_session_import_cache.restype = ctypes.c_int32

        self._lib.mikiri_session_feed_json.argtypes = [vp, ctypes.c_char_p, ctypes.c_int32]
        self._lib.mikiri_session_feed_json.restype = ctypes.c_char_p

        self._lib.mikiri_session_probe_json.argtypes = [vp, ctypes.c_char_p, ctypes.c_int32]
        self._lib.mikiri_session_probe_json.restype = ctypes.c_char_p

        self._lib.mikiri_session_apply_and_project.argtypes = [
            vp, ctypes.c_char_p, i16p, u8p, i32p, i32p,
        ]
        self._lib.mikiri_session_apply_and_project.restype = ctypes.c_int32

        self._lib.mikiri_session_format_external_result_json.argtypes = [
            vp, f32p, f32p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p, f32p, f32p, f32p, f32p,
        ]
        self._lib.mikiri_session_format_external_result_json.restype = ctypes.c_char_p

        self._lib.mikiri_riichi_private_distances.argtypes = [
            i32p, u16p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            i8p, i8p, u64p,
        ]
        self._lib.mikiri_riichi_private_distances.restype = ctypes.c_int32

    def riichi_private_distances(
        self,
        hand34: np.ndarray,
        melds4: np.ndarray,
        meld_count: int,
        seat_wind: int,
        round_wind: int,
        *,
        is_3p: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = np.ascontiguousarray(hand34, dtype = np.int32)
        m = np.ascontiguousarray(melds4, dtype = np.uint16)
        if h.shape != (34,) or m.shape != (4,):
            raise ValueError("Expected hand34 shape (34,) and melds4 shape (4,).")
        tile_struct = np.empty((34, 16), dtype = np.int8)
        seat_yaku = np.empty((16,), dtype = np.int8)
        waits = np.empty((35,), dtype = np.uint64)
        rc = self._lib.mikiri_riichi_private_distances(
            h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.c_int32(int(meld_count)),
            ctypes.c_int32(int(seat_wind)),
            ctypes.c_int32(int(round_wind)),
            ctypes.c_int32(1 if is_3p else 0),
            tile_struct.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            seat_yaku.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            waits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        if rc != 0:
            raise RuntimeError(self.last_error() or "mikiri_riichi_private_distances failed")
        return tile_struct, seat_yaku, waits

    @contextmanager
    def _workspace(self) -> Iterator[int]:
        """Only scratch is shared. Each concurrent C call borrows its own buffers."""
        with self._workspace_lock:
            if self._idle_workspaces:
                ws = self._idle_workspaces.pop()
            else:
                ws = self._lib.mikiri_workspace_create()
                if not ws:
                    raise RuntimeError("Failed allocating Mikiri workspace")
        try:
            yield ws
        finally:
            with self._workspace_lock:
                self._idle_workspaces.append(ws)

    def _release_model(self) -> None:
        with self._workspace_lock:
            self._models -= 1
            if not self._models:
                while self._idle_workspaces:
                    self._lib.mikiri_workspace_destroy(self._idle_workspaces.pop())

    def last_error(self) -> str:
        raw = self._lib.mikiri_last_error()
        return raw.decode("utf-8", errors = "replace") if raw else ""

    def scoring(self, players: int, bot: str) -> BotScoring | None:
        places = (ctypes.c_double * 4)()
        scale = ctypes.c_double()
        points = ctypes.c_int32()
        status = self._lib.mikiri_bot_scoring_v2(
            players, bot.encode("utf-8"), places, ctypes.byref(points), ctypes.byref(scale)
        )
        if status < 0:
            raise RuntimeError(self.last_error())
        return BotScoring(tuple(places[:players]), points.value, scale.value) if status else None

    def bots(self, players: int) -> tuple[str, ...]:
        names = []
        while (name := self._lib.mikiri_bot_id(players, len(names))) is not None:
            names.append(name.decode("utf-8"))
        if error := self.last_error():
            raise RuntimeError(error)
        return tuple(names)

    def new_projector(self, *, players: int, seat: int, east_only: bool,
                      bot: str) -> "MikiriProjector":
        shape = (ctypes.c_int32 * 3)()
        ptr = self._lib.mikiri_projector_create_v2(
            players, seat, east_only, bot.encode("utf-8"), shape)
        if not ptr:
            raise RuntimeError(self.last_error())
        return MikiriProjector(self, ptr, tuple(shape))

    def load_file(self, model_path: Path | str) -> "MikiriModelHandle":
        ptr = self._lib.mikiri_model_load_file(str(model_path).encode("utf-8"))
        if not ptr:
            raise RuntimeError(self.last_error() or f"Failed to load Mikiri model {model_path}")
        return MikiriModelHandle(self, ptr)

    def load_bytes(self, payload: bytes) -> "MikiriModelHandle":
        buf = np.frombuffer(payload, dtype = np.uint8)
        ptr = self._lib.mikiri_model_load_bytes(
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(buf.size),
        )
        if not ptr:
            raise RuntimeError(self.last_error() or "Failed to load Mikiri model from bytes")
        return MikiriModelHandle(self, ptr)


@dataclass(frozen = True)
class ProjectedFrame:
    cells: np.ndarray
    mask: np.ndarray
    held: tuple[int, ...]
    actions: tuple[tuple[int, dict[str, Any]], ...]


class MikiriProjector:
    """One viewer's private MJAI stream without an actor or history cache."""

    def __init__(self, library: MikiriLibrary, ptr: int, shape: tuple[int, int, int]):
        self._lib, self._ptr, self.shape = library, ptr, shape

    def apply(self, event: dict[str, Any]) -> ProjectedFrame | None:
        return self._step(event, False)

    def probe(self, event: dict[str, Any]) -> ProjectedFrame | None:
        return self._step(event, True)

    def _step(self, event, probe):
        cells = np.empty(self.shape[:2], dtype = np.int16)
        mask = np.empty(self.shape[2], dtype = np.uint8)
        response = self._lib._lib.mikiri_projector_step(
            self._ptr, json.dumps(event, separators = (",", ":")).encode(), probe,
            cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        if not response:
            raise RuntimeError(self._lib.last_error())
        decision = json.loads(response)
        if decision is None:
            return None
        return ProjectedFrame(cells, mask, tuple(decision["held"]),
                              tuple((index, event) for index, event in decision["actions"]))

    def close(self) -> None:
        if self._ptr:
            self._lib._lib.mikiri_projector_destroy(self._ptr)
            self._ptr = 0

    def __del__(self) -> None:
        self.close()


class MikiriRing:
    """Caller-owned or externally-borrowed sliding KV ring history handle."""

    def __init__(self, lib: MikiriLibrary, ptr: int, *, backing: np.ndarray | None) -> None:
        self._lib = lib
        self._ptr = ptr
        # Hold the caller's backing buffer alive until the native view is destroyed.
        self._backing = backing

    def reset(self) -> None:
        self._lib._lib.mikiri_ring_reset(self._ptr)

    def clone(self) -> "MikiriRing":
        ptr = self._lib._lib.mikiri_ring_clone(self._ptr)
        if not ptr:
            raise RuntimeError(self._lib.last_error() or "Failed to clone MikiriRing")
        return MikiriRing(self._lib, ptr, backing = None)

    @property
    def position(self) -> int:
        return int(self._lib._lib.mikiri_ring_position(self._ptr))

    @property
    def valid_length(self) -> int:
        return int(self._lib._lib.mikiri_ring_valid_length(self._ptr))

    @property
    def storage_bytes(self) -> int:
        return int(self._lib._lib.mikiri_ring_storage_bytes(self._ptr))

    def close(self) -> None:
        if self._ptr:
            self._lib._lib.mikiri_ring_destroy(self._ptr)
            self._ptr = 0
        self._backing = None

    def __del__(self) -> None:
        self.close()


class MikiriModelHandle:
    """Immutable shared Mikiri model; thread-safe when callers use separate workspaces."""

    def __init__(self, lib: MikiriLibrary, ptr: int) -> None:
        self._lib = lib
        self._ptr = ptr
        with lib._workspace_lock:
            lib._models += 1
        c_info = _CModelInfo()
        if self._lib._lib.mikiri_model_info(ptr, ctypes.byref(c_info)) != 0:
            raise RuntimeError(self._lib.last_error() or "Failed reading Mikiri model info")
        ring_info = _CRingInfo()
        if self._lib._lib.mikiri_model_ring_info(ptr, ctypes.byref(ring_info)) != 0:
            raise RuntimeError(self._lib.last_error() or "Failed reading ring geometry")
        self.info = MikiriModelInfo(
            layers = int(c_info.layers),
            width = int(c_info.width),
            keys = int(c_info.keys),
            tile_keys = int(c_info.tile_keys),
            slots = int(c_info.slots),
            cell_vocab = int(c_info.cell_vocab),
            tile_families = int(c_info.tile_families),
            global_actions = int(c_info.global_actions),
            actions = int(c_info.actions),
            window = int(c_info.window),
            temporal_kv_heads = int(ring_info.temporal_kv_heads),
            temporal_head_dim = int(ring_info.temporal_head_dim),
            is_bf16 = bool(ring_info.is_bf16),
            players = int(c_info.players),
            model_sha256 = bytes(ring_info.model_sha256),
            physical_tiles = int(c_info.physical_tiles),
            has_outcome = bool(c_info.has_outcome),
            ending_classes = int(c_info.ending_classes),
            opponents = int(c_info.opponents),
            tile_danger_classes = int(c_info.tile_danger_classes),
            value_bins = int(c_info.value_bins),
            value_support = (float(c_info.value_min), float(c_info.value_max)),
            temperature_unit = float(c_info.temperature_unit),
        )

    def new_ring(self) -> MikiriRing:
        ptr = self._lib._lib.mikiri_ring_create(self._ptr)
        if not ptr:
            raise RuntimeError(self._lib.last_error() or "Failed creating MikiriRing")
        return MikiriRing(self._lib, ptr, backing = None)

    def wrap_ring(
        self,
        storage: np.ndarray,
        *,
        position: int,
        model_sha256: bytes,
    ) -> MikiriRing:
        """Create a non-owning ring view over caller-owned C-contiguous storage."""
        if storage.dtype.hasobject or not storage.flags.c_contiguous or not storage.flags.writeable:
            raise ValueError("Borrowed ring storage must be a writable C-contiguous buffer without objects.")
        if len(model_sha256) != 32:
            raise ValueError("Expected a 32-byte package digest.")
        ptr = self._lib._lib.mikiri_ring_wrap_external(
            self._ptr,
            ctypes.cast(storage.ctypes.data, ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(storage.nbytes),
            ctypes.c_int64(position),
            model_sha256,
        )
        if not ptr:
            raise RuntimeError(self._lib.last_error() or "Failed wrapping external ring storage")
        return MikiriRing(self._lib, ptr, backing = storage)

    def new_mjai_session(
        self,
        *,
        seat: int,
        bot: str,
        east_only: bool = False,
        top_k: int = 8,
    ) -> "MikiriMjaiSession":
        ptr = self._lib._lib.mikiri_session_create_v2(
            self._ptr,
            ctypes.c_int32(int(seat)),
            ctypes.c_int32(1 if east_only else 0),
            bot.encode("utf-8"),
            ctypes.c_int32(int(top_k)),
        )
        if not ptr:
            raise RuntimeError(self._lib.last_error() or "Failed creating MikiriMjaiSession")
        return MikiriMjaiSession(self, ptr)

    def _prepare_outputs(self, batch: int, frames: int, with_outcome: bool):
        info = self.info
        logits = np.empty((batch, frames, info.actions), dtype = np.float32)
        probs = np.empty((batch, frames, info.actions), dtype = np.float32)
        if with_outcome:
            out_act = np.empty((batch, frames, info.actions, info.ending_classes), dtype = np.float32)
            out_tile = np.empty(
                (batch, frames, info.physical_tiles, info.opponents, info.tile_danger_classes),
                dtype = np.float32,
            )
            value = np.empty((batch, frames, info.value_bins), dtype = np.float32)
            temperature = np.empty((batch, frames), dtype = np.float32)
            return logits, probs, out_act, out_tile, value, temperature
        return logits, probs, None, None, None, None

    def _run_single(
        self,
        fn,
        ring: MikiriRing,
        cells: np.ndarray,
        legal_masks: np.ndarray,
        with_outcome: bool,
    ) -> MikiriOutput:
        c = np.ascontiguousarray(cells, dtype = np.int16)
        m = np.ascontiguousarray(legal_masks, dtype = np.uint8)
        if c.ndim == 2:
            c = c[None, :, :]
        if m.ndim == 1:
            m = m[None, :]
        frames = int(c.shape[0])
        if c.shape != (frames, self.info.keys, self.info.slots):
            raise ValueError(f"Expected cells shape {(frames, self.info.keys, self.info.slots)}, got {c.shape}.")
        if m.shape != (frames, self.info.actions):
            raise ValueError(f"Expected legal_masks shape {(frames, self.info.actions)}, got {m.shape}.")
        logits, probs, out_act, out_tile, value, temperature = self._prepare_outputs(1, frames, with_outcome)
        f32p = ctypes.POINTER(ctypes.c_float)
        with self._lib._workspace() as ws:
            rc = fn(
                self._ptr,
                ring._ptr,
                ws,
                c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int32(frames),
                ctypes.c_int32(1 if with_outcome else 0),
                logits.ctypes.data_as(f32p),
                probs.ctypes.data_as(f32p),
                out_act.ctypes.data_as(f32p) if out_act is not None else ctypes.cast(0, f32p),
                out_tile.ctypes.data_as(f32p) if out_tile is not None else None,
                value.ctypes.data_as(f32p) if value is not None else None,
                temperature.ctypes.data_as(f32p) if temperature is not None else None,
            )
        if rc != 0:
            raise RuntimeError(self._lib.last_error() or "Mikiri inference failed")
        return MikiriOutput(
            logits = logits[0],
            probabilities = probs[0],
            outcome_action_probs = out_act[0] if out_act is not None else None,
            outcome_value_probs = value[0] if with_outcome else None,
            outcome_temperature = temperature[0] if with_outcome else None,
            outcome_tile_danger = out_tile[0] if out_tile is not None else None,
        )

    def advance(
        self,
        ring: MikiriRing,
        cells: np.ndarray,
        legal_masks: np.ndarray,
        *,
        with_outcome: bool = False,
    ) -> MikiriOutput:
        return self._run_single(self._lib._lib.mikiri_advance_v2, ring, cells, legal_masks, with_outcome)

    def probe(
        self,
        parent_ring: MikiriRing,
        cells: np.ndarray,
        legal_masks: np.ndarray,
        *,
        with_outcome: bool = False,
    ) -> MikiriOutput:
        return self._run_single(self._lib._lib.mikiri_probe_v2, parent_ring, cells, legal_masks, with_outcome)

    def advance_batch(
        self,
        rings: list[MikiriRing],
        cells: np.ndarray,
        legal_masks: np.ndarray,
        *,
        with_outcome: bool = False,
    ) -> MikiriOutput:
        batch = len(rings)
        c = np.ascontiguousarray(cells, dtype = np.int16)
        m = np.ascontiguousarray(legal_masks, dtype = np.uint8)
        frames = int(c.shape[1])
        if c.shape != (batch, frames, self.info.keys, self.info.slots):
            raise ValueError(f"Expected cells shape {(batch, frames, self.info.keys, self.info.slots)}, got {c.shape}.")
        if m.shape != (batch, frames, self.info.actions):
            raise ValueError(f"Expected legal_masks shape {(batch, frames, self.info.actions)}, got {m.shape}.")
        ring_arr = (ctypes.c_void_p * batch)(*(r._ptr for r in rings))
        logits, probs, out_act, out_tile, value, temperature = self._prepare_outputs(batch, frames, with_outcome)
        f32p = ctypes.POINTER(ctypes.c_float)
        with self._lib._workspace() as ws:
            rc = self._lib._lib.mikiri_advance_batch_v2(
                self._ptr,
                ring_arr,
                ctypes.c_int32(batch),
                ws,
                c.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int32(frames),
                ctypes.c_int32(1 if with_outcome else 0),
                logits.ctypes.data_as(f32p),
                probs.ctypes.data_as(f32p),
                out_act.ctypes.data_as(f32p) if out_act is not None else ctypes.cast(0, f32p),
                out_tile.ctypes.data_as(f32p) if out_tile is not None else None,
                value.ctypes.data_as(f32p) if value is not None else None,
                temperature.ctypes.data_as(f32p) if temperature is not None else None,
            )
        if rc != 0:
            raise RuntimeError(self._lib.last_error() or "Mikiri batched inference failed")
        return MikiriOutput(
            logits = logits,
            probabilities = probs,
            outcome_action_probs = out_act,
            outcome_tile_danger = out_tile,
            outcome_value_probs = value,
            outcome_temperature = temperature,
        )

    def close(self) -> None:
        if self._ptr:
            self._lib._lib.mikiri_model_destroy(self._ptr)
            self._ptr = 0
            self._lib._release_model()

    def __del__(self) -> None:
        self.close()


class MikiriMjaiSession:
    """Stateful zero-GIL 4P/3P MJAI session backed by C++ Mikiri."""

    def __init__(self, model: MikiriModelHandle, ptr: int) -> None:
        self._model = model
        self._lib = model._lib
        self._ptr = ptr

    def reset_hand(self) -> None:
        self._lib._lib.mikiri_session_reset_hand(self._ptr)

    def format_external_result(
        self,
        logits: np.ndarray,
        probabilities: np.ndarray,
        legal_mask: np.ndarray,
        *,
        frames_consumed: int,
        is_live_write: bool,
    ) -> dict[str, Any]:
        lg = np.ascontiguousarray(logits, dtype = np.float32)
        pr = np.ascontiguousarray(probabilities, dtype = np.float32)
        mk = np.ascontiguousarray(legal_mask, dtype = np.uint8)
        actions = self._model.info.actions
        if lg.shape != (actions,) or pr.shape != (actions,) or mk.shape != (actions,):
            raise ValueError(f"Expected 1D arrays of length {actions}; got {lg.shape}, {pr.shape}, {mk.shape}.")
        f32p = ctypes.POINTER(ctypes.c_float)
        raw = self._lib._lib.mikiri_session_format_external_result_json(
            self._ptr,
            lg.ctypes.data_as(f32p),
            pr.ctypes.data_as(f32p),
            mk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int32(int(frames_consumed)),
            ctypes.c_int32(1 if is_live_write else 0),
            None, None, None, None, None,
        )
        if not raw:
            raise RuntimeError(self._lib.last_error() or "mikiri_session_format_external_result_json failed")
        return json.loads(raw.decode("utf-8"))

    def feed(self, events: dict[str, Any] | list[dict[str, Any]] | str, *, with_outcome: bool = False) -> dict[str, Any]:
        payload = events if isinstance(events, str) else json.dumps(events, separators = (",", ":"))
        raw = self._lib._lib.mikiri_session_feed_json(
            self._ptr, payload.encode("utf-8"), ctypes.c_int32(1 if with_outcome else 0),
        )
        if not raw:
            raise RuntimeError(self._lib.last_error() or "mikiri_session_feed_json failed")
        return json.loads(raw.decode("utf-8"))

    def probe(self, events: dict[str, Any] | list[dict[str, Any]] | str, *, with_outcome: bool = False) -> dict[str, Any]:
        payload = events if isinstance(events, str) else json.dumps(events, separators = (",", ":"))
        raw = self._lib._lib.mikiri_session_probe_json(
            self._ptr, payload.encode("utf-8"), ctypes.c_int32(1 if with_outcome else 0),
        )
        if not raw:
            raise RuntimeError(self._lib.last_error() or "mikiri_session_probe_json failed")
        return json.loads(raw.decode("utf-8"))

    def apply_event_only(self, event: dict[str, Any] | str) -> bool:
        """Replay one event without projection or inference. Return whether it produces a frame."""
        payload = event if isinstance(event, str) else json.dumps(event, separators = (",", ":"))
        emitted = ctypes.c_int32()
        rc = self._lib._lib.mikiri_session_apply_and_project(
            self._ptr, payload.encode("utf-8"), None, None, ctypes.byref(emitted), None,
        )
        if rc != 0:
            raise RuntimeError(self._lib.last_error())
        return bool(emitted.value)

    def export_cache(self) -> bytes:
        """Export the live portion of the native ring and any pending riichi discard."""
        size = self._lib._lib.mikiri_session_cache_bytes(self._ptr)
        data = ctypes.create_string_buffer(size)
        if self._lib._lib.mikiri_session_export_cache(self._ptr, data, size) != 0:
            raise RuntimeError(self._lib.last_error())
        return data.raw

    def import_cache(self, data: bytes) -> bool:
        """Attach a matching cache after replay. A miss leaves this session unchanged."""
        rc = self._lib._lib.mikiri_session_import_cache(self._ptr, data, len(data))
        if rc < 0:
            raise RuntimeError(self._lib.last_error())
        return bool(rc)

    def apply_and_project(
        self, event: dict[str, Any] | str,
    ) -> tuple[bool, bool, np.ndarray | None, np.ndarray | None]:
        payload = event if isinstance(event, str) else json.dumps(event, separators = (",", ":"))
        info = self._model.info
        cells = np.empty((info.keys, info.slots), dtype = np.int16)
        mask = np.empty((info.actions,), dtype = np.uint8)
        should_emit = ctypes.c_int32(0)
        reset_ring = ctypes.c_int32(0)
        rc = self._lib._lib.mikiri_session_apply_and_project(
            self._ptr,
            payload.encode("utf-8"),
            cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(should_emit),
            ctypes.byref(reset_ring),
        )
        if rc != 0:
            raise RuntimeError(self._lib.last_error() or "mikiri_session_apply_and_project failed")
        emitted = bool(should_emit.value)
        return emitted, bool(reset_ring.value), (cells if emitted else None), (mask if emitted else None)

    def close(self) -> None:
        if self._ptr:
            self._lib._lib.mikiri_session_destroy(self._ptr)
            self._ptr = 0

    def __del__(self) -> None:
        self.close()
