"""WorldReplayBank Consolidation, Gauge-Drift Prevention & Plasticity Maintenance (Slice CT-5).

Implements RFC §3.4 & §4 Slice CT-5:
  1. ``WorldReplayBank``:
     - Stores per-game contiguous ``T = 128``-tick trajectory chunks (``128`` chunks =
       ``16,384`` agent-ticks per game by default), episode-start-aligned (``burn_in = 0``)
       or mid-episode with ``burn_in = 16`` warmup ticks.
     - Persists atomically as compressed ``.npz`` with ``fp16`` structured sensors and
       teacher targets ``{obs_g, act_g, prev_act_g, done_g, done_prev_g, alive_g,
       stance_mask_g, radio_mask_g, teacher_logits_g, teacher_h_t, teacher_z_phys,
       teacher_z_social}`` plus optional ``nav_obs`` / ``rule_card`` / ``clock_ratio``.
     - CT-4 multimodal teachers add ``audio_obs`` (raw envelopes, 64 values per agent-tick) and,
       for pixel stems, ``vis_tokens`` + ``vis_valid``: the visual tokens the teacher's encoder
       actually attended to (``K_vis x d_model``, latched across ticks when
       ``visual_refresh_stride > 1``), not the ``64 x 64 x 3`` frames. See
       ``harvest_tactiswarm_replay_bank`` for the size trade-off.
     - Pre-stages tensors onto target device (pure-GPU consolidation with zero CPU-GPU copies
       or old-game simulator calls during training).
  2. ``compute_replay_consolidation_loss``:
     - Computes ``L_teacher_KL + L_latent_align + L_JEPA + L_ctx_align + L_tc_sigreg``,
       where ``L_ctx_align = ||z_phys - sg(z_phys^T)||_2^2 + ||z_social - sg(z_social^T)||_2^2``
       prevents ``z_phys`` / ``jepa.dyn_film`` gauge co-rotation, and ``tc_sigreg_loss`` is
       always computed per-game over ``(T, B, d_model)`` trajectories so per-game means are
       preserved.
  3. Plasticity Maintenance:
     - Per-layer **Dormant Neuron Fraction** (``compute_dormant_neuron_fraction``,
       ``DormantNeuronTracker``, ``measure_dormant_neuron_fraction``): fraction of ``SiLU``
       units below ``1%`` of layer mean absolute activation (Sokar et al. 2023).
     - Soft quadratic row-norm hinge penalty strictly above ``1.25x`` the parent checkpoint's
       initial max row norm (``snapshot_initial_max_row_norms``, ``compute_row_norm_hinge_loss``,
       ``RowNormHingeRegularizer``) — exact ``0.0`` at step 0, never clipping pre-existing weights.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any
import uuid

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sim.contract import (
    MAP_POOLS,
    NUM_AIM_DELTAS,
    NUM_STANCE_ACTS,
    NUM_STANCE_ACTS_DYN,
    RULE_AMMO_CQB,
    RULE_DYNAMIC_MOVEMENT,
    RULE_FINE_AIM,
    RULE_TACTICAL_REALISM,
)
from src.model import (
    ACTION_OH_DIM,
    STANCE_MASK_FILL,
    TactiSwarmAgent,
    compute_move_mask,
    compute_stance_mask,
    encode_factored_action,
    masked_categorical_kl,
    tc_sigreg_loss,
)
from src.world_core import GameAdapter, MultiGameWorldModel, WorldCore

DEFAULT_REPLAY_CHUNKS: int = 128
DEFAULT_REPLAY_CHUNK_LEN: int = 128


def _to_fp16_np(arr: np.ndarray | torch.Tensor) -> np.ndarray:
    a = arr.detach().cpu().numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr)
    if a.dtype == np.bool_ or np.issubdtype(a.dtype, np.integer):
        return a.copy()
    return a.astype(np.float16, copy=True)


def _to_bool_np(arr: np.ndarray | torch.Tensor) -> np.ndarray:
    a = arr.detach().cpu().numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr)
    return a.astype(np.bool_, copy=True)


@dataclass
class ReplayGameBuffer:
    """Contiguous ``(N, T, ...)`` trajectory chunk store for one game inside ``WorldReplayBank``."""

    game_id: str
    clock_ratio: float
    chunk_len: int
    burn_in: int
    episode_aligned: bool
    obs_g: dict[str, np.ndarray]
    act_g: np.ndarray
    prev_act_g: np.ndarray
    done_g: np.ndarray
    done_prev_g: np.ndarray
    alive_g: np.ndarray
    teacher_logits_g: dict[str, np.ndarray]
    teacher_h_t: np.ndarray
    teacher_z_phys: np.ndarray
    teacher_z_social: np.ndarray
    stance_mask_g: np.ndarray | None = None
    radio_mask_g: np.ndarray | None = None
    callout_mask_g: np.ndarray | None = None
    teacher_z_macro: np.ndarray | None = None
    extra_meta: dict[str, Any] = field(default_factory=dict)

    @property
    def num_chunks(self) -> int:
        return int(self.act_g.shape[0])

    @property
    def total_agent_ticks(self) -> int:
        return int(self.act_g.shape[0] * self.act_g.shape[1])


class WorldReplayBank:
    """Multi-game trajectory replay bank for pure-device consolidation (RFC §3.4, Slice CT-5).

    Stores per-game ``(N, T, ...)`` contiguous trajectory chunks (default ``128`` chunks ×
    ``T = 128`` ticks = ``16,384`` agent-ticks per game) in compressed ``.npz`` (``fp16`` for
    structured sensors and teacher targets) and lazily caches device-native tensors so
    consolidation minibatches run purely on GPU/device with zero host transfers.
    """

    def __init__(
        self,
        *,
        max_chunks: int = DEFAULT_REPLAY_CHUNKS,
        chunk_len: int = DEFAULT_REPLAY_CHUNK_LEN,
        burn_in: int = 0,
    ) -> None:
        self.max_chunks = int(max_chunks)
        self.chunk_len = int(chunk_len)
        self.burn_in = int(burn_in)
        if self.max_chunks <= 0 or self.chunk_len <= 0:
            raise ValueError(f"max_chunks and chunk_len must be > 0, got {max_chunks}, {chunk_len}")
        if self.burn_in < 0 or self.burn_in >= self.chunk_len:
            raise ValueError(f"burn_in must satisfy 0 <= burn_in < chunk_len, got {burn_in} vs {chunk_len}")
        self._games: dict[str, ReplayGameBuffer] = {}
        self._device_cache: dict[tuple[str, str], dict[str, Any]] = {}

    @property
    def game_ids(self) -> tuple[str, ...]:
        return tuple(self._games.keys())

    def __len__(self) -> int:
        return sum(buf.num_chunks for buf in self._games.values())

    def get_game(self, game_id: str) -> ReplayGameBuffer:
        if game_id not in self._games:
            raise KeyError(f"Game {game_id!r} not in WorldReplayBank; available={list(self._games.keys())}")
        return self._games[game_id]

    def add_chunks(
        self,
        game_id: str,
        *,
        clock_ratio: float = 1.0,
        obs_g: Mapping[str, np.ndarray | torch.Tensor],
        act_g: np.ndarray | torch.Tensor,
        prev_act_g: np.ndarray | torch.Tensor,
        done_g: np.ndarray | torch.Tensor,
        done_prev_g: np.ndarray | torch.Tensor,
        alive_g: np.ndarray | torch.Tensor,
        teacher_logits_g: Mapping[str, np.ndarray | torch.Tensor],
        teacher_h_t: np.ndarray | torch.Tensor,
        teacher_z_phys: np.ndarray | torch.Tensor,
        teacher_z_social: np.ndarray | torch.Tensor,
        stance_mask_g: np.ndarray | torch.Tensor | None = None,
        radio_mask_g: np.ndarray | torch.Tensor | None = None,
        callout_mask_g: np.ndarray | torch.Tensor | None = None,
        teacher_z_macro: np.ndarray | torch.Tensor | None = None,
        burn_in: int | None = None,
        episode_aligned: bool | None = None,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> int:
        """Append one or more ``(N, T, ...)`` (or single ``(T, ...)``) chunks for ``game_id``.

        Keeps the most recent ``self.max_chunks`` chunks per game. Returns updated chunk count.
        """
        gid = str(game_id).strip()
        if not gid:
            raise ValueError("game_id must be a non-empty string")
        rho = float(clock_ratio)
        if not math.isfinite(rho) or rho <= 0.0:
            raise ValueError(f"clock_ratio must be finite and > 0, got {clock_ratio}")

        act_raw = _to_fp16_np(act_g)
        unbatched = act_raw.ndim == 2

        def _ensure_batched(x: np.ndarray) -> np.ndarray:
            return x[None, ...] if unbatched else x

        act_np = _ensure_batched(act_raw)
        prev_act_np = _ensure_batched(_to_fp16_np(prev_act_g))
        done_np = _ensure_batched(_to_bool_np(done_g))
        done_prev_np = _ensure_batched(_to_bool_np(done_prev_g))
        alive_np = _ensure_batched(_to_bool_np(alive_g))
        th_np = _ensure_batched(_to_fp16_np(teacher_h_t))
        tzp_np = _ensure_batched(_to_fp16_np(teacher_z_phys))
        tzs_np = _ensure_batched(_to_fp16_np(teacher_z_social))

        n_new, t_len = int(act_np.shape[0]), int(act_np.shape[1])
        bi = self.burn_in if burn_in is None else int(burn_in)
        if bi < 0 or bi >= t_len:
            raise ValueError(f"burn_in ({bi}) must satisfy 0 <= burn_in < T ({t_len})")
        ep_aligned = bool(bi == 0) if episode_aligned is None else bool(episode_aligned)

        for name, arr in (
            ("prev_act_g", prev_act_np),
            ("done_g", done_np),
            ("done_prev_g", done_prev_np),
            ("alive_g", alive_np),
            ("teacher_h_t", th_np),
            ("teacher_z_phys", tzp_np),
            ("teacher_z_social", tzs_np),
        ):
            if arr.shape[0] != n_new or arr.shape[1] != t_len:
                raise ValueError(
                    f"Shape mismatch for {name}: expected ({n_new}, {t_len}, ...), got {arr.shape}"
                )

        obs_np: dict[str, np.ndarray] = {}
        for k, v in obs_g.items():
            if v is None:
                continue
            a = _ensure_batched(_to_fp16_np(v))
            if a.shape[0] != n_new or a.shape[1] != t_len:
                raise ValueError(
                    f"obs_g[{k!r}] shape mismatch: expected ({n_new}, {t_len}, ...), got {a.shape}"
                )
            obs_np[str(k)] = a

        tlog_np: dict[str, np.ndarray] = {}
        for k, v in teacher_logits_g.items():
            a = _ensure_batched(_to_fp16_np(v))
            if a.shape[0] != n_new or a.shape[1] != t_len:
                raise ValueError(
                    f"teacher_logits_g[{k!r}] shape mismatch: expected ({n_new}, {t_len}, ...), got {a.shape}"
                )
            tlog_np[str(k)] = a

        sm_np = _ensure_batched(_to_bool_np(stance_mask_g)) if stance_mask_g is not None else None
        rm_np = _ensure_batched(_to_bool_np(radio_mask_g)) if radio_mask_g is not None else None
        cm_np = _ensure_batched(_to_bool_np(callout_mask_g)) if callout_mask_g is not None else None
        tzm_np = _ensure_batched(_to_fp16_np(teacher_z_macro)) if teacher_z_macro is not None else None

        # Invalidate cached device tensors for this game.
        for cache_k in [ck for ck in self._device_cache if ck[0] == gid]:
            del self._device_cache[cache_k]

        if gid not in self._games:
            cap = self.max_chunks
            sl = slice(-cap, None) if n_new > cap else slice(None)
            self._games[gid] = ReplayGameBuffer(
                game_id=gid,
                clock_ratio=rho,
                chunk_len=t_len,
                burn_in=bi,
                episode_aligned=ep_aligned,
                obs_g={k: v[sl] for k, v in obs_np.items()},
                act_g=act_np[sl],
                prev_act_g=prev_act_np[sl],
                done_g=done_np[sl],
                done_prev_g=done_prev_np[sl],
                alive_g=alive_np[sl],
                teacher_logits_g={k: v[sl] for k, v in tlog_np.items()},
                teacher_h_t=th_np[sl],
                teacher_z_phys=tzp_np[sl],
                teacher_z_social=tzs_np[sl],
                stance_mask_g=sm_np[sl] if sm_np is not None else None,
                radio_mask_g=rm_np[sl] if rm_np is not None else None,
                callout_mask_g=cm_np[sl] if cm_np is not None else None,
                teacher_z_macro=tzm_np[sl] if tzm_np is not None else None,
                extra_meta=dict(extra_meta or {}),
            )
            return self._games[gid].num_chunks

        buf = self._games[gid]
        if buf.chunk_len != t_len:
            raise ValueError(f"Chunk length mismatch for {gid!r}: existing T={buf.chunk_len}, new T={t_len}")
        if not math.isclose(buf.clock_ratio, rho, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(
                f"clock_ratio mismatch for {gid!r}: existing={buf.clock_ratio}, new={rho}"
            )
        if buf.burn_in != bi:
            raise ValueError(f"burn_in mismatch for {gid!r}: existing={buf.burn_in}, new={bi}")
        if set(obs_np.keys()) != set(buf.obs_g.keys()):
            raise ValueError(
                f"obs_g keys mismatch for {gid!r}: existing={sorted(buf.obs_g)}, new={sorted(obs_np)}"
            )
        if set(tlog_np.keys()) != set(buf.teacher_logits_g.keys()):
            raise ValueError(
                f"teacher_logits_g keys mismatch for {gid!r}: existing={sorted(buf.teacher_logits_g)}, new={sorted(tlog_np)}"
            )
        if (buf.stance_mask_g is None) != (sm_np is None):
            raise ValueError(f"stance_mask_g presence mismatch when appending chunks for {gid!r}")
        if (buf.radio_mask_g is None) != (rm_np is None):
            raise ValueError(f"radio_mask_g presence mismatch when appending chunks for {gid!r}")
        if (buf.callout_mask_g is None) != (cm_np is None):
            raise ValueError(f"callout_mask_g presence mismatch when appending chunks for {gid!r}")
        if (buf.teacher_z_macro is None) != (tzm_np is None):
            raise ValueError(f"teacher_z_macro presence mismatch when appending chunks for {gid!r}")

        def _cat_cap(old: np.ndarray, new: np.ndarray) -> np.ndarray:
            merged = np.concatenate([old, new], axis=0)
            return merged[-self.max_chunks :] if merged.shape[0] > self.max_chunks else merged

        buf.obs_g = {k: _cat_cap(buf.obs_g[k], obs_np[k]) for k in buf.obs_g}
        buf.act_g = _cat_cap(buf.act_g, act_np)
        buf.prev_act_g = _cat_cap(buf.prev_act_g, prev_act_np)
        buf.done_g = _cat_cap(buf.done_g, done_np)
        buf.done_prev_g = _cat_cap(buf.done_prev_g, done_prev_np)
        buf.alive_g = _cat_cap(buf.alive_g, alive_np)
        buf.teacher_logits_g = {k: _cat_cap(buf.teacher_logits_g[k], tlog_np[k]) for k in buf.teacher_logits_g}
        buf.teacher_h_t = _cat_cap(buf.teacher_h_t, th_np)
        buf.teacher_z_phys = _cat_cap(buf.teacher_z_phys, tzp_np)
        buf.teacher_z_social = _cat_cap(buf.teacher_z_social, tzs_np)
        if buf.stance_mask_g is not None and sm_np is not None:
            buf.stance_mask_g = _cat_cap(buf.stance_mask_g, sm_np)
        if buf.radio_mask_g is not None and rm_np is not None:
            buf.radio_mask_g = _cat_cap(buf.radio_mask_g, rm_np)
        if buf.callout_mask_g is not None and cm_np is not None:
            buf.callout_mask_g = _cat_cap(buf.callout_mask_g, cm_np)
        if buf.teacher_z_macro is not None and tzm_np is not None:
            buf.teacher_z_macro = _cat_cap(buf.teacher_z_macro, tzm_np)
        return buf.num_chunks

    def to(self, device: str | torch.device) -> "WorldReplayBank":
        """Pre-stage all game buffers onto ``device`` for zero-copy consolidation sampling."""
        dev = torch.device(device)
        for gid in self._games:
            self._get_device_tensors(gid, dev)
        return self

    def _get_device_tensors(self, game_id: str, device: torch.device) -> dict[str, Any]:
        key = (game_id, str(device))
        cached = self._device_cache.get(key)
        if cached is not None:
            return cached
        buf = self.get_game(game_id)

        def _t(arr: np.ndarray, *, as_float: bool = False) -> torch.Tensor:
            t = torch.from_numpy(arr)
            if as_float and t.dtype == torch.float16:
                return t.to(device=device)
            return t.to(device=device)

        entry: dict[str, Any] = {
            "obs_g": {k: _t(v) for k, v in buf.obs_g.items()},
            "act_g": _t(buf.act_g),
            "prev_act_g": _t(buf.prev_act_g),
            "done_g": _t(buf.done_g),
            "done_prev_g": _t(buf.done_prev_g),
            "alive_g": _t(buf.alive_g),
            "teacher_logits_g": {k: _t(v) for k, v in buf.teacher_logits_g.items()},
            "teacher_h_t": _t(buf.teacher_h_t),
            "teacher_z_phys": _t(buf.teacher_z_phys),
            "teacher_z_social": _t(buf.teacher_z_social),
            "stance_mask_g": _t(buf.stance_mask_g) if buf.stance_mask_g is not None else None,
            "radio_mask_g": _t(buf.radio_mask_g) if buf.radio_mask_g is not None else None,
            "callout_mask_g": _t(buf.callout_mask_g) if buf.callout_mask_g is not None else None,
            "teacher_z_macro": _t(buf.teacher_z_macro) if buf.teacher_z_macro is not None else None,
        }
        self._device_cache[key] = entry
        return entry

    def sample_minibatch(
        self,
        game_id: str,
        batch_size: int,
        *,
        device: str | torch.device = "cpu",
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Sample a pure-device time-major ``(T, B, ...)`` minibatch of trajectory chunks."""
        buf = self.get_game(game_id)
        dev = torch.device(device)
        dev_tensors = self._get_device_tensors(game_id, dev)
        n_avail = buf.num_chunks
        b = min(max(1, int(batch_size)), n_avail)
        if generator is not None:
            idx_gen = torch.randperm(n_avail, generator=generator, device=generator.device)[:b]
            idx = idx_gen.to(device=dev)
        else:
            idx = torch.randperm(n_avail, device=dev)[:b]

        def _take_tb(t: torch.Tensor, *, to_fp32: bool = True) -> torch.Tensor:
            sel = t.index_select(0, idx).transpose(0, 1).contiguous()  # (T, B, ...)
            if to_fp32 and sel.dtype == torch.float16:
                return sel.float()
            return sel

        obs_mb: dict[str, torch.Tensor] = {}
        for k, v in dev_tensors["obs_g"].items():
            obs_mb[k] = _take_tb(v, to_fp32=(v.dtype == torch.float16))

        tlog_mb = {k: _take_tb(v, to_fp32=True) for k, v in dev_tensors["teacher_logits_g"].items()}
        sm_mb = (
            _take_tb(dev_tensors["stance_mask_g"], to_fp32=False)
            if dev_tensors["stance_mask_g"] is not None
            else None
        )
        rm_mb = (
            _take_tb(dev_tensors["radio_mask_g"], to_fp32=False)
            if dev_tensors["radio_mask_g"] is not None
            else None
        )
        cm_mb = (
            _take_tb(dev_tensors["callout_mask_g"], to_fp32=False)
            if dev_tensors["callout_mask_g"] is not None
            else None
        )
        tzm_mb = (
            _take_tb(dev_tensors["teacher_z_macro"], to_fp32=True)
            if dev_tensors["teacher_z_macro"] is not None
            else None
        )

        return {
            "game_id": game_id,
            "clock_ratio": buf.clock_ratio,
            "burn_in": buf.burn_in,
            "obs_g": obs_mb,
            "act_g": _take_tb(dev_tensors["act_g"], to_fp32=True),
            "prev_act_g": _take_tb(dev_tensors["prev_act_g"], to_fp32=True),
            "done_g": _take_tb(dev_tensors["done_g"], to_fp32=False).bool(),
            "done_prev_g": _take_tb(dev_tensors["done_prev_g"], to_fp32=False).bool(),
            "alive_g": _take_tb(dev_tensors["alive_g"], to_fp32=False).bool(),
            "stance_mask_g": sm_mb,
            "radio_mask_g": rm_mb,
            "callout_mask_g": cm_mb,
            "teacher_logits_g": tlog_mb,
            "teacher_h_t": _take_tb(dev_tensors["teacher_h_t"], to_fp32=True),
            "teacher_z_phys": _take_tb(dev_tensors["teacher_z_phys"], to_fp32=True),
            "teacher_z_social": _take_tb(dev_tensors["teacher_z_social"], to_fp32=True),
            "teacher_z_macro": tzm_mb,
        }

    def save(self, path: str | Path) -> Path:
        """Atomically save the replay bank as a compressed ``.npz`` archive with ``fp16`` sensors."""
        p = Path(path)
        if p.suffix != ".npz":
            p = p.with_suffix(".npz")
        p.parent.mkdir(parents=True, exist_ok=True)

        meta_games: dict[str, Any] = {}
        arrays: dict[str, np.ndarray] = {}
        for gid, buf in self._games.items():
            meta_games[gid] = {
                "clock_ratio": buf.clock_ratio,
                "chunk_len": buf.chunk_len,
                "burn_in": buf.burn_in,
                "episode_aligned": buf.episode_aligned,
                "obs_keys": list(buf.obs_g.keys()),
                "logit_keys": list(buf.teacher_logits_g.keys()),
                "has_stance_mask": buf.stance_mask_g is not None,
                "has_radio_mask": buf.radio_mask_g is not None,
                "has_callout_mask": buf.callout_mask_g is not None,
                "has_teacher_z_macro": buf.teacher_z_macro is not None,
                "extra_meta": buf.extra_meta,
            }
            prefix = f"g__{gid}__"
            for k, v in buf.obs_g.items():
                arrays[f"{prefix}obs__{k}"] = v
            for k, v in buf.teacher_logits_g.items():
                arrays[f"{prefix}tlog__{k}"] = v
            arrays[f"{prefix}act_g"] = buf.act_g
            arrays[f"{prefix}prev_act_g"] = buf.prev_act_g
            arrays[f"{prefix}done_g"] = buf.done_g
            arrays[f"{prefix}done_prev_g"] = buf.done_prev_g
            arrays[f"{prefix}alive_g"] = buf.alive_g
            arrays[f"{prefix}teacher_h_t"] = buf.teacher_h_t
            arrays[f"{prefix}teacher_z_phys"] = buf.teacher_z_phys
            arrays[f"{prefix}teacher_z_social"] = buf.teacher_z_social
            if buf.stance_mask_g is not None:
                arrays[f"{prefix}stance_mask_g"] = buf.stance_mask_g
            if buf.radio_mask_g is not None:
                arrays[f"{prefix}radio_mask_g"] = buf.radio_mask_g
            if buf.callout_mask_g is not None:
                arrays[f"{prefix}callout_mask_g"] = buf.callout_mask_g
            if buf.teacher_z_macro is not None:
                arrays[f"{prefix}teacher_z_macro"] = buf.teacher_z_macro

        meta = {
            "version": 1,
            "max_chunks": self.max_chunks,
            "chunk_len": self.chunk_len,
            "burn_in": self.burn_in,
            "games": meta_games,
        }
        arrays["__meta_json__"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)

        tmp = p.with_name(f".{p.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npz")
        try:
            with tmp.open("wb") as fh:
                np.savez_compressed(fh, **arrays)
            os.replace(tmp, p)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return p

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        device: str | torch.device | None = None,
    ) -> "WorldReplayBank":
        """Load a compressed ``.npz`` ``WorldReplayBank`` and optionally stage onto ``device``."""
        p = Path(path)
        with np.load(p, allow_pickle=False) as zf:
            meta = json.loads(bytes(zf["__meta_json__"].tolist()).decode("utf-8"))
            bank = cls(
                max_chunks=int(meta["max_chunks"]),
                chunk_len=int(meta["chunk_len"]),
                burn_in=int(meta.get("burn_in", 0)),
            )
            for gid, gmeta in meta["games"].items():
                prefix = f"g__{gid}__"
                obs_g = {k: zf[f"{prefix}obs__{k}"].copy() for k in gmeta["obs_keys"]}
                tlog_g = {k: zf[f"{prefix}tlog__{k}"].copy() for k in gmeta["logit_keys"]}
                sm = zf[f"{prefix}stance_mask_g"].copy() if gmeta.get("has_stance_mask", False) else None
                rm = zf[f"{prefix}radio_mask_g"].copy() if gmeta.get("has_radio_mask", False) else None
                cm = zf[f"{prefix}callout_mask_g"].copy() if gmeta.get("has_callout_mask", False) else None
                tzm = zf[f"{prefix}teacher_z_macro"].copy() if gmeta.get("has_teacher_z_macro", False) else None
                bank._games[gid] = ReplayGameBuffer(
                    game_id=gid,
                    clock_ratio=float(gmeta["clock_ratio"]),
                    chunk_len=int(gmeta["chunk_len"]),
                    burn_in=int(gmeta.get("burn_in", 0)),
                    episode_aligned=bool(gmeta.get("episode_aligned", True)),
                    obs_g=obs_g,
                    act_g=zf[f"{prefix}act_g"].copy(),
                    prev_act_g=zf[f"{prefix}prev_act_g"].copy(),
                    done_g=zf[f"{prefix}done_g"].copy(),
                    done_prev_g=zf[f"{prefix}done_prev_g"].copy(),
                    alive_g=zf[f"{prefix}alive_g"].copy(),
                    teacher_logits_g=tlog_g,
                    teacher_h_t=zf[f"{prefix}teacher_h_t"].copy(),
                    teacher_z_phys=zf[f"{prefix}teacher_z_phys"].copy(),
                    teacher_z_social=zf[f"{prefix}teacher_z_social"].copy(),
                    stance_mask_g=sm,
                    radio_mask_g=rm,
                    callout_mask_g=cm,
                    teacher_z_macro=tzm,
                    extra_meta=dict(gmeta.get("extra_meta", {})),
                )
        if device is not None:
            bank.to(device)
        return bank


# ---------------------------------------------------------------------------
# Replay Harvesting Helpers
# ---------------------------------------------------------------------------


UNSUPPORTED_REPLAY_BANK_FLAGS: tuple[str, ...] = (
    "use_slam_obs",
    "use_vq_radio",
    "use_static_map_obs",
    "use_match_brief",
    "use_proprio_slip",
    "use_spatial_mem",
    "use_revisit_mem",
    "use_grid_prop",
    "use_dynamic_map_planner",
    "use_horizon_pyramid",
    "use_macro_manager",
    "use_macro_radio",
    "use_aim_comp_move",
    "use_voice_film",
    "use_macro_counterfactual",
)


def validate_replay_bank_agent_flags(agent: TactiSwarmAgent) -> None:
    """Fail fast if ``agent`` enables conditioning flags not stored or replayed by ``WorldReplayBank``."""
    for flag_name in UNSUPPORTED_REPLAY_BANK_FLAGS:
        if bool(getattr(agent, flag_name, False)):
            raise NotImplementedError(
                f"WorldReplayBank does not support TactiSwarmAgent({flag_name}=True) "
                "because those conditioning inputs are not yet stored or replayed by WorldReplayBank"
            )
    if bool(getattr(agent, "use_visual_cross_attn", False)) and not (
        bool(getattr(agent, "use_pixel_stem", False)) and getattr(agent, "pixel_stem", None) is not None
    ):
        raise NotImplementedError(
            "WorldReplayBank does not support standalone "
            "TactiSwarmAgent(use_visual_cross_attn=True) without use_pixel_stem=True and a pixel_stem "
            "because visual tokens are not harvested or replayed without pixel_stem"
        )


@torch.no_grad()
def harvest_tactiswarm_replay_bank(
    agent: TactiSwarmAgent,
    *,
    num_chunks: int = DEFAULT_REPLAY_CHUNKS,
    chunk_len: int = DEFAULT_REPLAY_CHUNK_LEN,
    burn_in: int = 0,
    n_envs: int = 4,
    team_size: int = 5,
    seed: int = 0,
    preset_id: int = 0,
    game_id: str = "tactiswarm",
    device: str | torch.device = "cpu",
    deterministic: bool = False,
    max_ticks_override: int | None = None,
    rule_flags_or: int = 0,
    rule_flags_clear: int = 0,
    map_pool: str = "classic",
    map_id: int | None = None,
) -> WorldReplayBank:
    """Harvest ``num_chunks`` episode-start-aligned ``T = chunk_len`` chunks from a frozen ``TactiSwarmAgent``.

    Each round runs ``n_envs * team_size`` streams for ``chunk_len`` ticks. Observations already arrive
    on the host as NumPy; model outputs stay on ``device`` for the whole round and are copied to the
    host once per round (one ``torch.stack(...).cpu()`` per field), not once per tick. The only
    per-tick device-to-host copy left is the stacked action triple ``env.step`` needs.

    CT-4 multimodal teachers. An agent with ``use_audio_stem`` / ``use_pixel_stem`` plays with the
    env's audio / pixel observations, so its teacher targets are the ones it produces in play, and
    the bank stores what consolidation needs to feed the same inputs to the student:

    - ``obs_g["audio_obs"]``: the raw ``(AUDIO_EARS, AUDIO_DIM)`` envelopes, 64 values per agent-tick
      (about 2 MiB fp16 for the default 16,384 agent-ticks).
    - ``obs_g["vis_tokens"]`` + ``obs_g["vis_valid"]``: the ``(K_vis, d_model)`` pixel-stem tokens the
      encoder attended to on that tick and whether they were valid. That is 2,048 values per
      agent-tick at ``d_model = 128``, about 64 MiB fp16 for the default bank, against 12,288 values
      (about 384 MiB fp16, 192 MiB as uint8) for the ``64 x 64 x 3`` frames. Tokens also replay
      ``visual_refresh_stride > 1`` latching exactly, and the generic ``MultiGameWorldModel``
      adapter (the CT-5 Duel2D path) has no pixel stem to turn frames into tokens anyway. The
      limit: replay anchors everything downstream of the pixel stem (visual cross-attention,
      core, heads), not the pixel stem's own weights, which no consolidation loss sees.

    Unimodal agents produce exactly the same bank as before: the keys are only added when the
    agent has the stem.
    """
    from sim.contract import MAX_TOKENS, NAV_OBS_DIM, NUM_RAYS, RAY_FEAT_DIM, RULE_CARD_DIM, SELF_OBS_DIM, TOKEN_DIM
    from sim.env import TactiSwarmVecEnv, preset_mutator

    dev = torch.device(device)
    validate_replay_bank_agent_flags(agent)
    if map_id is not None:
        pool_maps: tuple[int, ...] = (int(map_id),)
    else:
        pool_key = str(map_pool or "classic").strip().lower()
        if pool_key not in MAP_POOLS:
            raise ValueError(f"Unknown map_pool {map_pool!r}; valid choices: {sorted(MAP_POOLS)}")
        pool_maps = MAP_POOLS[pool_key]
    was_training = agent.training
    prev_dyn = getattr(agent, "env_dynamic_movement", None)
    prev_real = getattr(agent, "env_realism_rules", None)
    env: TactiSwarmVecEnv | None = None
    try:
        agent.eval()
        bank = WorldReplayBank(max_chunks=num_chunks, chunk_len=chunk_len, burn_in=burn_in)

        use_aud = bool(getattr(agent, "use_audio_stem", False))
        use_vis = bool(getattr(agent, "use_pixel_stem", False)) and getattr(agent, "pixel_stem", None) is not None
        use_callout_t = bool(getattr(agent, "use_callout_head", False))
        # Pixel stagger (#355): the teacher acts on team 0 in env order with ``team_size`` and its state
        # restarts with each round's ``env.reset`` and every auto-reset, so the env renders only the crops
        # ``act`` re-encodes. The bank stores the latched tokens ``act`` attended to, never the frames.
        env = TactiSwarmVecEnv(
            n_envs=n_envs,
            auto_reset=True,
            include_audio_obs=use_aud,
            include_vis_obs=use_vis,
            include_callout_mask=use_callout_t,
            vis_refresh_stride=int(agent.visual_refresh_stride) if use_vis else 1,
        )
        use_nav = bool(
            getattr(agent, "use_nav_obs", False)
            or getattr(agent, "use_dir_move_head", False)
            or (getattr(agent, "use_move_mask", False) and getattr(agent, "ego_move_frame", False))
        )
        if use_nav:
            env.enable_nav_obs(True)

        bsz = n_envs * team_size
        n_rounds = math.ceil(float(num_chunks) / float(bsz))
        collected = 0
        for r_idx in range(n_rounds):
            specs = []
            agent_wants_fine_aim = int(getattr(agent, "num_aim_deltas", NUM_AIM_DELTAS)) > NUM_AIM_DELTAS
            agent_wants_ammo_cqb = int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS)) > NUM_STANCE_ACTS
            # Run the env the agent's stance masks assume (EVADE needs bit 24; None = 8-stance head implies it).
            env_dyn = getattr(agent, "env_dynamic_movement", None)
            agent_wants_dyn = (
                int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS)) == NUM_STANCE_ACTS_DYN
                if env_dyn is None
                else bool(env_dyn)
            )
            for e_i in range(n_envs):
                mid = int(pool_maps[(r_idx * n_envs + e_i) % len(pool_maps)])
                sp = preset_mutator(preset_id, seed + r_idx * 131 + e_i, map_id=mid)
                rf = int(sp.rule_flags)
                if agent_wants_fine_aim:
                    rf |= int(RULE_FINE_AIM)
                if agent_wants_ammo_cqb:
                    rf |= int(RULE_AMMO_CQB)
                if agent_wants_dyn:
                    rf |= int(RULE_DYNAMIC_MOVEMENT)
                if rule_flags_or:
                    rf |= int(rule_flags_or)
                if rule_flags_clear:
                    rf &= ~int(rule_flags_clear)
                sp.rule_flags = rf
                if max_ticks_override is not None:
                    sp.max_ticks = int(max_ticks_override)
                specs.append(sp)
            resolved_rf = int(specs[0].rule_flags)
            agent.env_dynamic_movement = bool(resolved_rf & int(RULE_DYNAMIC_MOVEMENT))
            agent.env_realism_rules = bool(resolved_rf & int(RULE_TACTICAL_REALISM))
            obs = env.reset(seeds=seed + r_idx * 997, specs=specs)
            if int(env.team_size) != int(team_size):
                raise ValueError(
                    f"harvest_tactiswarm_replay_bank team_size={int(team_size)} does not match "
                    f"preset_id={int(preset_id)} env.team_size={int(env.team_size)}"
                )
            st = agent.init_state(bsz, device=dev)

            # Host buffers (T, B, ...) for observations that already arrive as NumPy.
            so_list: list[np.ndarray] = []
            ro_list: list[np.ndarray] = []
            tk_list: list[np.ndarray] = []
            tm_list: list[np.ndarray] = []
            rc_list: list[np.ndarray] = []
            nav_list: list[np.ndarray] = []
            aud_list: list[np.ndarray] = []
            done_list: list[np.ndarray] = []
            done_prev_list: list[np.ndarray] = []
            alive_list: list[np.ndarray] = []
            # Device buffers (T, B, ...) for model outputs: copied to the host once per round.
            act_list: list[torch.Tensor] = []
            prev_act_list: list[torch.Tensor] = []
            sm_list: list[torch.Tensor] = []
            cm_list: list[np.ndarray] = []
            tm_log_list: list[torch.Tensor] = []
            ta_log_list: list[torch.Tensor] = []
            ts_log_list: list[torch.Tensor] = []
            tc_log_list: list[torch.Tensor] = []
            th_list: list[torch.Tensor] = []
            tzp_list: list[torch.Tensor] = []
            tzs_list: list[torch.Tensor] = []
            tzm_list: list[torch.Tensor] = []
            vtok_list: list[torch.Tensor] = []
            vvalid_list: list[torch.Tensor] = []

            done_prev_b = np.ones((bsz,), dtype=np.bool_)

            for _t in range(chunk_len):
                so_np = obs.self_obs[:, :team_size].reshape(bsz, SELF_OBS_DIM).astype(np.float32)
                ro_np = obs.ray_obs[:, :team_size].reshape(bsz, NUM_RAYS, RAY_FEAT_DIM).astype(np.float32)
                tk_np = obs.tokens[:, :team_size].reshape(bsz, MAX_TOKENS, TOKEN_DIM).astype(np.float32)
                tm_np = obs.token_mask[:, :team_size].reshape(bsz, MAX_TOKENS).astype(np.uint8)
                rc_np = (
                    np.broadcast_to(obs.rule_card[:, None, :], (n_envs, team_size, RULE_CARD_DIM))
                    .reshape(bsz, RULE_CARD_DIM)
                    .astype(np.float32)
                )
                nav_np = (
                    obs.nav_obs[:, :team_size].reshape(bsz, NAV_OBS_DIM).astype(np.float32)
                    if (use_nav and obs.nav_obs is not None)
                    else None
                )

                # astype copies: env.step refills the obs buffers in place, and a [:, :team_size] slice is
                # already contiguous when n_envs == 1, so ascontiguousarray would return a live view.
                aud_np = (
                    obs.audio_obs[:, :team_size].astype(np.float32).reshape(bsz, *obs.audio_obs.shape[2:])
                    if use_aud
                    else None
                )
                vis_t = (
                    torch.from_numpy(
                        obs.vis_obs[:, :team_size].astype(np.float32).reshape(bsz, *obs.vis_obs.shape[2:])
                    ).to(dev)
                    if use_vis
                    else None
                )
                cm_np = (
                    obs.callout_mask[:, :team_size].reshape(bsz, -1).astype(np.bool_, copy=True)
                    if (use_callout_t and getattr(obs, "callout_mask", None) is not None)
                    else None
                )
                cm_t = torch.from_numpy(cm_np).to(dev) if cm_np is not None else None

                so_t = torch.from_numpy(so_np[:, : agent.self_obs_dim]).to(dev)
                ro_t = torch.from_numpy(ro_np).to(dev)
                tk_t = torch.from_numpy(tk_np).to(dev)
                tm_t = torch.from_numpy(tm_np).to(dev)
                rc_t = torch.from_numpy(rc_np).to(dev)
                nav_t = torch.from_numpy(nav_np).to(dev) if nav_np is not None else None

                # masked_fill allocates a fresh tensor, so later in-place state updates cannot alias it.
                prev_act_dev = (
                    st.prev_act.detach()
                    .to(torch.float32)
                    .masked_fill(torch.from_numpy(done_prev_b).to(dev).unsqueeze(-1), 0.0)
                )

                out = agent.act(
                    so_t,
                    ro_t,
                    tk_t,
                    tm_t,
                    rc_t,
                    state=st,
                    deterministic=deterministic,
                    nav_obs=nav_t,
                    team_size=team_size,
                    audio_obs=torch.from_numpy(aud_np).to(dev) if aud_np is not None else None,
                    vis_obs=vis_t,
                    callout_mask=cm_t,
                )
                # Extract raw unmasked stance (and optional callout) logits so masks work cleanly during replay.
                if use_callout_t:
                    m_raw, a_raw, s_raw, c_raw = agent.actor_logits(
                        out["h_t"],
                        out["z_phys"],
                        out["z_team"],
                        out["z_opp"],
                        self_obs=so_t,
                        rule_card=rc_t,
                        z_macro=out.get("z_macro"),
                        nav_obs=nav_t,
                        prev_act=st.prev_act * st.has_prev.to(st.prev_act.dtype).unsqueeze(-1),
                        raw_stance_logits=True,
                        raw_move_logits=True,
                        raw_callout_logits=True,
                        return_callout=True,
                    )
                else:
                    m_raw, a_raw, s_raw = agent.actor_logits(
                        out["h_t"],
                        out["z_phys"],
                        out["z_team"],
                        out["z_opp"],
                        self_obs=so_t,
                        rule_card=rc_t,
                        z_macro=out.get("z_macro"),
                        nav_obs=nav_t,
                        prev_act=st.prev_act * st.has_prev.to(st.prev_act.dtype).unsqueeze(-1),
                        raw_stance_logits=True,
                        raw_move_logits=True,
                    )
                    c_raw = None
                sm_t = compute_stance_mask(
                    so_t,
                    rule_card=rc_t,
                    num_stance_acts=int(getattr(agent, "num_stance_acts", NUM_STANCE_ACTS)),
                    dynamic_movement=getattr(agent, "env_dynamic_movement", None),
                )
                act_oh = encode_factored_action(
                    out["move_dir"],
                    out["aim_delta"],
                    out["stance_act"],
                    num_aim_deltas=int(getattr(agent, "num_aim_deltas", NUM_AIM_DELTAS)),
                )
                z_social = torch.cat([out["z_team"], out["z_opp"]], dim=-1)
                alive_b = so_np[:, 8] > 0.5

                # Step sim (Blue = teacher agent, Red = idle walk)
                move_arr = np.zeros((n_envs, 2 * team_size), dtype=np.uint8)
                aim_arr = np.full((n_envs, 2 * team_size), 3, dtype=np.uint8)
                stance_arr = np.zeros((n_envs, 2 * team_size), dtype=np.uint8)
                # One device-to-host copy per tick for the three action heads env.step needs.
                act3_np = (
                    torch.stack([out["sim_move_dir"], out["aim_delta"], out["stance_act"]], dim=0)
                    .view(3, n_envs, team_size)
                    .cpu()
                    .numpy()
                    .astype(np.uint8)
                )
                move_arr[:, :team_size] = act3_np[0]
                aim_arr[:, :team_size] = act3_np[1]
                stance_arr[:, :team_size] = act3_np[2]
                if use_callout_t and "callout_act" in out:
                    co_arr = np.zeros((n_envs, 2 * team_size), dtype=np.uint8)
                    co_arr[:, :team_size] = out["callout_act"].view(n_envs, team_size).cpu().numpy().astype(np.uint8)
                    obs, _rew, dones_u8 = env.step(move_arr, aim_arr, stance_arr, callouts=co_arr)
                else:
                    obs, _rew, dones_u8 = env.step(move_arr, aim_arr, stance_arr)
                done_b = np.repeat(np.asarray(dones_u8, dtype=np.bool_), team_size)

                st = out["state"]
                if use_vis:
                    # The tokens act() attended to this tick (latched when visual_refresh_stride > 1),
                    # read before reset_where so a finished episode keeps its last tick's tokens.
                    if st.latched_vis_tokens is None or st.latched_vis_valid is None:
                        raise RuntimeError("pixel-stem agent returned no latched visual tokens from act()")
                    vtok_list.append(st.latched_vis_tokens.detach().clone())
                    vvalid_list.append(st.latched_vis_valid.detach().clone())
                if bool(done_b.any()):
                    st = st.reset_where(torch.from_numpy(done_b).to(dev))

                so_list.append(so_np[:, : agent.self_obs_dim])
                ro_list.append(ro_np)
                tk_list.append(tk_np)
                tm_list.append(tm_np)
                rc_list.append(rc_np)
                if nav_np is not None:
                    nav_list.append(nav_np)
                if aud_np is not None:
                    aud_list.append(aud_np)
                # Snapshot with clone(): the agent may reuse or update these buffers in place on later ticks.
                act_list.append(act_oh.detach().clone())
                prev_act_list.append(prev_act_dev)
                done_list.append(done_b)
                done_prev_list.append(done_prev_b.copy())
                alive_list.append(alive_b)
                sm_list.append(sm_t.detach().clone())
                if cm_np is not None:
                    cm_list.append(cm_np)
                tm_log_list.append(m_raw.detach().clone())
                ta_log_list.append(a_raw.detach().clone())
                ts_log_list.append(s_raw.detach().clone())
                if c_raw is not None:
                    tc_log_list.append(c_raw.detach().clone())
                th_list.append(out["h_t"].detach().clone())
                tzp_list.append(out["z_phys"].detach().clone())
                tzs_list.append(z_social.detach())  # torch.cat above already allocated a fresh tensor
                if out.get("z_macro") is not None:
                    tzm_list.append(out["z_macro"].detach().clone())

                done_prev_b = done_b

            take = min(bsz, num_chunks - collected)
            # Transpose (T, B, ...) -> (B, T, ...) and slice [:take]
            def _bt(lst: list[np.ndarray] | list[torch.Tensor]) -> np.ndarray:
                if isinstance(lst[0], torch.Tensor):
                    stacked = torch.stack(lst, dim=0).cpu().numpy()  # the one D2H copy for this field
                else:
                    stacked = np.stack(lst, axis=0)
                return np.swapaxes(stacked, 0, 1)[:take]

            obs_dict: dict[str, np.ndarray] = {
                "self_obs": _bt(so_list),
                "ray_obs": _bt(ro_list),
                "tokens": _bt(tk_list),
                "token_mask": _bt(tm_list),
                "rule_card": _bt(rc_list),
            }
            if nav_list:
                obs_dict["nav_obs"] = _bt(nav_list)
            if aud_list:
                obs_dict["audio_obs"] = _bt(aud_list)
            if vtok_list:
                obs_dict["vis_tokens"] = _bt(vtok_list)
                obs_dict["vis_valid"] = _bt(vvalid_list)

            teacher_logits_dict: dict[str, np.ndarray] = {
                "move": _bt(tm_log_list),
                "aim": _bt(ta_log_list),
                "stance": _bt(ts_log_list),
            }
            if tc_log_list:
                teacher_logits_dict["callout"] = _bt(tc_log_list)
            bank.add_chunks(
                game_id,
                clock_ratio=float(agent.clock_ratio),
                obs_g=obs_dict,
                act_g=_bt(act_list),
                prev_act_g=_bt(prev_act_list),
                done_g=_bt(done_list),
                done_prev_g=_bt(done_prev_list),
                alive_g=_bt(alive_list),
                stance_mask_g=_bt(sm_list),
                callout_mask_g=_bt(cm_list) if cm_list else None,
                teacher_logits_g=teacher_logits_dict,
                teacher_h_t=_bt(th_list),
                teacher_z_phys=_bt(tzp_list),
                teacher_z_social=_bt(tzs_list),
                teacher_z_macro=_bt(tzm_list) if tzm_list else None,
                burn_in=burn_in,
                episode_aligned=(burn_in == 0),
            )
            collected += take
            if collected >= num_chunks:
                break
    finally:
        if env is not None:
            env.close()
        agent.env_dynamic_movement = prev_dyn
        agent.env_realism_rules = prev_real
        agent.train(was_training)

    return bank


@torch.no_grad()
def harvest_multigame_replay_bank(
    model: MultiGameWorldModel,
    game_id: str,
    env: Any,
    *,
    opponent_fn: Callable[[Any], Any],
    obs_to_tensors_fn: Callable[[dict[str, np.ndarray], torch.device], dict[str, torch.Tensor]],
    actions_to_env_fn: Callable[[dict[str, torch.Tensor]], Any],
    num_chunks: int = 32,
    chunk_len: int = DEFAULT_REPLAY_CHUNK_LEN,
    burn_in: int = 0,
    seed: int = 0,
    device: str | torch.device = "cpu",
    deterministic: bool = False,
    bank: WorldReplayBank | None = None,
) -> WorldReplayBank:
    """Harvest ``num_chunks`` trajectory chunks from a ``MultiGameWorldModel`` on any vectorized env."""
    dev = torch.device(device)
    was_training = model.training
    try:
        model.eval()
        adapter = model.get_adapter(game_id)
        out_bank = bank if bank is not None else WorldReplayBank(
            max_chunks=num_chunks, chunk_len=chunk_len, burn_in=burn_in
        )

        n_envs = int(env.n_envs)
        n_rounds = math.ceil(float(num_chunks) / float(n_envs))
        collected = 0
        for r_idx in range(n_rounds):
            obs_np = env.reset(seed=seed + r_idx * 997)
            st = model.init_state(game_id, n_envs, device=dev)
            done_prev = np.ones((n_envs,), dtype=np.bool_)

            obs_lists: dict[str, list[np.ndarray]] = {k: [] for k in obs_np}
            act_list: list[np.ndarray] = []
            prev_act_list: list[np.ndarray] = []
            done_list: list[np.ndarray] = []
            done_prev_list: list[np.ndarray] = []
            alive_list: list[np.ndarray] = []
            tlog_lists: dict[str, list[np.ndarray]] = {}
            th_list: list[np.ndarray] = []
            tzp_list: list[np.ndarray] = []
            tzs_list: list[np.ndarray] = []
            tzm_list: list[np.ndarray] = []

            for _t in range(chunk_len):
                obs_t = obs_to_tensors_fn(obs_np, dev)
                prev_act_np = st.prev_act.detach().cpu().numpy().astype(np.float32)
                prev_act_np[done_prev] = 0.0

                out = model.step(game_id, obs_t, state=st, deterministic=deterministic)
                p0_act = actions_to_env_fn(out["actions"])
                p1_act = opponent_fn(env)
                next_obs_np, _rew, dones_np, _info = env.step(p0_act, p1_act)
                dones_b = np.asarray(dones_np, dtype=np.bool_)

                st = out["state"]
                if bool(dones_b.any()):
                    st = st.reset_where(torch.from_numpy(dones_b).to(dev))

                for k, v in obs_np.items():
                    obs_lists[k].append(np.asarray(v))
                act_list.append(out["action_vec"].detach().cpu().numpy())
                prev_act_list.append(prev_act_np)
                done_list.append(dones_b)
                done_prev_list.append(done_prev.copy())
                alive_list.append(np.ones((n_envs,), dtype=np.bool_))
                for lk, lv in out["policy_out"].items():
                    tlog_lists.setdefault(lk, []).append(lv.detach().cpu().numpy())
                th_list.append(out["h_t"].detach().cpu().numpy())
                tzp_list.append(out["z_phys"].detach().cpu().numpy())
                tzs_list.append(out["z_social"].detach().cpu().numpy())
                if out.get("z_macro") is not None:
                    tzm_list.append(out["z_macro"].detach().cpu().numpy())

                obs_np = next_obs_np
                done_prev = dones_b

            take = min(n_envs, num_chunks - collected)

            def _bt(lst: list[np.ndarray]) -> np.ndarray:
                return np.swapaxes(np.stack(lst, axis=0), 0, 1)[:take]

            out_bank.add_chunks(
                game_id,
                clock_ratio=adapter.spec.clock_ratio,
                obs_g={k: _bt(v) for k, v in obs_lists.items() if k != "global_obs"},
                act_g=_bt(act_list),
                prev_act_g=_bt(prev_act_list),
                done_g=_bt(done_list),
                done_prev_g=_bt(done_prev_list),
                alive_g=_bt(alive_list),
                teacher_logits_g={k: _bt(v) for k, v in tlog_lists.items()},
                teacher_h_t=_bt(th_list),
                teacher_z_phys=_bt(tzp_list),
                teacher_z_social=_bt(tzs_list),
                teacher_z_macro=_bt(tzm_list) if tzm_list else None,
                burn_in=burn_in,
                episode_aligned=(burn_in == 0),
            )
            collected += take
            if collected >= num_chunks:
                break
    finally:
        model.train(was_training)

    return out_bank


# ---------------------------------------------------------------------------
# Pure-Device Replay Consolidation Loss (L_teacher_KL + L_latent_align + L_JEPA + L_ctx_align + TC-SIGReg)
# ---------------------------------------------------------------------------


def _gaussian_forward_kl(
    t_mean: torch.Tensor,
    t_log_std: torch.Tensor,
    s_mean: torch.Tensor,
    s_log_std: torch.Tensor,
) -> torch.Tensor:
    """Analytic forward KL ``KL(N(mu_T, sigma_T) || N(mu_S, sigma_S))`` summed over action dims."""
    tm = t_mean.float().detach()
    tl = t_log_std.float().detach().clamp(-4.0, 2.0)
    sm = s_mean.float()
    sl = s_log_std.float().clamp(-4.0, 2.0)
    var_t = (2.0 * tl).exp()
    var_s = (2.0 * sl).exp().clamp_min(1e-6)
    kl = sl - tl + (var_t + (tm - sm).pow(2)) / (2.0 * var_s) - 0.5
    return kl.sum(dim=-1).clamp_min(0.0)


def _aligned_masked_categorical_kl(
    t_logits: torch.Tensor,
    s_logits: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Forward KL supporting expanded student action heads (e.g. 7-bin teacher -> 11-bin student).

    When ``t_logits.shape[-1] < s_logits.shape[-1]``, pads teacher logits on the right with
    ``STANCE_MASK_FILL`` and masks out the extra student bins so KL constrains strictly the
    conditional distribution over the shared coarse bins ``0..t_dim-1`` without suppressing
    newly added fine-aim bins.
    """
    t_dim = int(t_logits.shape[-1])
    s_dim = int(s_logits.shape[-1])
    if t_dim < s_dim:
        t_pad = F.pad(t_logits, (0, s_dim - t_dim), value=STANCE_MASK_FILL)
        ext_mask = torch.zeros((s_dim,), dtype=torch.bool, device=s_logits.device)
        ext_mask[:t_dim] = True
        if mask is None:
            eff_mask: torch.Tensor | None = ext_mask
        elif int(mask.shape[-1]) == t_dim:
            eff_mask = F.pad(mask.bool(), (0, s_dim - t_dim), value=False)
        else:
            eff_mask = mask.bool() & ext_mask
        return masked_categorical_kl(t_pad, s_logits, mask=eff_mask)
    return masked_categorical_kl(t_logits, s_logits, mask=mask)


def _replay_modal_inputs(
    obs_g: Mapping[str, torch.Tensor],
    tb: int,
    *,
    has_audio_stem: bool,
    has_visual_attn: bool,
    who: str,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """``(audio, visual_tokens, visual_mask)`` flattened to ``(T*B, ...)`` for a student encoder.

    A bank harvested from a CT-4 multimodal teacher holds the teacher's audio / visual inputs. A
    student that cannot consume one of them would be distilled toward targets it cannot see, so
    that raises instead of silently training a deaf or blind copy.
    """
    aud = obs_g.get("audio_obs")
    vtok = obs_g.get("vis_tokens")
    vvalid = obs_g.get("vis_valid")
    if aud is not None and not has_audio_stem:
        raise ValueError(
            f"replay bank holds audio_obs from a use_audio_stem teacher but {who} has no audio stem"
        )
    if vtok is not None and not has_visual_attn:
        raise ValueError(
            f"replay bank holds vis_tokens from a use_pixel_stem teacher but {who} has no visual cross-attention"
        )
    aud_flat = aud.reshape(tb, *aud.shape[2:]) if aud is not None else None
    if vtok is None:
        return aud_flat, None, None
    vtok_flat = vtok.reshape(tb, *vtok.shape[2:])
    k_vis = int(vtok_flat.shape[1])
    vmask_flat = (
        vvalid.reshape(tb).bool().unsqueeze(-1).expand(tb, k_vis)
        if vvalid is not None
        else None
    )
    return aud_flat, vtok_flat, vmask_flat


def _compute_single_game_consolidation_loss(
    model: TactiSwarmAgent | MultiGameWorldModel,
    mb: Mapping[str, Any],
    *,
    kl_coef: float,
    latent_coef: float,
    jepa_coef: float,
    ctx_align_coef: float,
    sigreg_coef: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    game_id = str(mb["game_id"])
    rho = float(mb["clock_ratio"])
    burn_in = int(mb["burn_in"])

    obs_g: dict[str, torch.Tensor] = mb["obs_g"]
    act_g: torch.Tensor = mb["act_g"]
    prev_act_g: torch.Tensor = mb["prev_act_g"]
    done_g: torch.Tensor = mb["done_g"]
    done_prev_g: torch.Tensor = mb["done_prev_g"]
    alive_g: torch.Tensor = mb["alive_g"]
    stance_mask_g: torch.Tensor | None = mb["stance_mask_g"]
    callout_mask_g: torch.Tensor | None = mb.get("callout_mask_g")
    teacher_logits_g: dict[str, torch.Tensor] = mb["teacher_logits_g"]
    teacher_h_t: torch.Tensor = mb["teacher_h_t"].float().detach()
    teacher_z_phys: torch.Tensor = mb["teacher_z_phys"].float().detach()
    teacher_z_social: torch.Tensor = mb["teacher_z_social"].float().detach()

    t_len, bsz = int(alive_g.shape[0]), int(alive_g.shape[1])
    tb = t_len * bsz

    # Build validity mask excluding burn-in warmup ticks and dead ticks.
    valid_mask = alive_g.bool().clone()
    if burn_in > 0:
        valid_mask[:burn_in] = False
    valid_f = valid_mask.to(torch.float32)
    denom = valid_f.sum().clamp_min(1.0)

    if isinstance(model, TactiSwarmAgent):
        validate_replay_bank_agent_flags(model)
        so = obs_g["self_obs"].reshape(tb, -1)
        if so.shape[-1] < model.self_obs_dim:
            so = F.pad(so, (0, model.self_obs_dim - so.shape[-1]))
        elif so.shape[-1] > model.self_obs_dim:
            so = so[:, : model.self_obs_dim]
        ro = obs_g["ray_obs"].reshape(tb, obs_g["ray_obs"].shape[-2], obs_g["ray_obs"].shape[-1])
        tk = obs_g["tokens"].reshape(tb, obs_g["tokens"].shape[-2], obs_g["tokens"].shape[-1])
        tm = obs_g["token_mask"].reshape(tb, obs_g["token_mask"].shape[-1])
        rc = obs_g["rule_card"].reshape(tb, -1)
        need_nav_g = bool(
            model.use_nav_obs
            or getattr(model, "use_dir_move_head", False)
            or (getattr(model, "use_move_mask", False) and getattr(model, "ego_move_frame", False))
        )
        nav = obs_g["nav_obs"].reshape(tb, -1) if ("nav_obs" in obs_g and need_nav_g) else None
        aud, vtok, vmask = _replay_modal_inputs(
            obs_g,
            tb,
            has_audio_stem=bool(getattr(model, "use_audio_stem", False)),
            has_visual_attn=bool(getattr(model, "use_visual_cross_attn", False)),
            who="the TactiSwarmAgent student",
        )

        h_flat = model.encode_obs(
            so, ro, tk, tm, rc, nav_obs=nav, audio_obs=aud, visual_tokens=vtok, visual_mask=vmask
        )
        h_seq = h_flat.view(t_len, bsz, model.d_model)
        st_init = model.init_state(bsz, device=h_seq.device, dtype=h_seq.dtype)

        prev_rho = model.clock_ratio
        if prev_rho != rho:
            model.set_clock_ratio(rho)
        try:
            z_phys_seq, z_team_seq, z_opp_seq = model.unroll_context(h_seq, prev_act_g, done_prev_g, st_init)
            z_social_seq = torch.cat([z_team_seq, z_opp_seq], dim=-1)
            z_macro_seq: torch.Tensor | None = None
            if model.use_macro_mingru:
                z_macro_seq, _ = model.unroll_macro_context(h_seq, done_prev_g, st_init)
            nav_seq = obs_g["nav_obs"] if ("nav_obs" in obs_g and need_nav_g) else None
            use_callout_s = bool(getattr(model, "use_callout_head", False)) and ("callout" in teacher_logits_g)
            if use_callout_s:
                s_m, s_a, s_s, s_c = model.actor_logits(
                    h_seq,
                    z_phys_seq,
                    z_team_seq,
                    z_opp_seq,
                    self_obs=so.view(t_len, bsz, model.self_obs_dim),
                    rule_card=obs_g["rule_card"],
                    z_macro=z_macro_seq,
                    nav_obs=nav_seq,
                    prev_act=prev_act_g,
                    raw_stance_logits=True,
                    raw_move_logits=True,
                    raw_callout_logits=True,
                    return_callout=True,
                )
            else:
                s_m, s_a, s_s = model.actor_logits(
                    h_seq,
                    z_phys_seq,
                    z_team_seq,
                    z_opp_seq,
                    self_obs=so.view(t_len, bsz, model.self_obs_dim),
                    rule_card=obs_g["rule_card"],
                    z_macro=z_macro_seq,
                    nav_obs=nav_seq,
                    prev_act=prev_act_g,
                    raw_stance_logits=True,
                    raw_move_logits=True,
                )
                s_c = None
        finally:
            if prev_rho != rho:
                model.set_clock_ratio(prev_rho)

        # 1. Policy KL over TactiSwarm heads (move 1.0 with move_mask, aim 1.0, stance 0.7 with stance_mask).
        move_mask_g = (
            compute_move_mask(nav_seq, obs_g["rule_card"])
            if (getattr(model, "use_move_mask", False) and getattr(model, "ego_move_frame", False) and nav_seq is not None)
            else None
        )
        kl_m = masked_categorical_kl(teacher_logits_g["move"], s_m, mask=move_mask_g)
        kl_a = _aligned_masked_categorical_kl(teacher_logits_g["aim"], s_a)
        kl_s = _aligned_masked_categorical_kl(teacher_logits_g["stance"], s_s, mask=stance_mask_g)
        kl_tb = kl_m + kl_a + 0.7 * kl_s
        if s_c is not None and "callout" in teacher_logits_g:
            kl_c = _aligned_masked_categorical_kl(teacher_logits_g["callout"], s_c, mask=callout_mask_g)
            kl_tb = kl_tb + 0.3 * kl_c
        loss_kl = (kl_tb * valid_f).sum() / denom

        # 3. JEPA 1-step dynamics prediction loss.
        loss_jepa = h_seq.new_zeros((), dtype=torch.float32)
        if not model.strip_jepa_dyn and t_len >= 2:
            valid_next = (valid_mask[:-1] & (~done_g[:-1]) & valid_mask[1:]).to(torch.float32)
            vn_denom = valid_next.sum().clamp_min(1.0)
            if model.use_world_core and model.world_core is not None and model.action_encoder is not None:
                e_act_cur = model.action_encoder(act_g[:-1].reshape((t_len - 1) * bsz, -1))
                pred_next = model.world_core.predict_next(
                    h_seq[:-1].reshape((t_len - 1) * bsz, model.d_model),
                    e_act_cur,
                    z_phys=z_phys_seq[:-1].reshape((t_len - 1) * bsz, model.phys_dim),
                    clock_ratio=rho,
                ).view(t_len - 1, bsz, model.d_model).float()
            else:
                pred_next = model.jepa.predict_next(
                    h_seq[:-1].reshape((t_len - 1) * bsz, model.d_model),
                    act_g[:-1].reshape((t_len - 1) * bsz, -1),
                    z_phys=z_phys_seq[:-1].reshape((t_len - 1) * bsz, model.phys_dim),
                ).view(t_len - 1, bsz, model.d_model).float()
            tgt_next = h_seq[1:].detach().float()
            loss_jepa = ((pred_next - tgt_next).pow(2).mean(dim=-1) * valid_next).sum() / vn_denom

    elif isinstance(model, MultiGameWorldModel):
        adapter: GameAdapter = model.get_adapter(game_id)
        aud, vtok, vmask = _replay_modal_inputs(
            obs_g,
            tb,
            has_audio_stem=bool(adapter.spec.extra_config.get("use_audio_stem", False)),
            has_visual_attn=bool(adapter.spec.extra_config.get("use_visual_cross_attn", False)),
            who=f"adapter {game_id!r}",
        )
        unroll = model.unroll_sequence(
            game_id,
            obs_g,
            prev_act_g,
            done_prev_g,
            extra_stems_flat={"audio": aud} if aud is not None else None,
            visual_tokens_flat=vtok,
            visual_mask_flat=vmask,
        )
        h_seq = unroll["h_seq"]
        z_phys_seq = unroll["z_phys_seq"]
        z_social_seq = unroll["z_social_seq"]
        pol_out: dict[str, torch.Tensor] = unroll["policy_out"]

        # 1. Policy KL across all discrete / continuous heads of this game adapter.
        ec = adapter.spec.extra_config
        move_mask_mg = (
            compute_move_mask(obs_g["nav_obs"], obs_g.get("rule_card"))
            if (
                adapter.spec.adapter_kind == "tactiswarm"
                and bool(ec.get("use_move_mask", False))
                and bool(ec.get("ego_move_frame", False))
                and "nav_obs" in obs_g
            )
            else None
        )
        kl_tb = h_seq.new_zeros((t_len, bsz), dtype=torch.float32)
        for h_name in adapter.spec.action_heads:
            if adapter.spec.is_continuous_head(h_name):
                tm_k = f"{h_name}_mean"
                tl_k = f"{h_name}_log_std"
                kl_h = _gaussian_forward_kl(
                    teacher_logits_g[tm_k],
                    teacher_logits_g[tl_k],
                    pol_out[tm_k],
                    pol_out[tl_k],
                )
            else:
                t_key = h_name if h_name in teacher_logits_g else f"{h_name}_logits"
                if (
                    adapter.spec.adapter_kind == "tactiswarm"
                    and h_name == "callout"
                    and t_key not in teacher_logits_g
                ):
                    continue
                s_logits = pol_out[f"{h_name}_logits"]
                if h_name == "stance":
                    h_mask = stance_mask_g
                elif h_name == "move":
                    h_mask = move_mask_mg
                elif adapter.spec.adapter_kind == "tactiswarm" and h_name == "callout":
                    h_mask = callout_mask_g
                else:
                    h_mask = None
                if adapter.spec.adapter_kind == "tactiswarm" and h_name == "stance":
                    w_h = 0.7
                elif adapter.spec.adapter_kind == "tactiswarm" and h_name == "callout":
                    w_h = 0.3
                else:
                    w_h = 1.0
                kl_h = w_h * _aligned_masked_categorical_kl(teacher_logits_g[t_key], s_logits, mask=h_mask)
            kl_tb = kl_tb + kl_h
        loss_kl = (kl_tb * valid_f).sum() / denom

        # 3. JEPA 1-step dynamics prediction loss using game's ActionEncoder & clock_ratio.
        loss_jepa = h_seq.new_zeros((), dtype=torch.float32)
        if not model.world_core.strip_jepa_dyn and model.world_core.jepa_dyn is not None and t_len >= 2:
            valid_next = (valid_mask[:-1] & (~done_g[:-1]) & valid_mask[1:]).to(torch.float32)
            vn_denom = valid_next.sum().clamp_min(1.0)
            pred_next = model.predict_next(
                game_id,
                h_seq[:-1].reshape((t_len - 1) * bsz, model.world_core.d_model),
                act_g[:-1].reshape((t_len - 1) * bsz, -1),
                z_phys=z_phys_seq[:-1].reshape((t_len - 1) * bsz, model.world_core.phys_dim),
            ).view(t_len - 1, bsz, model.world_core.d_model).float()
            tgt_next = h_seq[1:].detach().float()
            loss_jepa = ((pred_next - tgt_next).pow(2).mean(dim=-1) * valid_next).sum() / vn_denom
    else:
        raise TypeError(f"Unsupported model type for replay consolidation: {type(model)!r}")

    # 2. Latent cosine alignment on h_t.
    h_f = h_seq.float()
    cos_tb = F.cosine_similarity(h_f, teacher_h_t, dim=-1, eps=1e-6)
    loss_latent = ((1.0 - cos_tb) * valid_f).sum() / denom

    # 4. Context alignment (gauge-drift prevention): ||z_phys - sg(z_phys^T)||_2^2 + ||z_social - sg(z_social^T)||_2^2.
    z_phys_mse_tb = (z_phys_seq.float() - teacher_z_phys).pow(2).mean(dim=-1)
    z_social_mse_tb = (z_social_seq.float() - teacher_z_social).pow(2).mean(dim=-1)
    loss_z_phys = (z_phys_mse_tb * valid_f).sum() / denom
    loss_z_social = (z_social_mse_tb * valid_f).sum() / denom
    loss_ctx_align = loss_z_phys + loss_z_social

    # 5. Per-game trajectory TC-SIGReg over (T, B, d_model) — strictly within this game so
    #    per-game trajectory means are never merged across distinct games!
    loss_sigreg = tc_sigreg_loss(h_seq, valid_mask=valid_mask)

    total = (
        float(kl_coef) * loss_kl
        + float(latent_coef) * loss_latent
        + float(jepa_coef) * loss_jepa
        + float(ctx_align_coef) * loss_ctx_align
        + float(sigreg_coef) * loss_sigreg
    )
    metrics = {
        "total": float(total.detach().item()),
        "kl": float(loss_kl.detach().item()),
        "latent": float(loss_latent.detach().item()),
        "jepa": float(loss_jepa.detach().item()),
        "ctx_align": float(loss_ctx_align.detach().item()),
        "z_phys_mse": float(loss_z_phys.detach().item()),
        "z_social_mse": float(loss_z_social.detach().item()),
        "sigreg": float(loss_sigreg.detach().item()),
    }
    return total, metrics


def compute_replay_consolidation_loss(
    model: TactiSwarmAgent | MultiGameWorldModel,
    bank: WorldReplayBank,
    *,
    game_ids: Sequence[str] | None = None,
    batch_size: int = 8,
    kl_coef: float = 1.0,
    latent_coef: float = 0.25,
    jepa_coef: float = 0.25,
    ctx_align_coef: float = 0.50,
    sigreg_coef: float = 0.10,
    device: str | torch.device | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute pure-device multi-game replay consolidation loss across selected games in ``bank``.

    Returns ``(total_loss, stats_dict)`` where ``total_loss`` is differentiable w.r.t. ``model``
    and ``stats_dict`` reports aggregated and per-game components.
    """
    if device is None:
        p = next(model.parameters(), None)
        dev = p.device if p is not None else torch.device("cpu")
    else:
        dev = torch.device(device)

    target_games = list(game_ids) if game_ids is not None else list(bank.game_ids)
    if isinstance(model, MultiGameWorldModel):
        target_games = [gid for gid in target_games if gid in model.adapters]
    if not target_games:
        raise ValueError(
            f"No eligible games found in WorldReplayBank (bank={bank.game_ids}, requested={game_ids})"
        )

    losses: list[torch.Tensor] = []
    per_game: dict[str, dict[str, float]] = {}
    agg = {
        "replay_total": 0.0,
        "replay_kl": 0.0,
        "replay_latent": 0.0,
        "replay_jepa": 0.0,
        "replay_ctx_align": 0.0,
        "replay_z_phys_mse": 0.0,
        "replay_z_social_mse": 0.0,
        "replay_sigreg": 0.0,
    }
    for gid in target_games:
        mb = bank.sample_minibatch(gid, batch_size=batch_size, device=dev, generator=generator)
        g_loss, g_m = _compute_single_game_consolidation_loss(
            model,
            mb,
            kl_coef=kl_coef,
            latent_coef=latent_coef,
            jepa_coef=jepa_coef,
            ctx_align_coef=ctx_align_coef,
            sigreg_coef=sigreg_coef,
        )
        losses.append(g_loss)
        per_game[gid] = g_m
        agg["replay_total"] += g_m["total"]
        agg["replay_kl"] += g_m["kl"]
        agg["replay_latent"] += g_m["latent"]
        agg["replay_jepa"] += g_m["jepa"]
        agg["replay_ctx_align"] += g_m["ctx_align"]
        agg["replay_z_phys_mse"] += g_m["z_phys_mse"]
        agg["replay_z_social_mse"] += g_m["z_social_mse"]
        agg["replay_sigreg"] += g_m["sigreg"]

    inv_n = 1.0 / float(len(losses))
    total_loss = torch.stack(losses).mean()
    stats: dict[str, Any] = {k: v * inv_n for k, v in agg.items()}
    stats["per_game"] = per_game
    stats["num_games"] = len(losses)
    return total_loss, stats


# ---------------------------------------------------------------------------
# Plasticity Maintenance: Dormant Neuron Fraction & Soft Row-Norm Hinge Penalty
# ---------------------------------------------------------------------------


def compute_dormant_neuron_fraction(
    activations: torch.Tensor,
    *,
    threshold: float = 0.01,
) -> float:
    """Compute dormant neuron fraction (Sokar et al. 2023): share of units below ``threshold * layer_mean``.

    ``activations`` has shape ``(..., D)`` (post-``SiLU`` activations for one layer).
    """
    if activations.numel() == 0:
        return 0.0
    a = activations.detach().float().abs()
    flat = a.reshape(-1, a.shape[-1])  # (N, D)
    unit_means = flat.mean(dim=0)  # (D,)
    layer_mean = float(unit_means.mean().item())
    if not math.isfinite(layer_mean) or layer_mean <= 0.0:
        return 1.0
    dormant = unit_means < (float(threshold) * layer_mean)
    return float(dormant.to(torch.float32).mean().item())


class DormantNeuronTracker:
    """Context manager attaching lightweight forward hooks to all ``nn.SiLU`` layers in a module."""

    def __init__(
        self,
        module: nn.Module,
        *,
        threshold: float = 0.01,
    ) -> None:
        self.module = module
        self.threshold = float(threshold)
        self._handles: list[Any] = []
        self._sum_abs: dict[str, torch.Tensor] = {}
        self._counts: dict[str, int] = {}

    def _make_hook(self, name: str) -> Callable[..., None]:
        def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            if not isinstance(out, torch.Tensor) or out.numel() == 0:
                return
            with torch.no_grad():
                flat = out.detach().float().abs().reshape(-1, out.shape[-1])
                s = flat.sum(dim=0)
                n = int(flat.shape[0])
                if name in self._sum_abs:
                    self._sum_abs[name] = self._sum_abs[name] + s
                    self._counts[name] += n
                else:
                    self._sum_abs[name] = s
                    self._counts[name] = n

        return _hook

    def __enter__(self) -> "DormantNeuronTracker":
        self.reset()
        for name, sub in self.module.named_modules():
            if isinstance(sub, nn.SiLU):
                label = name if name else "silu"
                self._handles.append(sub.register_forward_hook(self._make_hook(label)))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def reset(self) -> None:
        self._sum_abs.clear()
        self._counts.clear()

    def compute(self) -> tuple[float, dict[str, float]]:
        """Return ``(dormant_frac_core, per_layer_dormant_frac)`` weighted by unit count."""
        per_layer: dict[str, float] = {}
        total_dormant = 0
        total_units = 0
        for name, sum_vec in self._sum_abs.items():
            cnt = self._counts.get(name, 0)
            if cnt <= 0:
                continue
            unit_means = sum_vec / float(cnt)
            layer_mean = float(unit_means.mean().item())
            n_units = int(unit_means.numel())
            if not math.isfinite(layer_mean) or layer_mean <= 0.0:
                n_dorm = n_units
            else:
                n_dorm = int((unit_means < (self.threshold * layer_mean)).sum().item())
            per_layer[name] = float(n_dorm) / float(max(1, n_units))
            total_dormant += n_dorm
            total_units += n_units
        overall = float(total_dormant) / float(total_units) if total_units > 0 else 0.0
        return overall, per_layer


@torch.no_grad()
def measure_dormant_neuron_fraction(
    module: nn.Module,
    forward_fn: Callable[[], Any],
    *,
    threshold: float = 0.01,
) -> tuple[float, dict[str, float]]:
    """Run ``forward_fn()`` under ``no_grad`` and measure ``(dormant_frac_core, per_layer)``."""
    with DormantNeuronTracker(module, threshold=threshold) as tracker:
        forward_fn()
        return tracker.compute()


def snapshot_initial_max_row_norms(
    module: nn.Module,
    *,
    min_ndim: int = 2,
) -> dict[str, float]:
    """Snapshot each matrix parameter's initial max L2 row norm from a parent checkpoint."""
    norms: dict[str, float] = {}
    with torch.no_grad():
        for name, param in module.named_parameters():
            if param.ndim < int(min_ndim) or param.numel() == 0:
                continue
            w = param.detach().float().reshape(param.shape[0], -1)
            max_r = float(w.norm(dim=-1).max().item())
            if max_r > 0.0:
                norms[name] = max_r
    return norms


def compute_row_norm_hinge_loss(
    module: nn.Module,
    init_max_row_norms: Mapping[str, float],
    *,
    ratio_limit: float = 1.25,
) -> torch.Tensor:
    """Soft quadratic hinge penalty strictly above ``ratio_limit * r_0`` (RFC §3.4).

    Guarantees exact ``0.0`` loss and ``0.0`` gradient on pre-existing parent weights at step 0
    (never clips or shrinks weights already below ``1.25x`` their initial max row norm).
    """
    if not math.isfinite(float(ratio_limit)) or float(ratio_limit) <= 0.0:
        raise ValueError(f"ratio_limit must be finite and > 0, got {ratio_limit}")
    ratio = float(ratio_limit)
    ref_param = next(module.parameters(), None)
    zero = (
        ref_param.new_zeros((), dtype=torch.float32)
        if ref_param is not None
        else torch.zeros((), dtype=torch.float32)
    )
    penalties: list[torch.Tensor] = []
    for name, param in module.named_parameters():
        if name not in init_max_row_norms or not param.requires_grad:
            continue
        r0 = float(init_max_row_norms[name])
        cap = ratio * r0
        w = param.float().reshape(param.shape[0], -1)
        row_norms = torch.linalg.vector_norm(w, ord=2, dim=-1)
        excess = F.relu(row_norms - cap)
        penalties.append(excess.pow(2).mean())
    if not penalties:
        return zero
    return torch.stack(penalties).mean()


class RowNormHingeRegularizer:
    """Stateful helper holding parent checkpoint max row norms for soft ``1.25x`` hinge regularization."""

    def __init__(
        self,
        module: nn.Module,
        *,
        ratio_limit: float = 1.25,
    ) -> None:
        self.ratio_limit = float(ratio_limit)
        self.init_max_row_norms: dict[str, float] = snapshot_initial_max_row_norms(module)

    def loss(self, module: nn.Module) -> torch.Tensor:
        return compute_row_norm_hinge_loss(
            module,
            self.init_max_row_norms,
            ratio_limit=self.ratio_limit,
        )
