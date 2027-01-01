"""CUDA-resident vectorized TactiSwarm 2D environment backed by sim/libtactiswarm_cuda.so.

Keeps all ``TSEnv`` states, pre-mutator static tiles, geodesic BFS caches,
observations, rewards, dones, and rollout extras resident in GPU VRAM as
preallocated PyTorch CUDA tensors, launching kernels directly on the active
PyTorch CUDA stream with zero host round-trips during rollout collection.
"""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .contract import (
    ABI_VERSION,
    AIM_IDX_ZERO,
    AUDIO_DIM,
    AUDIO_EARS,
    CRITIC_MAP_DIM,
    GLOBAL_STATE_DIM,
    MAP_H,
    MAP_W,
    MATCH_BRIEF_DIM,
    MAX_AGENTS,
    MAX_COMMS_EVENTS,
    MAX_EVENTS,
    MAX_TOKENS,
    NAV_OBS_DIM,
    NUM_CALLOUT_ACTS,
    NUM_RAYS,
    NUM_REW_COMPS,
    OBS_POS_SCALE,
    POSTURE_ACT_KEEP,
    RAY_FEAT_DIM,
    RELOAD_ACT_AUTO,
    RULE_CARD_DIM,
    SELF_OBS_DIM,
    SLAM_CHANNELS,
    SLAM_GRID,
    TOKEN_DIM,
    VIS_C,
    VIS_H,
    VIS_W,
    BatchObs,
    TSCommsEvent,
    TSCommsStats,
    TSEpisodeStats,
    TSEvent,
    TSMutatorSpec,
    map_dims,
)
from .env import (
    BFS_UNREACHABLE,
    COMMS_EVENT_DTYPE,
    EVENT_DTYPE,
    _TS_ENV_STRIDE,
    _TSEnvRaw,
    _aligned_mutator_spec_array,
    build_match_brief_base,
    extract_rule_bits_hi,
    preset_mutator,
    resolve_map_id,
)

_CUDA_LIB: ctypes.CDLL | None = None
_CUDA_LIB_PATH = Path(__file__).resolve().parent / "libtactiswarm_cuda.so"


def cuda_sim_available() -> bool:
    """Return True if CUDA is available in PyTorch and sim/libtactiswarm_cuda.so exists."""
    return bool(torch.cuda.is_available() and _CUDA_LIB_PATH.exists())


def load_cuda_lib() -> ctypes.CDLL:
    """Load libtactiswarm_cuda.so once, bind prototypes, and assert exact ABI struct sizes."""
    global _CUDA_LIB
    if _CUDA_LIB is not None:
        return _CUDA_LIB

    if not _CUDA_LIB_PATH.exists():
        raise FileNotFoundError(
            f"CUDA simulator shared library not found at {_CUDA_LIB_PATH}. "
            f"Run `make -C {_CUDA_LIB_PATH.parent} cuda` first."
        )

    lib = ctypes.CDLL(str(_CUDA_LIB_PATH))

    # ABI version check
    if not hasattr(lib, "ts_cuda_abi_version"):
        raise RuntimeError(
            f"CUDA shared library {_CUDA_LIB_PATH} is missing ts_cuda_abi_version "
            f"(expected ABI_VERSION={ABI_VERSION}). "
            f"Rebuild with `make -C {_CUDA_LIB_PATH.parent} cuda`."
        )
    lib.ts_cuda_abi_version.argtypes = []
    lib.ts_cuda_abi_version.restype = ctypes.c_int
    c_abi = int(lib.ts_cuda_abi_version())
    if c_abi != ABI_VERSION:
        raise RuntimeError(
            f"CUDA ABI version mismatch for {_CUDA_LIB_PATH}: CUDA={c_abi}, Python={ABI_VERSION}. "
            f"Rebuild with `make -C {_CUDA_LIB_PATH.parent} cuda`."
        )

    # ABI sizeof checks
    lib.ts_cuda_sizeof_mutator_spec.argtypes = []
    lib.ts_cuda_sizeof_mutator_spec.restype = ctypes.c_int
    lib.ts_cuda_sizeof_episode_stats.argtypes = []
    lib.ts_cuda_sizeof_episode_stats.restype = ctypes.c_int
    lib.ts_cuda_sizeof_env.argtypes = []
    lib.ts_cuda_sizeof_env.restype = ctypes.c_int
    lib.ts_cuda_sizeof_event.argtypes = []
    lib.ts_cuda_sizeof_event.restype = ctypes.c_int
    lib.ts_cuda_sizeof_comms_event.argtypes = []
    lib.ts_cuda_sizeof_comms_event.restype = ctypes.c_int
    lib.ts_cuda_sizeof_comms_stats.argtypes = []
    lib.ts_cuda_sizeof_comms_stats.restype = ctypes.c_int

    # Batch lifecycle
    lib.ts_cuda_batch_create.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.ts_cuda_batch_create.restype = ctypes.c_void_p
    lib.ts_cuda_batch_destroy.argtypes = [ctypes.c_void_p]
    lib.ts_cuda_batch_destroy.restype = None

    # Reset / Observe / Step
    lib.ts_cuda_batch_reset.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(TSMutatorSpec),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_void_p,
    ]
    lib.ts_cuda_batch_reset.restype = ctypes.c_int

    lib.ts_cuda_batch_observe.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_batch_observe.restype = ctypes.c_int

    lib.ts_cuda_observe_env.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_observe_env.restype = ctypes.c_int

    lib.ts_cuda_batch_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint8,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_batch_step.restype = ctypes.c_int

    lib.ts_cuda_batch_step_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint8,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_batch_step_ex.restype = ctypes.c_int

    lib.ts_cuda_batch_step_ex2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint8,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_batch_step_ex2.restype = ctypes.c_int

    lib.ts_cuda_batch_compute_reload_mask.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_batch_compute_reload_mask.restype = ctypes.c_int

    lib.ts_cuda_batch_compute_callout_mask.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_batch_compute_callout_mask.restype = ctypes.c_int

    # Nav cache, rollout extras & BFS queries
    lib.ts_cuda_ensure_nav_cache.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_ensure_nav_cache.restype = ctypes.c_int

    lib.ts_cuda_batch_compute_rollout_extras.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_batch_compute_rollout_extras.restype = ctypes.c_int

    lib.ts_cuda_batch_compute_rollout_extras_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.ts_cuda_batch_compute_rollout_extras_ex.restype = ctypes.c_int

    lib.ts_cuda_batch_query_site_bfs.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_batch_query_site_bfs.restype = ctypes.c_int

    # Snapshot / Retake / Stats / Events / Inspection
    lib.ts_cuda_get_env_state.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_get_env_state.restype = ctypes.c_int

    lib.ts_cuda_set_env_state.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_set_env_state.restype = ctypes.c_int

    lib.ts_cuda_reseed_env_rng.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_reseed_env_rng.restype = ctypes.c_int

    lib.ts_cuda_prepare_retake_state.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_prepare_retake_state.restype = ctypes.c_int

    if hasattr(lib, "ts_cuda_batch_configure_nav_drill"):
        lib.ts_cuda_batch_configure_nav_drill.argtypes = [
            ctypes.c_void_p,  # batch
            ctypes.c_void_p,  # d_mask
            ctypes.c_void_p,  # d_ep_mode
            ctypes.c_void_p,  # d_target_site
            ctypes.c_void_p,  # d_start_x
            ctypes.c_void_p,  # d_start_y
            ctypes.c_void_p,  # d_start_aim
            ctypes.c_void_p,  # d_goal_x
            ctypes.c_void_p,  # d_goal_y
            ctypes.c_void_p,  # d_goal_r
            ctypes.c_uint16,  # min_fuse_ticks
            ctypes.c_int,     # min_start_dist
            ctypes.c_float,   # door_breach_prob
            ctypes.c_float,   # pre_breach_prob
            ctypes.c_uint8,   # curriculum
            ctypes.c_uint8,   # reset_state
            ctypes.c_uint8,   # recompute_bfs
            ctypes.c_void_p,  # d_out_slots
            ctypes.c_void_p,  # d_out_targets
            ctypes.c_void_p,  # d_out_used_door
            ctypes.c_void_p,  # d_self_obs
            ctypes.c_void_p,  # d_ray_obs
            ctypes.c_void_p,  # d_tokens
            ctypes.c_void_p,  # d_token_mask
            ctypes.c_void_p,  # d_rule_card
            ctypes.c_void_p,  # d_global_state
            ctypes.c_void_p,  # cuda_stream
        ]
        lib.ts_cuda_batch_configure_nav_drill.restype = ctypes.c_int

    lib.ts_cuda_get_env_spec.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(TSMutatorSpec),
        ctypes.c_void_p,
    ]
    lib.ts_cuda_get_env_spec.restype = ctypes.c_int

    lib.ts_cuda_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(TSEpisodeStats),
        ctypes.c_void_p,
    ]
    lib.ts_cuda_get_stats.restype = ctypes.c_int

    lib.ts_cuda_get_stats_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(TSEpisodeStats),
        ctypes.c_void_p,
    ]
    lib.ts_cuda_get_stats_batch.restype = ctypes.c_int

    lib.ts_cuda_get_map_tiles.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_void_p,
    ]
    lib.ts_cuda_get_map_tiles.restype = ctypes.c_int

    lib.ts_cuda_batch_get_events.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_void_p,
    ]
    lib.ts_cuda_batch_get_events.restype = ctypes.c_int

    lib.ts_cuda_batch_get_comms_events.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_void_p,
    ]
    lib.ts_cuda_batch_get_comms_events.restype = ctypes.c_int

    lib.ts_cuda_batch_get_comms_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(TSCommsStats),
        ctypes.c_void_p,
    ]
    lib.ts_cuda_batch_get_comms_stats.restype = ctypes.c_int

    lib.ts_cuda_set_human_caller_seat.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_set_human_caller_seat.restype = ctypes.c_int

    lib.ts_cuda_batch_get_agent_posture.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_void_p,
    ]
    lib.ts_cuda_batch_get_agent_posture.restype = ctypes.c_int

    lib.ts_cuda_batch_get_auto_posture_flags.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_batch_get_auto_posture_flags.restype = ctypes.c_int

    lib.ts_cuda_get_site_bfs_maps.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_void_p,
    ]
    lib.ts_cuda_get_site_bfs_maps.restype = ctypes.c_int

    lib.ts_cuda_get_static_tiles.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_void_p,
    ]
    lib.ts_cuda_get_static_tiles.restype = ctypes.c_int

    lib.ts_cuda_batch_compute_multimodal_obs.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_batch_compute_multimodal_obs.restype = ctypes.c_int

    lib.ts_cuda_copy_static_tiles_device.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_copy_static_tiles_device.restype = ctypes.c_int

    if hasattr(lib, "ts_cuda_copy_static_site_params_device"):
        lib.ts_cuda_copy_static_site_params_device.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.ts_cuda_copy_static_site_params_device.restype = ctypes.c_int

    lib.ts_cuda_copy_live_tiles_device.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_copy_live_tiles_device.restype = ctypes.c_int

    # Spatial R4: Honest-View Geometric SLAM Ledger & 16-Region Nav Cache BFS
    lib.ts_cuda_batch_update_slam_ledger.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_batch_update_slam_ledger.restype = None

    lib.ts_cuda_reset_slam_ledger_env.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ts_cuda_reset_slam_ledger_env.restype = None

    # Verify exact ABI parity with C99/Python structs
    c_spec = lib.ts_cuda_sizeof_mutator_spec()
    if c_spec != ctypes.sizeof(TSMutatorSpec) or c_spec != 64:
        raise RuntimeError(f"CUDA ABI mismatch for TSMutatorSpec: CUDA={c_spec}, expected=64")
    c_stats = lib.ts_cuda_sizeof_episode_stats()
    if c_stats != ctypes.sizeof(TSEpisodeStats):
        raise RuntimeError(f"CUDA ABI mismatch for TSEpisodeStats: CUDA={c_stats}, Python={ctypes.sizeof(TSEpisodeStats)}")
    c_ev = lib.ts_cuda_sizeof_event()
    if c_ev != ctypes.sizeof(TSEvent) or c_ev != EVENT_DTYPE.itemsize:
        raise RuntimeError(f"CUDA ABI mismatch for TSEvent: CUDA={c_ev}, Python={ctypes.sizeof(TSEvent)}")
    c_cev = lib.ts_cuda_sizeof_comms_event()
    if c_cev != ctypes.sizeof(TSCommsEvent) or c_cev != COMMS_EVENT_DTYPE.itemsize:
        raise RuntimeError(
            f"CUDA ABI mismatch for TSCommsEvent: CUDA={c_cev}, Python={ctypes.sizeof(TSCommsEvent)}"
        )
    c_cst = lib.ts_cuda_sizeof_comms_stats()
    if c_cst != ctypes.sizeof(TSCommsStats):
        raise RuntimeError(
            f"CUDA ABI mismatch for TSCommsStats: CUDA={c_cst}, Python={ctypes.sizeof(TSCommsStats)}"
        )
    c_env = lib.ts_cuda_sizeof_env()
    if c_env != _TS_ENV_STRIDE:
        raise RuntimeError(f"CUDA ABI mismatch for TSEnv: CUDA={c_env}, expected={_TS_ENV_STRIDE}")

    _CUDA_LIB = lib
    return lib


def _u8_ptr(arr: np.ndarray) -> ctypes._Pointer[ctypes.c_uint8]:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _u64_ptr(arr: np.ndarray) -> ctypes._Pointer[ctypes.c_uint64]:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))


def _i32_ptr(arr: np.ndarray) -> ctypes._Pointer[ctypes.c_int]:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _check_rc(rc: int, fn_name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{fn_name} failed with error code {rc}")


class TactiSwarmCudaVecEnv:
    """Zero-copy GPU-resident vectorized TactiSwarm environment backed by CUDA."""

    is_cuda_env: bool = True

    def __init__(
        self,
        n_envs: int = 1,
        preset_id: int = 0,
        map_seed: int = 0,
        seed: int = 42,
        auto_reset: bool = True,
        spec: TSMutatorSpec | None = None,
        specs: Sequence[TSMutatorSpec] | None = None,
        map_id: int = 0,
        map_select: int = 0,
        include_nav_obs: bool = False,
        include_audio_obs: bool = False,
        include_vis_obs: bool = False,
        include_slam_obs: bool = False,
        include_callout_mask: bool = False,
        device: torch.device | str | int = "cuda:0",
    ) -> None:
        if n_envs <= 0:
            raise ValueError(f"n_envs must be positive, got {n_envs}")
        if not torch.cuda.is_available():
            raise RuntimeError("TactiSwarmCudaVecEnv requires a CUDA-capable GPU")

        dev_req = torch.device(device)
        if dev_req.type != "cuda":
            raise ValueError(f"TactiSwarmCudaVecEnv requires a CUDA device, got {dev_req}")
        self.device_id = torch.cuda.current_device() if dev_req.index is None else int(dev_req.index)
        self.device = torch.device(f"cuda:{self.device_id}")

        self._lib = load_cuda_lib()
        self.n_envs = int(n_envs)
        self.auto_reset = bool(auto_reset)
        self.include_nav_obs = bool(include_nav_obs)
        self.include_audio_obs = bool(include_audio_obs)
        self.include_vis_obs = bool(include_vis_obs)
        self.include_slam_obs = bool(include_slam_obs)
        self.include_callout_mask = bool(include_callout_mask)
        self._defer_nav_obs = False
        self._base_seed = int(seed)
        self._reset_counter = 0

        # Ensure PyTorch CUDA context is initialized on target device without clobbering caller's device
        with torch.cuda.device(self.device_id):
            ptr = self._lib.ts_cuda_batch_create(self.n_envs, self.device_id)
        if not ptr:
            raise MemoryError(f"ts_cuda_batch_create({self.n_envs}, device={self.device_id}) failed")
        self._batch: int | None = int(ptr)

        # Host-side 64-byte-aligned per-env TSMutatorSpec mirrors: active _specs vs staged _pending_specs
        self._specs_array_type = TSMutatorSpec * self.n_envs
        self._specs_buf, self._specs = _aligned_mutator_spec_array(self.n_envs)
        self._pending_specs_buf, self._pending_specs = _aligned_mutator_spec_array(self.n_envs)
        self._pending_dirty = np.zeros((self.n_envs,), dtype=np.uint8)
        if specs is not None:
            self.set_mutators(specs)
        elif spec is not None:
            self.set_mutators(spec)
        else:
            default_spec = preset_mutator(
                preset_id=preset_id,
                map_seed=map_seed,
                map_id=map_id,
                map_select=map_select,
            )
            self.set_mutators(default_spec)
        self._commit_pending_specs(None)

        # Preallocated contiguous GPU-resident observation, reward & done tensors
        dev = self.device
        self._env_dims = torch.full((self.n_envs,), OBS_POS_SCALE, dtype=torch.float32, device=dev)
        self._sync_env_dims()
        self.self_obs = torch.zeros((self.n_envs, MAX_AGENTS, SELF_OBS_DIM), dtype=torch.float32, device=dev)
        self.ray_obs = torch.zeros((self.n_envs, MAX_AGENTS, NUM_RAYS, RAY_FEAT_DIM), dtype=torch.float32, device=dev)
        self.tokens = torch.zeros((self.n_envs, MAX_AGENTS, MAX_TOKENS, TOKEN_DIM), dtype=torch.float32, device=dev)
        self.token_mask = torch.zeros((self.n_envs, MAX_AGENTS, MAX_TOKENS), dtype=torch.uint8, device=dev)
        self.rule_card = torch.zeros((self.n_envs, RULE_CARD_DIM), dtype=torch.float32, device=dev)
        self.global_state = torch.zeros((self.n_envs, GLOBAL_STATE_DIM), dtype=torch.float32, device=dev)
        self.rewards = torch.zeros((self.n_envs, MAX_AGENTS, NUM_REW_COMPS), dtype=torch.float32, device=dev)
        self.dones = torch.zeros((self.n_envs,), dtype=torch.uint8, device=dev)

        # Reusable GPU action scratch buffers (for padding active n_agents -> MAX_AGENTS or H2D copies)
        self._move_buf = torch.zeros((self.n_envs, MAX_AGENTS), dtype=torch.uint8, device=dev)
        self._aim_buf = torch.full((self.n_envs, MAX_AGENTS), AIM_IDX_ZERO, dtype=torch.uint8, device=dev)
        self._act_buf = torch.zeros((self.n_envs, MAX_AGENTS), dtype=torch.uint8, device=dev)
        self._callout_buf = torch.zeros((self.n_envs, MAX_AGENTS), dtype=torch.uint8, device=dev)
        self._posture_buf = torch.zeros((self.n_envs, MAX_AGENTS), dtype=torch.uint8, device=dev)
        self._reload_buf = torch.zeros((self.n_envs, MAX_AGENTS), dtype=torch.uint8, device=dev)
        self._reload_mask_buf = torch.zeros((self.n_envs, MAX_AGENTS), dtype=torch.uint8, device=dev)
        self._callout_mask: torch.Tensor | None = None
        self._auto_posture_flags: torch.Tensor | None = None

        # Lazy GPU-resident sidecar outputs
        self._nav_obs: torch.Tensor | None = None
        self._critic_map_feats: torch.Tensor | None = None
        self._bfs_dist_a: torch.Tensor | None = None
        self._bfs_dist_b: torch.Tensor | None = None
        self._bfs_armed_dist: torch.Tensor | None = None
        self._audio_obs: torch.Tensor | None = None
        self._vis_obs: torch.Tensor | None = None
        self._slam_obs: torch.Tensor | None = None
        self._slam_ones: torch.Tensor | None = None
        self._slam_mask_buf: torch.Tensor | None = None

        # Dirty tracking for static tiles & geodesic BFS (device also tracks auto_reset dirty bits)
        self._any_bfs_dirty: bool = True
        self._any_static_tiles_dirty: bool = True
        self._cache_initialized_static: bool = False
        self._cache_initialized_bfs: bool = False
        self._static_tiles_version: int = 0
        self._static_tiles_gen = np.zeros((self.n_envs,), dtype=np.int64)
        self._site_radii: np.ndarray | None = None
        self._site_radii_dirty = np.ones((self.n_envs,), dtype=np.uint8)
        self._match_brief_base: np.ndarray | None = None
        self._match_brief_dirty = np.ones((self.n_envs,), dtype=np.uint8)

        if self.include_slam_obs:
            self._ensure_slam_buffers()

        # Host-side event staging buffers (only filled when get_events() is called)
        self.events = np.zeros((self.n_envs, MAX_EVENTS), dtype=EVENT_DTYPE)
        self.event_counts = np.zeros((self.n_envs,), dtype=np.uint8)
        self.comms_events = np.zeros((self.n_envs, MAX_COMMS_EVENTS), dtype=COMMS_EVENT_DTYPE)
        self.comms_event_counts = np.zeros((self.n_envs,), dtype=np.uint8)

        # Host-side reusable batch stats staging buffer
        self._stats_arr_type = TSEpisodeStats * self.n_envs
        self._stats_staging = self._stats_arr_type()

        self._obs_view = BatchObs(
            self_obs=self.self_obs,
            ray_obs=self.ray_obs,
            tokens=self.tokens,
            token_mask=self.token_mask,
            rule_card=self.rule_card,
            global_state=self.global_state,
            nav_obs=None,
            audio_obs=None,
            vis_obs=None,
            slam_obs=self._slam_obs if self.include_slam_obs else None,
            env_dims=self._env_dims,
        )

    def _stream_ptr(self) -> ctypes.c_void_p:
        return ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)

    def _ensure_open(self) -> ctypes.c_void_p:
        if self._batch is None:
            raise RuntimeError("TactiSwarmCudaVecEnv is already closed")
        return ctypes.c_void_p(self._batch)

    @property
    def team_size(self) -> int:
        return int(self._specs[0].team_size)

    @property
    def n_agents(self) -> int:
        return 2 * self.team_size

    @property
    def env_dims(self) -> torch.Tensor:
        """Per-environment logical map dimension in meters, shape ``[n_envs]`` float32 (do not mutate)."""
        return self._env_dims

    @property
    def env_state_bytes(self) -> int:
        return int(self._lib.ts_cuda_sizeof_env())

    def enable_nav_obs(self, enabled: bool = True, *, defer: bool = False) -> None:
        """Toggle automatic population of ``BatchObs.nav_obs`` on reset/observe/step."""
        self.include_nav_obs = bool(enabled)
        self._defer_nav_obs = bool(enabled and defer)
        if not self.include_nav_obs or self._defer_nav_obs:
            self._obs_view.nav_obs = None
        elif self._batch is not None:
            self._obs_view.nav_obs = self.compute_nav_obs()

    def _ensure_slam_buffers(self) -> torch.Tensor:
        if self._slam_obs is None:
            self._slam_obs = torch.zeros(
                (self.n_envs, MAX_AGENTS, SLAM_GRID, SLAM_GRID, SLAM_CHANNELS),
                dtype=torch.float32,
                device=self.device,
            )
            self._slam_ones = torch.ones((self.n_envs,), dtype=torch.uint8, device=self.device)
            self._slam_mask_buf = torch.zeros((self.n_envs,), dtype=torch.uint8, device=self.device)
        return self._slam_obs

    def enable_slam_obs(self, enabled: bool = True) -> None:
        """Toggle opt-in GPU Honest-View 16x16x3 geometric SLAM ledger population on reset/step."""
        was_enabled = self.include_slam_obs
        self.include_slam_obs = bool(enabled)
        if not self.include_slam_obs:
            self._obs_view.slam_obs = None
            return
        slam = self._ensure_slam_buffers()
        self._obs_view.slam_obs = slam
        if not was_enabled and self._batch is not None:
            assert self._slam_ones is not None
            self._lib.ts_cuda_batch_update_slam_ledger(
                ctypes.c_void_p(self._batch),
                ctypes.c_void_p(self._slam_ones.data_ptr()),
                ctypes.c_void_p(0),
                ctypes.c_void_p(slam.data_ptr()),
                self._stream_ptr(),
            )

    def wipe_slam_ledger(self, env_mask: Any = None, agent_mask: Any = None) -> None:
        """Zero selected ``[e, i, :, :, :]`` GPU SLAM ledger slots without re-stamping."""
        if self._slam_obs is None:
            return
        if env_mask is None and agent_mask is None:
            self._slam_obs.zero_()
            return
        e_bool: torch.Tensor | None = None
        if env_mask is not None:
            if isinstance(env_mask, torch.Tensor):
                et = env_mask.to(device=self.device, dtype=torch.bool)
            else:
                et = torch.as_tensor(np.asarray(env_mask) != 0, dtype=torch.bool, device=self.device)
            if tuple(et.shape) != (self.n_envs,):
                raise ValueError(f"env_mask must have shape ({self.n_envs},), got {tuple(et.shape)}")
            e_bool = et
        a_bool: torch.Tensor | None = None
        if agent_mask is not None:
            if isinstance(agent_mask, torch.Tensor):
                at = agent_mask.to(device=self.device, dtype=torch.bool)
            else:
                at = torch.as_tensor(np.asarray(agent_mask) != 0, dtype=torch.bool, device=self.device)
            if tuple(at.shape) not in ((MAX_AGENTS,), (self.n_envs, MAX_AGENTS)):
                raise ValueError(
                    f"agent_mask must have shape ({MAX_AGENTS},) or ({self.n_envs}, {MAX_AGENTS}), got {tuple(at.shape)}"
                )
            a_bool = at
        if e_bool is not None and a_bool is None:
            self._slam_obs.masked_fill_(e_bool[:, None, None, None, None], 0.0)
        elif e_bool is None and a_bool is not None:
            if a_bool.ndim == 1:
                self._slam_obs.masked_fill_(a_bool[None, :, None, None, None], 0.0)
            else:
                self._slam_obs.masked_fill_(a_bool[:, :, None, None, None], 0.0)
        else:
            assert e_bool is not None and a_bool is not None
            sel = (e_bool[:, None] & a_bool[None, :]) if a_bool.ndim == 1 else (e_bool[:, None] & a_bool)
            self._slam_obs.masked_fill_(sel[:, :, None, None, None], 0.0)

    def enable_multimodal_obs(
        self,
        *,
        audio: bool | None = None,
        vis: bool | None = None,
    ) -> None:
        """Toggle opt-in GPU Honest-View audio (2x32) and/or visual (64x64x3 patch-major) observations."""
        if audio is not None:
            self.include_audio_obs = bool(audio)
        if vis is not None:
            self.include_vis_obs = bool(vis)
        if not self.include_audio_obs:
            self._obs_view.audio_obs = None
        if not self.include_vis_obs:
            self._obs_view.vis_obs = None
        if self._batch is not None and (self.include_audio_obs or self.include_vis_obs):
            self._refresh_multimodal_view()

    def _refresh_multimodal_view(
        self,
        vis_agent_mask: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        if not self.include_audio_obs and not self.include_vis_obs:
            return
        vis_out, aud_out = self.compute_multimodal_obs(
            need_vis=self.include_vis_obs,
            need_audio=self.include_audio_obs,
            vis_agent_mask=vis_agent_mask,
        )
        self._obs_view.vis_obs = vis_out if self.include_vis_obs else None
        self._obs_view.audio_obs = aud_out if self.include_audio_obs else None

    def compute_multimodal_obs(
        self,
        *,
        need_vis: bool = True,
        need_audio: bool = True,
        vis_agent_mask: torch.Tensor | np.ndarray | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Compute GPU-resident Honest-View 64x64x3 patch-major visual crops and/or 2x32 binaural audio."""
        batch = self._ensure_open()
        if not need_vis and not need_audio:
            return None, None

        vis_ptr = ctypes.c_void_p(0)
        aud_ptr = ctypes.c_void_p(0)
        mask_ptr = ctypes.c_void_p(0)
        mask_t: torch.Tensor | None = None

        if need_vis:
            if self._vis_obs is None:
                self._vis_obs = torch.zeros(
                    (self.n_envs, MAX_AGENTS, VIS_H, VIS_W, VIS_C),
                    dtype=torch.float32,
                    device=self.device,
                )
            vis_ptr = ctypes.c_void_p(self._vis_obs.data_ptr())
            if vis_agent_mask is not None:
                if isinstance(vis_agent_mask, torch.Tensor):
                    mask_t = vis_agent_mask.to(device=self.device, dtype=torch.uint8).contiguous()
                else:
                    mask_t = torch.from_numpy(
                        np.ascontiguousarray(vis_agent_mask, dtype=np.uint8)
                    ).to(device=self.device)
                if tuple(mask_t.shape) != (self.n_envs, MAX_AGENTS):
                    raise ValueError(
                        f"vis_agent_mask must have shape ({self.n_envs}, {MAX_AGENTS}), got {tuple(mask_t.shape)}"
                    )
                mask_ptr = ctypes.c_void_p(mask_t.data_ptr())

        if need_audio:
            if self._audio_obs is None:
                self._audio_obs = torch.zeros(
                    (self.n_envs, MAX_AGENTS, AUDIO_EARS, AUDIO_DIM),
                    dtype=torch.float32,
                    device=self.device,
                )
            aud_ptr = ctypes.c_void_p(self._audio_obs.data_ptr())

        rc = self._lib.ts_cuda_batch_compute_multimodal_obs(
            batch,
            vis_ptr,
            aud_ptr,
            mask_ptr,
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_batch_compute_multimodal_obs")
        return (
            self._vis_obs if need_vis else None,
            self._audio_obs if need_audio else None,
        )

    def compute_audio_obs(self) -> torch.Tensor:
        """Compute GPU-resident 2x32 binaural audio envelopes ``[n_envs, MAX_AGENTS, 2, 32]`` float32."""
        _, aud = self.compute_multimodal_obs(need_vis=False, need_audio=True)
        assert aud is not None
        return aud

    def compute_vis_obs(self, vis_agent_mask: torch.Tensor | np.ndarray | None = None) -> torch.Tensor:
        """Compute GPU-resident Honest-View patch-major visual crops ``[n_envs, MAX_AGENTS, 64, 64, 3]``."""
        vis, _ = self.compute_multimodal_obs(
            need_vis=True, need_audio=False, vis_agent_mask=vis_agent_mask
        )
        assert vis is not None
        return vis

    def _sync_env_dims(self, mask: np.ndarray | None = None) -> None:
        if mask is None:
            dims_np = np.array(
                [float(map_dims(resolve_map_id(self._specs[i]))[0]) for i in range(self.n_envs)],
                dtype=np.float32,
            )
            self._env_dims.copy_(torch.from_numpy(dims_np), non_blocking=False)
            return
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return
        dims_np = np.array(
            [float(map_dims(resolve_map_id(self._specs[int(i)]))[0]) for i in idx],
            dtype=np.float32,
        )
        idx_t = torch.from_numpy(np.ascontiguousarray(idx, dtype=np.int64)).to(
            device=self.device, non_blocking=False
        )
        src_t = torch.from_numpy(dims_np).to(device=self.device, non_blocking=False)
        self._env_dims.index_copy_(0, idx_t, src_t)

    def _stage_mutators(
        self,
        specs: TSMutatorSpec | Sequence[TSMutatorSpec],
        mask: np.ndarray | None = None,
    ) -> None:
        """Stage mutator specs into ``_pending_specs`` without modifying live ``_specs``."""
        if isinstance(specs, TSMutatorSpec):
            targets = range(self.n_envs) if mask is None else np.flatnonzero(mask)
            for i in targets:
                idx = int(i)
                ctypes.memmove(
                    ctypes.byref(self._pending_specs[idx]),
                    ctypes.byref(specs),
                    ctypes.sizeof(TSMutatorSpec),
                )
                self._pending_dirty[idx] = 1
        else:
            if len(specs) != self.n_envs:
                raise ValueError(f"Expected {self.n_envs} mutator specs, got {len(specs)}")
            targets = range(self.n_envs) if mask is None else np.flatnonzero(mask)
            for i in targets:
                idx = int(i)
                ctypes.memmove(
                    ctypes.byref(self._pending_specs[idx]),
                    ctypes.byref(specs[idx]),
                    ctypes.sizeof(TSMutatorSpec),
                )
                self._pending_dirty[idx] = 1

    def _commit_pending_specs(self, mask: np.ndarray | None = None) -> None:
        """Copy dirty staged specs into active ``_specs`` for slots being reset."""
        if not bool(self._pending_dirty.any()):
            return
        dirty = (
            self._pending_dirty != 0
            if mask is None
            else ((self._pending_dirty != 0) & (mask != 0))
        )
        for i in np.flatnonzero(dirty):
            idx = int(i)
            ctypes.memmove(
                ctypes.byref(self._specs[idx]),
                ctypes.byref(self._pending_specs[idx]),
                ctypes.sizeof(TSMutatorSpec),
            )
            self._pending_dirty[idx] = 0

    def set_mutators(self, specs: TSMutatorSpec | Sequence[TSMutatorSpec]) -> None:
        """Stage per-environment mutator specs (takes effect on each env's next reset)."""
        self._stage_mutators(specs, None)

    def _normalize_mask(self, mask: Any, name: str) -> np.ndarray:
        if isinstance(mask, torch.Tensor):
            arr = mask.detach().to("cpu", non_blocking=False).numpy()
        else:
            arr = np.asarray(mask)
        if arr.shape != (self.n_envs,):
            raise ValueError(f"{name} must have shape ({self.n_envs},), got {arr.shape}")
        # Always return a fresh pageable copy so async H2D DMA never aliases caller-owned pinned memory.
        if arr.dtype == np.uint8:
            return np.array(arr, dtype=np.uint8, copy=True, order="C")
        if arr.dtype == np.bool_:
            return np.array(arr, dtype=np.uint8, copy=True, order="C")
        return np.array(arr != 0, dtype=np.uint8, copy=True, order="C")

    def reset(
        self,
        seeds: np.ndarray | Sequence[int] | int | None = None,
        reset_mask: np.ndarray | Sequence[bool | int] | torch.Tensor | None = None,
        specs: TSMutatorSpec | Sequence[TSMutatorSpec] | None = None,
    ) -> BatchObs:
        """Reset all (or masked) environments on GPU and return GPU-resident BatchObs."""
        batch = self._ensure_open()

        mask_arr: np.ndarray | None = None
        if reset_mask is not None:
            mask_arr = self._normalize_mask(reset_mask, "reset_mask")

        seed_arr: np.ndarray | None = None
        if seeds is not None and not isinstance(seeds, (int, np.integer)):
            seed_arr = np.ascontiguousarray(seeds, dtype=np.uint64)
            if seed_arr.shape != (self.n_envs,):
                raise ValueError(f"seeds must have shape ({self.n_envs},), got {seed_arr.shape}")

        if specs is not None:
            self._stage_mutators(specs, mask_arr)

        s0: int | None = None
        if seeds is None:
            s0 = self._base_seed + self._reset_counter * self.n_envs
            self._reset_counter += 1
        elif isinstance(seeds, (int, np.integer)):
            s0 = int(seeds)

        if mask_arr is not None and not mask_arr.any():
            return self._obs_view

        self._commit_pending_specs(mask_arr)

        if seed_arr is None:
            assert s0 is not None
            seed_arr = np.arange(s0, s0 + self.n_envs, dtype=np.uint64)

        mask_ptr = _u8_ptr(mask_arr) if mask_arr is not None else ctypes.POINTER(ctypes.c_uint8)()
        rc = self._lib.ts_cuda_batch_reset(
            batch,
            self._specs,
            _u64_ptr(seed_arr),
            mask_ptr,
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_batch_reset")

        if mask_arr is None:
            self._sync_env_dims()
            self.invalidate_static_blueprint_cache()
        else:
            self._sync_env_dims(mask_arr != 0)
            self.invalidate_static_blueprint_cache(mask_arr != 0)
        self._any_bfs_dirty = True
        self._any_static_tiles_dirty = True
        if self.include_slam_obs:
            slam = self._ensure_slam_buffers()
            assert self._slam_ones is not None and self._slam_mask_buf is not None
            if mask_arr is None:
                self._lib.ts_cuda_batch_update_slam_ledger(
                    batch,
                    ctypes.c_void_p(self._slam_ones.data_ptr()),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(slam.data_ptr()),
                    self._stream_ptr(),
                )
            else:
                self._slam_mask_buf.copy_(torch.from_numpy(mask_arr), non_blocking=False)
                m_ptr = ctypes.c_void_p(self._slam_mask_buf.data_ptr())
                self._lib.ts_cuda_batch_update_slam_ledger(
                    batch,
                    m_ptr,
                    m_ptr,
                    ctypes.c_void_p(slam.data_ptr()),
                    self._stream_ptr(),
                )
            self._obs_view.slam_obs = slam
        if mask_arr is None:
            return self.observe()
        return self._observe_masked(mask_arr)

    def _observe_masked(self, mask_arr: np.ndarray) -> BatchObs:
        batch = self._ensure_open()
        rc = self._lib.ts_cuda_batch_observe(
            batch,
            _u8_ptr(mask_arr),
            ctypes.c_void_p(self.self_obs.data_ptr()),
            ctypes.c_void_p(self.ray_obs.data_ptr()),
            ctypes.c_void_p(self.tokens.data_ptr()),
            ctypes.c_void_p(self.token_mask.data_ptr()),
            ctypes.c_void_p(self.rule_card.data_ptr()),
            ctypes.c_void_p(self.global_state.data_ptr()),
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_batch_observe")
        if self.include_nav_obs:
            if self._defer_nav_obs:
                self._obs_view.nav_obs = None
            else:
                self._obs_view.nav_obs = self.compute_nav_obs()
        self._refresh_multimodal_view()
        self._refresh_callout_mask_view()
        return self._obs_view

    def observe(self, observe_mask: np.ndarray | Sequence[bool | int] | torch.Tensor | None = None) -> BatchObs:
        """Recompute GPU-resident observations for all (or masked) environments."""
        batch = self._ensure_open()
        if observe_mask is not None:
            mask_arr = self._normalize_mask(observe_mask, "observe_mask")
            if not mask_arr.any():
                return self._obs_view
            return self._observe_masked(mask_arr)

        rc = self._lib.ts_cuda_batch_observe(
            batch,
            ctypes.POINTER(ctypes.c_uint8)(),
            ctypes.c_void_p(self.self_obs.data_ptr()),
            ctypes.c_void_p(self.ray_obs.data_ptr()),
            ctypes.c_void_p(self.tokens.data_ptr()),
            ctypes.c_void_p(self.token_mask.data_ptr()),
            ctypes.c_void_p(self.rule_card.data_ptr()),
            ctypes.c_void_p(self.global_state.data_ptr()),
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_batch_observe")
        if self.include_nav_obs:
            if self._defer_nav_obs:
                self._obs_view.nav_obs = None
            else:
                self._obs_view.nav_obs = self.compute_nav_obs()
        self._refresh_multimodal_view()
        self._refresh_callout_mask_view()
        return self._obs_view

    def observe_env(self, env_idx: int) -> BatchObs:
        """Recompute observations for a single environment slot on GPU in-place."""
        batch = self._ensure_open()
        if env_idx < 0 or env_idx >= self.n_envs:
            raise IndexError(f"env_idx {env_idx} out of range [0, {self.n_envs})")
        rc = self._lib.ts_cuda_observe_env(
            batch,
            int(env_idx),
            ctypes.c_void_p(self.self_obs[env_idx].data_ptr()),
            ctypes.c_void_p(self.ray_obs[env_idx].data_ptr()),
            ctypes.c_void_p(self.tokens[env_idx].data_ptr()),
            ctypes.c_void_p(self.token_mask[env_idx].data_ptr()),
            ctypes.c_void_p(self.rule_card[env_idx].data_ptr()),
            ctypes.c_void_p(self.global_state[env_idx].data_ptr()),
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_observe_env")
        if self.include_nav_obs:
            if self._defer_nav_obs:
                self._obs_view.nav_obs = None
            else:
                self._obs_view.nav_obs = self.compute_nav_obs()
        self._refresh_multimodal_view()
        self._refresh_callout_mask_view()
        return self._obs_view

    def enable_callout_mask(self, enabled: bool = True) -> None:
        """Toggle automatic population of ``BatchObs.callout_mask`` on reset/observe/step."""
        self.include_callout_mask = bool(enabled)
        if not self.include_callout_mask:
            self._obs_view.callout_mask = None
        elif self._batch is not None:
            self._obs_view.callout_mask = self.compute_callout_mask()

    def _ensure_callout_mask_buffer(self) -> torch.Tensor:
        if self._callout_mask is None:
            self._callout_mask = torch.zeros(
                (self.n_envs, MAX_AGENTS, NUM_CALLOUT_ACTS), dtype=torch.uint8, device=self.device
            )
        return self._callout_mask

    def compute_callout_mask(self) -> torch.Tensor:
        """Compute GPU-resident callout masks ``[n_envs, MAX_AGENTS, NUM_CALLOUT_ACTS]`` uint8."""
        batch = self._ensure_open()
        buf = self._ensure_callout_mask_buffer()
        rc = self._lib.ts_cuda_batch_compute_callout_mask(
            batch,
            ctypes.c_void_p(buf.data_ptr()),
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_batch_compute_callout_mask")
        return buf

    def _refresh_callout_mask_view(self) -> None:
        if self.include_callout_mask:
            self._obs_view.callout_mask = self.compute_callout_mask()
        else:
            self._obs_view.callout_mask = None

    def _prepare_action(self, arr: Any, buf: torch.Tensor, default_val: int) -> torch.Tensor:
        if isinstance(arr, torch.Tensor):
            t = arr
            if t.ndim == 1 and self.n_envs == 1:
                t = t.unsqueeze(0)
            if t.ndim != 2 or t.shape[0] != self.n_envs:
                raise ValueError(f"Action tensor must have shape ({self.n_envs}, A), got {tuple(t.shape)}")
            if (
                t.device == self.device
                and t.dtype == torch.uint8
                and t.shape[1] == MAX_AGENTS
                and t.is_contiguous()
            ):
                return t
            if t.shape[1] > MAX_AGENTS:
                raise ValueError(f"Action agent dim {t.shape[1]} exceeds MAX_AGENTS={MAX_AGENTS}")
            if t.device != self.device or t.dtype != torch.uint8:
                if t.dtype != torch.uint8:
                    if t.is_floating_point() or t.is_complex() or t.dtype == torch.bool:
                        raise ValueError(f"Action tensor must have an integer dtype, got {t.dtype}")
                    if t.numel() > 0:
                        lo = int(t.min().item())
                        hi = int(t.max().item())
                        if lo < 0 or hi > 255:
                            raise ValueError(f"Action values must be in [0, 255], got [{lo}, {hi}]")
                t = t.to(device=self.device, dtype=torch.uint8, non_blocking=True)
            if t.shape[1] == MAX_AGENTS:
                return t.contiguous()
            buf.fill_(default_val)
            buf[:, : t.shape[1]].copy_(t)
            return buf

        raw = np.asarray(arr)
        if raw.dtype == np.uint8:
            a = raw
        elif np.issubdtype(raw.dtype, np.integer):
            if raw.size > 0:
                lo = int(raw.min())
                hi = int(raw.max())
                if lo < 0 or hi > 255:
                    raise ValueError(f"Action values must be in [0, 255], got [{lo}, {hi}]")
            a = raw.astype(np.uint8, copy=False)
        else:
            raise ValueError(f"Action array must have an integer dtype, got {raw.dtype}")
        if a.ndim == 1 and self.n_envs == 1:
            a = a[np.newaxis, :]
        if a.ndim != 2 or a.shape[0] != self.n_envs:
            raise ValueError(f"Action array must have shape ({self.n_envs}, A), got {a.shape}")
        if a.shape[1] > MAX_AGENTS:
            raise ValueError(f"Action agent dim {a.shape[1]} exceeds MAX_AGENTS={MAX_AGENTS}")
        a_t = torch.from_numpy(np.ascontiguousarray(a)).to(device=self.device, dtype=torch.uint8, non_blocking=True)
        if a.shape[1] == MAX_AGENTS:
            buf.copy_(a_t)
            return buf
        buf.fill_(default_val)
        buf[:, : a.shape[1]].copy_(a_t)
        return buf

    def compute_reload_mask(self) -> torch.Tensor:
        """Return ``[n_envs, MAX_AGENTS]`` GPU uint8 manual-reload legality mask (1 = legal, 0 = masked)."""
        batch = self._ensure_open()
        rc = self._lib.ts_cuda_batch_compute_reload_mask(
            batch,
            ctypes.c_void_p(self._reload_mask_buf.data_ptr()),
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_batch_compute_reload_mask")
        return self._reload_mask_buf

    def step(
        self,
        move_dirs: Any,
        aim_deltas: Any,
        stance_acts: Any,
        callouts: Any | None = None,
        auto_reset: bool | None = None,
        postures: Any | None = None,
        reloads: Any | None = None,
    ) -> tuple[BatchObs, torch.Tensor, torch.Tensor]:
        """Advance all environments by one 20 Hz tick on GPU with zero host round-trips.

        ``callouts`` is an optional 4th uint8 action array/tensor ``[n_envs, A]`` (Team Comms RFC v7 M2);
        omitting it or passing ``None`` defaults to all silent (0).
        ``postures`` is an optional 5th uint8 action array/tensor ``[n_envs, A]`` (RFC #119 P0:
        ``0=KEEP, 1=STAND, 2=CROUCH, 3=PRONE``); omitting it or passing ``None`` defaults to all KEEP (0).
        ``reloads`` is an optional 6th uint8 action array/tensor ``[n_envs, A]`` (Issue #1447:
        ``0=AUTO, 1=HOLD, 2=RELOAD``); omitting it or passing ``None`` defaults to all AUTO (0).
        """
        batch = self._ensure_open()
        m_t = self._prepare_action(move_dirs, self._move_buf, 0)
        a_t = self._prepare_action(aim_deltas, self._aim_buf, AIM_IDX_ZERO)
        s_t = self._prepare_action(stance_acts, self._act_buf, 0)
        # Keep c_t/p_t/r_t alive across the CUDA kernel launch when _prepare_action allocates temporary tensors.
        c_t = self._prepare_action(callouts, self._callout_buf, 0) if callouts is not None else None
        c_ptr = ctypes.c_void_p(c_t.data_ptr()) if c_t is not None else ctypes.c_void_p(0)
        p_t = (
            self._prepare_action(postures, self._posture_buf, POSTURE_ACT_KEEP)
            if postures is not None
            else None
        )
        p_ptr = ctypes.c_void_p(p_t.data_ptr()) if p_t is not None else ctypes.c_void_p(0)
        r_t = (
            self._prepare_action(reloads, self._reload_buf, RELOAD_ACT_AUTO)
            if reloads is not None
            else None
        )
        r_ptr = ctypes.c_void_p(r_t.data_ptr()) if r_t is not None else ctypes.c_void_p(0)
        if self.include_callout_mask:
            cm_buf = self._ensure_callout_mask_buffer()
            cm_ptr = ctypes.c_void_p(cm_buf.data_ptr())
        else:
            cm_buf = None
            cm_ptr = ctypes.c_void_p(0)
        ar = self.auto_reset if auto_reset is None else bool(auto_reset)

        rc = self._lib.ts_cuda_batch_step_ex2(
            batch,
            ctypes.c_void_p(m_t.data_ptr()),
            ctypes.c_void_p(a_t.data_ptr()),
            ctypes.c_void_p(s_t.data_ptr()),
            c_ptr,
            p_ptr,
            r_ptr,
            ctypes.c_void_p(self.self_obs.data_ptr()),
            ctypes.c_void_p(self.ray_obs.data_ptr()),
            ctypes.c_void_p(self.tokens.data_ptr()),
            ctypes.c_void_p(self.token_mask.data_ptr()),
            ctypes.c_void_p(self.rule_card.data_ptr()),
            ctypes.c_void_p(self.global_state.data_ptr()),
            ctypes.c_void_p(self.rewards.data_ptr()),
            ctypes.c_void_p(self.dones.data_ptr()),
            cm_ptr,
            ctypes.c_uint8(1 if ar else 0),
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_batch_step_ex2")
        self._obs_view.callout_mask = cm_buf

        if ar:
            # Under auto_reset=True, device kernel sets d_bfs_dirty/d_static_dirty
            # on done envs without any host sync; mark host flags so next extras call checks device dirty bits.
            self._any_bfs_dirty = True
            self._any_static_tiles_dirty = True
            self.invalidate_static_blueprint_cache()

        if self.include_slam_obs:
            slam = self._ensure_slam_buffers()
            reset_ptr = ctypes.c_void_p(self.dones.data_ptr()) if ar else ctypes.c_void_p(0)
            self._lib.ts_cuda_batch_update_slam_ledger(
                batch,
                reset_ptr,
                ctypes.c_void_p(0),
                ctypes.c_void_p(slam.data_ptr()),
                self._stream_ptr(),
            )
            self._obs_view.slam_obs = slam

        if self.include_nav_obs:
            if self._defer_nav_obs:
                self._obs_view.nav_obs = None
            else:
                self._obs_view.nav_obs = self.compute_nav_obs()
        self._refresh_multimodal_view()
        return self._obs_view, self.rewards, self.dones

    def compute_rollout_extras(
        self,
        *,
        need_nav: bool = False,
        out_cmap: torch.Tensor | None = None,
        out_geo: torch.Tensor | None = None,
        unclipped_bfs: bool = False,
        ally_distinct_flag: bool = False,
        smooth_graze: bool = False,
    ) -> torch.Tensor | None:
        """Compute any subset of ``(nav_obs, critic_map_feats, armed_geo_dist)`` in ONE GPU kernel."""
        batch = self._ensure_open()
        if not need_nav and out_cmap is None and out_geo is None:
            return None

        if need_nav:
            if self._nav_obs is None:
                self._nav_obs = torch.zeros((self.n_envs, MAX_AGENTS, NAV_OBS_DIM), dtype=torch.float32, device=self.device)
            nav_ptr = ctypes.c_void_p(self._nav_obs.data_ptr())
        else:
            nav_ptr = ctypes.c_void_p(0)

        if out_cmap is not None:
            if (
                not isinstance(out_cmap, torch.Tensor)
                or out_cmap.device != self.device
                or out_cmap.dtype != torch.float32
                or tuple(out_cmap.shape) != (self.n_envs, CRITIC_MAP_DIM)
                or not out_cmap.is_contiguous()
            ):
                raise ValueError(
                    f"out_cmap must be a contiguous float32 CUDA tensor on {self.device} "
                    f"with shape ({self.n_envs}, {CRITIC_MAP_DIM})"
                )
            cm_ptr = ctypes.c_void_p(out_cmap.data_ptr())
        else:
            cm_ptr = ctypes.c_void_p(0)

        if out_geo is not None:
            if (
                not isinstance(out_geo, torch.Tensor)
                or out_geo.device != self.device
                or out_geo.dtype != torch.float32
                or tuple(out_geo.shape) != (self.n_envs, MAX_AGENTS)
                or not out_geo.is_contiguous()
            ):
                raise ValueError(
                    f"out_geo must be a contiguous float32 CUDA tensor on {self.device} "
                    f"with shape ({self.n_envs}, {MAX_AGENTS})"
                )
            geo_ptr = ctypes.c_void_p(out_geo.data_ptr())
        else:
            geo_ptr = ctypes.c_void_p(0)

        refresh_cache = 0
        if need_nav:
            if self._any_static_tiles_dirty or self._any_bfs_dirty or not self._cache_initialized_static or not self._cache_initialized_bfs:
                refresh_cache = 1
        else:
            if self._any_bfs_dirty or not self._cache_initialized_bfs:
                refresh_cache = 1

        if unclipped_bfs or ally_distinct_flag or smooth_graze:
            rc = self._lib.ts_cuda_batch_compute_rollout_extras_ex(
                batch,
                nav_ptr,
                cm_ptr,
                geo_ptr,
                ctypes.c_int(refresh_cache),
                self._stream_ptr(),
                ctypes.c_int(int(bool(unclipped_bfs))),
                ctypes.c_int(int(bool(ally_distinct_flag))),
                ctypes.c_int(int(bool(smooth_graze))),
            )
            _check_rc(rc, "ts_cuda_batch_compute_rollout_extras_ex")
        else:
            rc = self._lib.ts_cuda_batch_compute_rollout_extras(
                batch,
                nav_ptr,
                cm_ptr,
                geo_ptr,
                ctypes.c_int(refresh_cache),
                self._stream_ptr(),
            )
            _check_rc(rc, "ts_cuda_batch_compute_rollout_extras")

        if refresh_cache:
            self._cache_initialized_bfs = True
            self._any_bfs_dirty = False
            if need_nav:
                self._cache_initialized_static = True
                self._any_static_tiles_dirty = False

        if need_nav:
            self._obs_view.nav_obs = self._nav_obs
            return self._nav_obs
        return None

    def compute_nav_obs(self) -> torch.Tensor:
        """Compute per-agent honest navigation features ``[n_envs, MAX_AGENTS, 32]`` float32 on GPU."""
        out = self.compute_rollout_extras(need_nav=True)
        assert out is not None
        return out

    def compute_critic_map_feats(self, out: torch.Tensor | None = None) -> torch.Tensor:
        """Compute map-aware CTDECritic v3 sidecar features ``[n_envs, 54]`` float32 on GPU."""
        if out is None:
            if self._critic_map_feats is None:
                self._critic_map_feats = torch.zeros((self.n_envs, CRITIC_MAP_DIM), dtype=torch.float32, device=self.device)
            dst = self._critic_map_feats
        else:
            dst = out
        self.compute_rollout_extras(need_nav=False, out_cmap=dst)
        return dst

    def query_site_bfs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Query per-agent geodesic distances ``(dist_a, dist_b, armed_dist)`` uint8 on GPU."""
        batch = self._ensure_open()
        if self._bfs_dist_a is None:
            self._bfs_dist_a = torch.full((self.n_envs, MAX_AGENTS), BFS_UNREACHABLE, dtype=torch.uint8, device=self.device)
            self._bfs_dist_b = torch.full((self.n_envs, MAX_AGENTS), BFS_UNREACHABLE, dtype=torch.uint8, device=self.device)
            self._bfs_armed_dist = torch.full((self.n_envs, MAX_AGENTS), BFS_UNREACHABLE, dtype=torch.uint8, device=self.device)
        assert self._bfs_dist_b is not None and self._bfs_armed_dist is not None

        refresh_cache = 1 if (self._any_bfs_dirty or not self._cache_initialized_bfs) else 0
        rc = self._lib.ts_cuda_batch_query_site_bfs(
            batch,
            ctypes.c_void_p(self._bfs_dist_a.data_ptr()),
            ctypes.c_void_p(self._bfs_dist_b.data_ptr()),
            ctypes.c_void_p(self._bfs_armed_dist.data_ptr()),
            ctypes.c_int(refresh_cache),
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_batch_query_site_bfs")
        if refresh_cache:
            self._cache_initialized_bfs = True
            self._any_bfs_dirty = False
        return self._bfs_dist_a, self._bfs_dist_b, self._bfs_armed_dist

    def get_site_bfs_maps(self) -> np.ndarray:
        """Copy sidecar geodesic BFS grids ``[n_envs, 2, MAP_H, MAP_W]`` (128x128) uint8 to CPU (inspection/tests)."""
        batch = self._ensure_open()
        out = np.empty((self.n_envs, 2, MAP_H, MAP_W), dtype=np.uint8)
        rc = self._lib.ts_cuda_get_site_bfs_maps(batch, _u8_ptr(out), self._stream_ptr())
        _check_rc(rc, "ts_cuda_get_site_bfs_maps")
        self._cache_initialized_bfs = True
        self._any_bfs_dirty = False
        return out

    def get_static_tiles(self) -> np.ndarray:
        """Copy pre-mutator static tile maps ``[n_envs, MAP_H, MAP_W]`` (128x128) uint8 to CPU (inspection/tests)."""
        batch = self._ensure_open()
        out = np.empty((self.n_envs, MAP_H, MAP_W), dtype=np.uint8)
        rc = self._lib.ts_cuda_get_static_tiles(batch, _u8_ptr(out), self._stream_ptr())
        _check_rc(rc, "ts_cuda_get_static_tiles")
        self._cache_initialized_static = True
        self._any_static_tiles_dirty = False
        return out

    def copy_static_tiles_to(self, out: torch.Tensor) -> torch.Tensor:
        """Async zero-sync D2D copy of static tiles ``[n_envs, MAP_H, MAP_W]`` (128x128) uint8 into ``out``."""
        batch = self._ensure_open()
        if (
            out.shape != (self.n_envs, MAP_H, MAP_W)
            or out.dtype != torch.uint8
            or not out.is_cuda
            or not out.is_contiguous()
            or out.device != self.device
        ):
            raise ValueError(
                f"out must be contiguous uint8 CUDA tensor on {self.device} with shape "
                f"({self.n_envs}, {MAP_H}, {MAP_W}), got shape={tuple(out.shape)} "
                f"dtype={out.dtype} device={out.device} contiguous={out.is_contiguous()}"
            )
        refresh = 1 if (self._any_static_tiles_dirty or not self._cache_initialized_static) else 0
        rc = self._lib.ts_cuda_copy_static_tiles_device(
            batch,
            ctypes.c_void_p(int(out.data_ptr())),
            int(refresh),
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_copy_static_tiles_device")
        if refresh:
            self._cache_initialized_static = True
            self._any_static_tiles_dirty = False
        return out

    @property
    def has_static_site_params_device(self) -> bool:
        """True when the loaded CUDA library exports ``ts_cuda_copy_static_site_params_device``."""
        return hasattr(self._lib, "ts_cuda_copy_static_site_params_device")

    def copy_static_site_params_to(self, out: torch.Tensor) -> torch.Tensor:
        """Async zero-sync D2D copy of static site params ``[n_envs, 6]`` fp32 ``[ax,ay,ar,bx,by,br]``."""
        batch = self._ensure_open()
        if not self.has_static_site_params_device:
            raise RuntimeError(
                "Loaded libtactiswarm_cuda.so lacks ts_cuda_copy_static_site_params_device; "
                "rebuild with `make -C sim cuda`"
            )
        if (
            out.shape != (self.n_envs, 6)
            or out.dtype != torch.float32
            or not out.is_cuda
            or not out.is_contiguous()
            or out.device != self.device
        ):
            raise ValueError(
                f"out must be contiguous float32 CUDA tensor on {self.device} with shape "
                f"({self.n_envs}, 6), got shape={tuple(out.shape)} "
                f"dtype={out.dtype} device={out.device} contiguous={out.is_contiguous()}"
            )
        refresh = 1 if (self._any_static_tiles_dirty or not self._cache_initialized_static) else 0
        rc = self._lib.ts_cuda_copy_static_site_params_device(
            batch,
            ctypes.c_void_p(int(out.data_ptr())),
            int(refresh),
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_copy_static_site_params_device")
        if refresh:
            self._cache_initialized_static = True
            self._any_static_tiles_dirty = False
        return out

    def copy_live_tiles_to(self, out: torch.Tensor) -> torch.Tensor:
        """Async zero-sync D2D copy of live ``[n_envs, MAP_H, MAP_W]`` uint8 tiles into ``out``.

        Reads live ``env->tiles`` (including breached doors) without touching or dirtying
        pre-breach ``d_static_tiles`` or ``d_site_bfs`` so Honest-View ``nav_obs`` stays isolated.
        """
        batch = self._ensure_open()
        if (
            out.shape != (self.n_envs, MAP_H, MAP_W)
            or out.dtype != torch.uint8
            or not out.is_cuda
            or not out.is_contiguous()
            or out.device != self.device
        ):
            raise ValueError(
                f"out must be contiguous uint8 CUDA tensor on {self.device} with shape "
                f"({self.n_envs}, {MAP_H}, {MAP_W}), got shape={tuple(out.shape)} "
                f"dtype={out.dtype} device={out.device} contiguous={out.is_contiguous()}"
            )
        if (int(out.data_ptr()) & 15) != 0:
            raise ValueError(
                f"out data pointer must be 16-byte aligned for uint4 copy, got 0x{int(out.data_ptr()):x}"
            )
        rc = self._lib.ts_cuda_copy_live_tiles_device(
            batch,
            ctypes.c_void_p(int(out.data_ptr())),
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_copy_live_tiles_device")
        return out

    @property
    def static_tiles_version(self) -> int:
        """Monotonic counter bumped whenever static tiles / blueprint metadata are invalidated."""
        return int(self._static_tiles_version)

    def invalidate_static_blueprint_cache(self, env_mask: np.ndarray | None = None) -> int:
        """Invalidate cached static blueprint & match-brief metadata (all or masked envs)."""
        self._static_tiles_version += 1
        if env_mask is None:
            self._static_tiles_gen += 1
            self._site_radii_dirty.fill(1)
            self._match_brief_dirty.fill(1)
        else:
            m = np.asarray(env_mask, dtype=bool).reshape(-1)
            if m.shape[0] != self.n_envs:
                raise ValueError(f"env_mask length {m.shape[0]} != n_envs {self.n_envs}")
            if bool(m.any()):
                self._static_tiles_gen[m] += 1
                self._site_radii_dirty[m] = 1
                self._match_brief_dirty[m] = 1
        return int(self._static_tiles_version)

    def get_site_radii(self) -> np.ndarray:
        """Return cached ``[n_envs, 2]`` float32 ``(site_a_r, site_b_r)`` in world meters (zero ABI change)."""
        self._ensure_open()
        if self._site_radii is None:
            self._site_radii = np.zeros((self.n_envs, 2), dtype=np.float32)
            self._site_radii_dirty.fill(1)
        dirty_idx = np.flatnonzero(self._site_radii_dirty != 0)
        if dirty_idx.size > 0:
            off_a = _TSEnvRaw.site_a_r.offset
            off_b = _TSEnvRaw.site_b_r.offset
            for e in dirty_idx:
                buf = self.get_env_state(int(e))
                self._site_radii[int(e), 0] = float(np.frombuffer(buf, dtype=np.float32, count=1, offset=off_a)[0])
                self._site_radii[int(e), 1] = float(np.frombuffer(buf, dtype=np.float32, count=1, offset=off_b)[0])
            self._site_radii_dirty[dirty_idx] = 0
        return self._site_radii

    def get_match_brief_base(self, *, known_map: bool = True) -> np.ndarray:
        """Return cached per-``(env, team)`` unprojected match brief ``[n_envs, 2, 12]`` float32."""
        if not known_map:
            dims_wh = np.asarray([map_dims(resolve_map_id(sp)) for sp in self._specs], dtype=np.int32)
            radii = np.zeros((self.n_envs, 2), dtype=np.float32)
            empty_st = np.empty((self.n_envs, 0, 0), dtype=np.uint8)
            return build_match_brief_base(empty_st, self._specs, dims_wh, radii, known_map=False)
        if self._match_brief_base is None:
            self._match_brief_base = np.zeros((self.n_envs, 2, MATCH_BRIEF_DIM), dtype=np.float32)
            self._match_brief_dirty.fill(1)
        dirty_idx = np.flatnonzero(self._match_brief_dirty != 0)
        if dirty_idx.size > 0:
            st = self.get_static_tiles()
            radii = self.get_site_radii()
            dims_wh = np.asarray(
                [map_dims(resolve_map_id(self._specs[int(e)])) for e in dirty_idx],
                dtype=np.int32,
            )
            sub_specs = [self._specs[int(e)] for e in dirty_idx]
            self._match_brief_base[dirty_idx] = build_match_brief_base(
                st[dirty_idx], sub_specs, dims_wh, radii[dirty_idx], known_map=True
            )
            self._match_brief_dirty[dirty_idx] = 0
        return self._match_brief_base

    def get_rule_bits_hi(self) -> np.ndarray:
        """Return ``[n_envs, 24]`` float32 for ``rule_flags`` bits ``8..31`` (zero if blind-rule)."""
        return extract_rule_bits_hi(self._specs)

    def get_env_state(self, env_idx: int = 0, out: np.ndarray | None = None) -> np.ndarray:
        """Bit-exact snapshot of one environment's full ``TSEnv`` (20160 bytes uint8 on CPU)."""
        batch = self._ensure_open()
        if env_idx < 0 or env_idx >= self.n_envs:
            raise IndexError(f"env_idx {env_idx} out of range [0, {self.n_envs})")
        nbytes = self.env_state_bytes
        if out is None:
            out = np.empty((nbytes,), dtype=np.uint8)
        if out.dtype != np.uint8 or out.size < nbytes or not out.flags.c_contiguous:
            raise ValueError(f"out must be a contiguous uint8 array of >= {nbytes} bytes")
        rc = self._lib.ts_cuda_get_env_state(batch, int(env_idx), _u8_ptr(out), int(out.size), self._stream_ptr())
        if rc != nbytes:
            raise RuntimeError(f"ts_cuda_get_env_state failed (rc={rc})")
        return out

    def set_env_state(self, env_idx: int, state: np.ndarray | bytes, *, refresh_obs: bool = False) -> None:
        """Restore a bit-exact ``TSEnv`` snapshot into GPU slot ``env_idx`` (cross-compatible with C99)."""
        batch = self._ensure_open()
        if env_idx < 0 or env_idx >= self.n_envs:
            raise IndexError(f"env_idx {env_idx} out of range [0, {self.n_envs})")
        if isinstance(state, (bytes, bytearray, memoryview)):
            buf = np.ascontiguousarray(np.frombuffer(state, dtype=np.uint8))
        else:
            arr = np.asarray(state)
            if arr.dtype != np.uint8:
                raise ValueError(f"state must have dtype uint8, got {arr.dtype}")
            if arr.ndim != 1:
                raise ValueError(f"state must be a 1D uint8 array, got shape {arr.shape}")
            buf = np.ascontiguousarray(arr)
        nbytes = self.env_state_bytes
        if buf.size < nbytes:
            raise ValueError(f"state must hold >= {nbytes} bytes, got {buf.size}")
        rc = self._lib.ts_cuda_set_env_state(batch, int(env_idx), _u8_ptr(buf), int(buf.size), self._stream_ptr())
        if rc != nbytes:
            raise RuntimeError(f"ts_cuda_set_env_state failed (rc={rc})")
        # Sync host-side self._specs[env_idx] directly from first 64 bytes of validated TSEnv (zero D2H!)
        ctypes.memmove(ctypes.byref(self._specs[env_idx]), buf.ctypes.data, ctypes.sizeof(TSMutatorSpec))
        ctypes.memmove(ctypes.byref(self._pending_specs[env_idx]), ctypes.byref(self._specs[env_idx]), ctypes.sizeof(TSMutatorSpec))
        self._pending_dirty[env_idx] = 0
        self.dones[env_idx].fill_(1 if buf[_TSEnvRaw.done.offset] else 0)
        self._env_dims[env_idx] = float(map_dims(resolve_map_id(self._specs[env_idx]))[0])
        self._any_bfs_dirty = True
        self._any_static_tiles_dirty = True
        inv_m = np.zeros((self.n_envs,), dtype=bool)
        inv_m[env_idx] = True
        self.invalidate_static_blueprint_cache(inv_m)
        if self.include_slam_obs:
            slam = self._ensure_slam_buffers()
            self._lib.ts_cuda_reset_slam_ledger_env(
                batch,
                int(env_idx),
                ctypes.c_void_p(slam.data_ptr()),
                self._stream_ptr(),
            )
            self._obs_view.slam_obs = slam
        if refresh_obs:
            self.observe_env(env_idx)

    def reseed_env_rng(self, env_idx: int, seed: int) -> None:
        """Re-seed one environment's PRNG on GPU."""
        batch = self._ensure_open()
        if env_idx < 0 or env_idx >= self.n_envs:
            raise IndexError(f"env_idx {env_idx} out of range [0, {self.n_envs})")
        rc = self._lib.ts_cuda_reseed_env_rng(
            batch,
            int(env_idx),
            ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_reseed_env_rng")

    def configure_nav_drill(
        self,
        *,
        mask: torch.Tensor | None = None,
        ep_mode: torch.Tensor | None = None,
        target_site: torch.Tensor | None = None,
        start_x: torch.Tensor | None = None,
        start_y: torch.Tensor | None = None,
        start_aim: torch.Tensor | None = None,
        goal_x: torch.Tensor | None = None,
        goal_y: torch.Tensor | None = None,
        goal_r: torch.Tensor | None = None,
        min_fuse_ticks: int = 440,
        min_start_dist: int = 12,
        door_breach_prob: float = 0.5,
        pre_breach_prob: float = 0.0,
        curriculum: int = 0,
        reset_state: bool = True,
        recompute_bfs: bool = False,
        refresh_obs: bool = True,
        out_slots: torch.Tensor | None = None,
        out_targets: torch.Tensor | None = None,
        out_used_door: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Configure pure-nav drill episodes in-place on GPU with zero host round-trips."""
        batch = self._ensure_open()
        if not hasattr(self._lib, "ts_cuda_batch_configure_nav_drill"):
            raise RuntimeError(
                "Loaded libtactiswarm_cuda.so lacks ts_cuda_batch_configure_nav_drill; "
                "rebuild with `make -C sim cuda`"
            )

        def _ptr(t: torch.Tensor | None, expected_dtype: torch.dtype) -> ctypes.c_void_p:
            if t is None:
                return ctypes.c_void_p(0)
            if t.device != self.device or t.dtype != expected_dtype or t.numel() != self.n_envs or not t.is_contiguous():
                raise ValueError(
                    f"Expected contiguous {expected_dtype} CUDA tensor of size {self.n_envs} on {self.device}, "
                    f"got dtype={t.dtype} shape={tuple(t.shape)} device={t.device} contiguous={t.is_contiguous()}"
                )
            return ctypes.c_void_p(t.data_ptr())

        slots_t = out_slots if out_slots is not None else torch.zeros((self.n_envs,), dtype=torch.uint8, device=self.device)
        targets_t = out_targets if out_targets is not None else torch.zeros((self.n_envs,), dtype=torch.uint8, device=self.device)
        door_t = out_used_door if out_used_door is not None else torch.zeros((self.n_envs,), dtype=torch.uint8, device=self.device)

        has_goal = (goal_x is not None) and (goal_y is not None)
        need_static = bool(reset_state or has_goal)
        need_init = (not self._cache_initialized_bfs) or (
            need_static and ((not self._cache_initialized_static) or self._any_static_tiles_dirty)
        )
        eff_recompute_bfs = bool(recompute_bfs) or need_init
        obs_ptrs = (
            (
                ctypes.c_void_p(self.self_obs.data_ptr()),
                ctypes.c_void_p(self.ray_obs.data_ptr()),
                ctypes.c_void_p(self.tokens.data_ptr()),
                ctypes.c_void_p(self.token_mask.data_ptr()),
                ctypes.c_void_p(self.rule_card.data_ptr()),
                ctypes.c_void_p(self.global_state.data_ptr()),
            )
            if refresh_obs
            else (ctypes.c_void_p(0),) * 6
        )

        rc = self._lib.ts_cuda_batch_configure_nav_drill(
            batch,
            _ptr(mask, torch.uint8),
            _ptr(ep_mode, torch.uint8),
            _ptr(target_site, torch.uint8),
            _ptr(start_x, torch.float32),
            _ptr(start_y, torch.float32),
            _ptr(start_aim, torch.float32),
            _ptr(goal_x, torch.float32),
            _ptr(goal_y, torch.float32),
            _ptr(goal_r, torch.float32),
            ctypes.c_uint16(max(440, min(65535, int(min_fuse_ticks)))),
            ctypes.c_int(int(min_start_dist)),
            ctypes.c_float(float(door_breach_prob)),
            ctypes.c_float(max(0.0, min(1.0, float(pre_breach_prob)))),
            ctypes.c_uint8(int(curriculum)),
            ctypes.c_uint8(1 if reset_state else 0),
            ctypes.c_uint8(1 if eff_recompute_bfs else 0),
            _ptr(slots_t, torch.uint8),
            _ptr(targets_t, torch.uint8),
            _ptr(door_t, torch.uint8),
            *obs_ptrs,
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_batch_configure_nav_drill")

        if has_goal:
            if eff_recompute_bfs:
                self._cache_initialized_bfs = True
                self._any_bfs_dirty = False
                self._cache_initialized_static = True
                self._any_static_tiles_dirty = False
            else:
                self._any_bfs_dirty = True
                # d_static_tiles was already valid (or need_init would have forced refresh)
                # and is updated in-place as TS_STATIC_DIRTY_HAS_STATIC when valid.
                self._any_static_tiles_dirty = False
            self.invalidate_static_blueprint_cache()
        elif eff_recompute_bfs:
            self._cache_initialized_bfs = True
            self._any_bfs_dirty = False
            if need_static:
                self._cache_initialized_static = True
                self._any_static_tiles_dirty = False

        if refresh_obs and self.include_nav_obs and not self._defer_nav_obs:
            self._obs_view.nav_obs = self.compute_nav_obs()
        if refresh_obs and self.include_slam_obs:
            slam = self._ensure_slam_buffers()
            assert self._slam_ones is not None
            if mask is None:
                self._lib.ts_cuda_batch_update_slam_ledger(
                    batch,
                    ctypes.c_void_p(self._slam_ones.data_ptr()),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(slam.data_ptr()),
                    self._stream_ptr(),
                )
            else:
                m_ptr = ctypes.c_void_p(mask.data_ptr())
                self._lib.ts_cuda_batch_update_slam_ledger(
                    batch,
                    m_ptr,
                    m_ptr,
                    ctypes.c_void_p(slam.data_ptr()),
                    self._stream_ptr(),
                )
            self._obs_view.slam_obs = slam
        return slots_t, targets_t, door_t

    def prepare_retake_state(self, env_idx: int, seed: int) -> None:
        """Prepare a restored post-plant snapshot for a fresh retake episode on GPU."""
        batch = self._ensure_open()
        if env_idx < 0 or env_idx >= self.n_envs:
            raise IndexError(f"env_idx {env_idx} out of range [0, {self.n_envs})")
        rc = self._lib.ts_cuda_prepare_retake_state(
            batch,
            int(env_idx),
            ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_prepare_retake_state")
        if self.include_slam_obs:
            slam = self._ensure_slam_buffers()
            self._lib.ts_cuda_reset_slam_ledger_env(
                batch,
                int(env_idx),
                ctypes.c_void_p(slam.data_ptr()),
                self._stream_ptr(),
            )
            self._obs_view.slam_obs = slam

    def get_stats(self, env_idx: int = 0) -> TSEpisodeStats:
        """Copy episode telemetry struct for env_idx from GPU."""
        batch = self._ensure_open()
        if env_idx < 0 or env_idx >= self.n_envs:
            raise IndexError(f"env_idx {env_idx} out of range [0, {self.n_envs})")
        stats = TSEpisodeStats()
        rc = self._lib.ts_cuda_get_stats(batch, int(env_idx), ctypes.byref(stats), self._stream_ptr())
        _check_rc(rc, "ts_cuda_get_stats")
        return stats

    def get_stats_batch(self, env_idxs: Sequence[int] | np.ndarray) -> list[TSEpisodeStats]:
        """Gather episode stats for a list of done env indices in ONE GPU kernel + ONE D2H sync."""
        batch = self._ensure_open()
        idx_arr = np.ascontiguousarray(env_idxs, dtype=np.int32).reshape(-1)
        count = int(idx_arr.size)
        if count == 0:
            return []
        rc = self._lib.ts_cuda_get_stats_batch(
            batch,
            _i32_ptr(idx_arr),
            ctypes.c_int(count),
            self._stats_staging,
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_get_stats_batch")
        out: list[TSEpisodeStats] = []
        for k in range(count):
            st = TSEpisodeStats()
            ctypes.memmove(ctypes.byref(st), ctypes.byref(self._stats_staging[k]), ctypes.sizeof(TSEpisodeStats))
            out.append(st)
        return out

    def get_map_tiles(self, env_idx: int = 0) -> np.ndarray:
        """Copy (MAP_H, MAP_W) uint8 tile map for env_idx from GPU."""
        batch = self._ensure_open()
        if env_idx < 0 or env_idx >= self.n_envs:
            raise IndexError(f"env_idx {env_idx} out of range [0, {self.n_envs})")
        tiles = np.empty((MAP_H, MAP_W), dtype=np.uint8)
        rc = self._lib.ts_cuda_get_map_tiles(batch, int(env_idx), _u8_ptr(tiles), self._stream_ptr())
        _check_rc(rc, "ts_cuda_get_map_tiles")
        return tiles

    def get_logical_map_tiles(self, env_idx: int = 0) -> np.ndarray:
        """Return active logical ``(map_h, map_w)`` uint8 tile map cropped from ``(MAP_H, MAP_W)``."""
        tiles = self.get_map_tiles(env_idx)
        w, h = map_dims(resolve_map_id(self._specs[env_idx]))
        return np.ascontiguousarray(tiles[:h, :w])

    def get_events(self) -> tuple[np.ndarray, np.ndarray]:
        """Copy this tick's privileged CTDE events ``(events [N, MAX_EVENTS], counts [N])`` from GPU."""
        batch = self._ensure_open()
        rc = self._lib.ts_cuda_batch_get_events(
            batch,
            ctypes.c_void_p(self.events.ctypes.data),
            _u8_ptr(self.event_counts),
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_batch_get_events")
        return self.events, self.event_counts

    def get_comms_events(self) -> tuple[np.ndarray, np.ndarray]:
        """Copy this tick's K4/K5 comms events ``(events [N, MAX_COMMS_EVENTS], counts [N])`` from GPU."""
        batch = self._ensure_open()
        rc = self._lib.ts_cuda_batch_get_comms_events(
            batch,
            ctypes.c_void_p(self.comms_events.ctypes.data),
            _u8_ptr(self.comms_event_counts),
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_batch_get_comms_events")
        return self.comms_events, self.comms_event_counts

    def get_comms_stats(self) -> list[TSCommsStats]:
        """Copy per-env cumulative ``TSCommsStats`` from GPU."""
        batch = self._ensure_open()
        arr = (TSCommsStats * self.n_envs)()
        rc = self._lib.ts_cuda_batch_get_comms_stats(batch, arr, self._stream_ptr())
        _check_rc(rc, "ts_cuda_batch_get_comms_stats")
        return [arr[i] for i in range(self.n_envs)]

    def set_human_caller_seat(
        self, env_idx: int, agent_idx: int, is_human: bool = True, opt_in_caller: bool = False
    ) -> None:
        """Configure human seat & caller opt-in on ``env_idx`` on GPU (RFC §6.5)."""
        batch = self._ensure_open()
        rc = self._lib.ts_cuda_set_human_caller_seat(
            batch,
            int(env_idx),
            int(agent_idx),
            ctypes.c_uint8(1 if is_human else 0),
            ctypes.c_uint8(1 if opt_in_caller else 0),
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_set_human_caller_seat")

    def get_agent_posture(self, out: np.ndarray | None = None) -> np.ndarray:
        """Copy per-agent posture flags ``[n_envs, MAX_AGENTS]`` uint8 from GPU.

        Bit layout matches ``TSRenderSnapshot.acrouched``:
        bit0=crouched or prone, bit1=lean_left, bit2=lean_right, bit3=prone,
        bit4=dropping prone or getting up, bit5=prone firing muzzle-flash reveal,
        bit6=stationary non-firing prone distance concealment;
        0 for dead/inactive slots.
        """
        batch = self._ensure_open()
        if out is None:
            out = np.empty((self.n_envs, MAX_AGENTS), dtype=np.uint8)
        elif (
            not isinstance(out, np.ndarray)
            or out.shape != (self.n_envs, MAX_AGENTS)
            or out.dtype != np.uint8
            or not out.flags.c_contiguous
        ):
            raise ValueError(
                f"out must be a C-contiguous uint8 numpy array with shape ({self.n_envs}, {MAX_AGENTS}), "
                f"got type={type(out).__name__}, shape={getattr(out, 'shape', None)}, "
                f"dtype={getattr(out, 'dtype', None)}"
            )
        rc = self._lib.ts_cuda_batch_get_agent_posture(
            batch,
            _u8_ptr(out),
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_batch_get_agent_posture")
        return out

    def get_auto_posture_flags(self, out: torch.Tensor | None = None) -> torch.Tensor:
        """Populate read-only AutoPosture state flags ``[n_envs, MAX_AGENTS]`` uint8 on GPU (zero host sync).

        Bit layout: bit0=``in_cover``, bit1=``TS_DYN_TEMP_POSTURE_BIT``, bit2=``evade_ticks > 0``;
        0 for dead/inactive slots.
        """
        batch = self._ensure_open()
        if out is None:
            if self._auto_posture_flags is None:
                self._auto_posture_flags = torch.zeros(
                    (self.n_envs, MAX_AGENTS), dtype=torch.uint8, device=self.device
                )
            out = self._auto_posture_flags
        elif (
            not isinstance(out, torch.Tensor)
            or out.device != self.device
            or out.dtype != torch.uint8
            or tuple(out.shape) != (self.n_envs, MAX_AGENTS)
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"out must be a contiguous uint8 CUDA tensor on {self.device} with shape "
                f"({self.n_envs}, {MAX_AGENTS}), got device={getattr(out, 'device', None)}, "
                f"dtype={getattr(out, 'dtype', None)}, shape={getattr(out, 'shape', None)}"
            )
        rc = self._lib.ts_cuda_batch_get_auto_posture_flags(
            batch,
            ctypes.c_void_p(out.data_ptr()),
            self._stream_ptr(),
        )
        _check_rc(rc, "ts_cuda_batch_get_auto_posture_flags")
        return out

    def close(self) -> None:
        if self._batch is not None:
            self._lib.ts_cuda_batch_destroy(ctypes.c_void_p(self._batch))
            self._batch = None

    def __enter__(self) -> TactiSwarmCudaVecEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
