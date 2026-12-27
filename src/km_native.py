"""ctypes bindings for KM-1/KM-2 CPU inference kernels (``sim/tactiswarm_km.c``).

Float32 (~1e-8..3e-6 parity) fused replacement for CPU inference (eval mode, ``not grad``,
``not torch.compiler.is_compiling()``, no hooks) over ``KnownMapBlueprintEncoder.read_actor``,
``MatchBriefMLP.forward``, ``build_team_dynamic_overlay_grid``, and
``TeamMapPlanner.{plan_team,read_actor}``. Falls back cleanly to PyTorch when disabled
(``TACTISWARM_KM_NATIVE=0``), on CUDA, under autograd/hooks/``fixed4m`` dynamic planning,
for non-uniform per-agent ``env_dims``, or if ``libtactiswarm.so`` lacks ``ts_km_forward_1team``.
"""

from __future__ import annotations

import ctypes
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sim.contract import (
    EVADE_SHIELD_RUSH,
    EVADE_VAULT,
    MAP_W,
    OBS_POS_SCALE,
    SO_EVADE_KIND,
    SO_EVADE_TICKS,
    SO_POSTURE,
    SO_SUPPRESSION,
)

_LIB_PATH = Path(__file__).resolve().parent.parent / "sim" / "libtactiswarm.so"
_BP_C = 16
_BP_G = 16
_DYN_C = 5
_STENCIL_N = 25
_READ_PTS = 27
_READ_IN = (_READ_PTS + 1) * _BP_C
_HIDDEN = 32
_BRIEF_DIM = 12
_GN_GROUPS = 4
_LAYOUT = (_BP_C, _BP_G, _DYN_C, _STENCIL_N, _READ_PTS, _HIDDEN, _BRIEF_DIM, _GN_GROUPS)

_DMH_DIRS = 8
_DMH_IN_DIM = 11
_DMH_MAX_CTX = 64
_DMH_MAX_HID = 64
_DMH_MOVE_DIRS = 9
_DMH_NAV_MIN = 26
_DMH_LAYOUT = (
    _DMH_DIRS,
    _DMH_IN_DIM,
    _DMH_MAX_CTX,
    _DMH_MAX_HID,
    _DMH_MOVE_DIRS,
    int(SO_SUPPRESSION),
    int(SO_EVADE_TICKS),
    int(SO_POSTURE),
    int(SO_EVADE_KIND),
    int(EVADE_SHIELD_RUSH),
    int(EVADE_VAULT),
)
_DMH_LEFT_EXP = torch.tensor([7, 0, 1, 2, 3, 4, 5, 6], dtype=torch.int64)
_DMH_RIGHT_EXP = torch.tensor([1, 2, 3, 4, 5, 6, 7, 0], dtype=torch.int64)
_DMH_FWD_EXP = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float32)
_DMH_NAV_OFFS_EXP = torch.arange(_DMH_DIRS, dtype=torch.float32)

_PF = ctypes.POINTER(ctypes.c_float)
_PU = ctypes.POINTER(ctypes.c_uint8)
_VP = ctypes.c_void_p
_CI = ctypes.c_int
_CF = ctypes.c_float
_NULL_V = 0
_NULL_F = ctypes.cast(None, _PF)
_NULL_U = ctypes.cast(None, _PU)

_bound: ctypes.CDLL | None = None
_dmh_bound = False
_load_failed = False
LIB: ctypes.CDLL | None = None


def _load() -> ctypes.CDLL | None:
    global _bound, _dmh_bound, _load_failed
    if _bound is not None or _load_failed:
        return _bound
    try:
        lib = ctypes.CDLL(str(_LIB_PATH))
        fn_layout = lib.ts_km_layout
        fn_layout.argtypes = [ctypes.POINTER(ctypes.c_int32), _CI]
        fn_layout.restype = _CI
        buf = (ctypes.c_int32 * len(_LAYOUT))()
        n = int(fn_layout(buf, len(_LAYOUT)))
        got = tuple(int(buf[i]) for i in range(max(0, min(n, len(_LAYOUT)))))
        if n != len(_LAYOUT) or got != _LAYOUT:
            raise ValueError(f"ts_km_layout {got} (n={n}) != {_LAYOUT}")
        fn = lib.ts_km_forward_1team
        fn.argtypes = [
            _CI, _CI, _CI, _CI, _CI,
            _VP, _VP,
            _VP, _VP, _VP,
            _VP, _CI,
            _VP, _CI, _CI,
            _VP, _VP,
            _CF, _CF, _CF, _CI,
            _CI, _VP, _VP, _VP, _VP,
            _CI, _VP, _VP, _VP, _VP,
            _CI, _VP, _VP, _VP, _VP, _VP, _VP, _VP, _VP, _VP, _VP, _VP, _VP, _VP, _VP, _VP,
            _VP,
        ]
        fn.restype = _CI
    except (OSError, AttributeError, ValueError) as exc:
        _load_failed = True
        warnings.warn(
            f"KM native kernels unavailable ({exc}); using PyTorch path. "
            f"Rebuild with `make -C {_LIB_PATH.parent}`.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    _dmh_bound = False
    try:
        fn_dmh_layout = lib.ts_dmh_layout
        fn_dmh_layout.argtypes = [ctypes.POINTER(ctypes.c_int32), _CI]
        fn_dmh_layout.restype = _CI
        dbuf = (ctypes.c_int32 * len(_DMH_LAYOUT))()
        dn = int(fn_dmh_layout(dbuf, len(_DMH_LAYOUT)))
        dgot = tuple(int(dbuf[i]) for i in range(max(0, min(dn, len(_DMH_LAYOUT)))))
        if dn != len(_DMH_LAYOUT) or dgot != _DMH_LAYOUT:
            raise ValueError(f"ts_dmh_layout {dgot} (n={dn}) != {_DMH_LAYOUT}")
        fn_dmh = lib.ts_dmh_forward
        fn_dmh.argtypes = [
            _CI, _CI, _CI, _CI,
            _VP,
            _VP, _CI,
            _VP, _CI,
            _VP, _CI,
            _VP, _VP,
            _VP,
            _VP, _VP,
            _VP,
            _VP, _VP,
            _VP,
        ]
        fn_dmh.restype = _CI
        fn_acm = lib.ts_acm_prep_cpu
        fn_acm.argtypes = [
            _CI, _CI,
            _VP,
            _VP, _VP, _CI,
            _CI, _CI,
            _VP, _VP,
            _VP, _CI,
            _VP, _CI,
            _VP,
            _VP,
        ]
        fn_acm.restype = _CI
        fn_mv = lib.ts_dmh_add_and_mask_cpu
        fn_mv.argtypes = [
            _CI, _CI,
            _VP,
            _CI, _CI, _CI,
            _VP, _VP,
            _VP,
            _VP, _VP,
            _VP,
            _VP, _VP,
            _VP, _CI,
            _VP, _CI,
            _VP, _CI,
            _CI,
            _VP,
            _VP, _CI,
            _VP, _CI, _CI,
            _CF,
            _VP,
        ]
        fn_mv.restype = _CI
        _dmh_bound = True
    except (AttributeError, ValueError) as exc:
        _dmh_bound = False
        warnings.warn(
            f"DMH/ACM native kernels unavailable ({exc}); using PyTorch/NumPy path. "
            f"Rebuild with `make -C {_LIB_PATH.parent}`.",
            RuntimeWarning,
            stacklevel=2,
        )
    _bound = lib
    return lib


def available() -> bool:
    """Whether the native KM kernels can be loaded without toggling active state."""
    return _load() is not None


def set_enabled(enabled: bool) -> bool:
    """Enable (True) or disable (False) the native KM CPU kernels at runtime."""
    global LIB
    LIB = _load() if enabled else None
    return LIB is not None


def enabled() -> bool:
    return LIB is not None


set_enabled(os.environ.get("TACTISWARM_KM_NATIVE", "1").strip().lower() not in ("0", "false", "no", "off"))


def _has_hooks(*mods: Any) -> bool:
    nn_mod = torch.nn.modules.module
    if (
        nn_mod._global_forward_hooks
        or nn_mod._global_forward_pre_hooks
        or nn_mod._global_backward_hooks
        or nn_mod._global_backward_pre_hooks
    ):
        return True
    for m in mods:
        if m is None:
            continue
        if (
            m._forward_hooks
            or m._forward_pre_hooks
            or m._backward_hooks
            or m._backward_pre_hooks
        ):
            return True
    return False


def _read_net_ok(net: Any, in_dim: int, d_model: int) -> bool:
    if type(net) is not torch.nn.Sequential or len(net) != 4:
        return False
    l0, ln, act, l3 = net[0], net[1], net[2], net[3]
    if (
        type(l0) is not torch.nn.Linear
        or type(ln) is not torch.nn.LayerNorm
        or type(act) is not torch.nn.SiLU
        or type(l3) is not torch.nn.Linear
    ):
        return False
    if l0.bias is not None or l3.bias is not None:
        return False
    if ln.eps != 1e-5 or ln.weight is None or ln.bias is None or tuple(ln.normalized_shape) != (_HIDDEN,):
        return False
    if (
        l0.weight.device.type != "cpu"
        or l0.weight.dtype != torch.float32
        or ln.weight.device.type != "cpu"
        or ln.weight.dtype != torch.float32
        or ln.bias.device.type != "cpu"
        or ln.bias.dtype != torch.float32
        or l3.weight.device.type != "cpu"
        or l3.weight.dtype != torch.float32
    ):
        return False
    return tuple(l0.weight.shape) == (_HIDDEN, in_dim) and tuple(l3.weight.shape) == (d_model, _HIDDEN)


def _stencil_bufs_ok(mod: Any) -> bool:
    for name in ("_fwd_o", "_lat_o"):
        buf = getattr(mod, name, None)
        if (
            not isinstance(buf, torch.Tensor)
            or buf.device.type != "cpu"
            or buf.dtype != torch.float32
            or buf.numel() != _STENCIL_N
            or not buf.is_contiguous()
        ):
            return False
    return True


def _smap_ok(smap: Any, d_model: int) -> bool:
    if (
        int(getattr(smap, "bp_channels", -1)) != _BP_C
        or int(getattr(smap, "bp_grid", -1)) != _BP_G
        or int(getattr(smap, "d_model", -1)) != d_model
        or not _stencil_bufs_ok(smap)
    ):
        return False
    net = getattr(smap, "read_net", None)
    if not _read_net_ok(net, _READ_IN, d_model):
        return False
    return not _has_hooks(smap, net, net[0], net[1], net[2], net[3])


def _mb_ok(mb_m: Any, d_model: int) -> bool:
    if int(getattr(mb_m, "brief_dim", -1)) != _BRIEF_DIM or int(getattr(mb_m, "d_model", -1)) != d_model:
        return False
    net = getattr(mb_m, "net", None)
    if not _read_net_ok(net, _BRIEF_DIM, d_model):
        return False
    return not _has_hooks(mb_m, net, net[0], net[1], net[2], net[3])


def _dmp_ok(dmp: Any, d_model: int, need_plan_conv: bool) -> bool:
    if (
        int(getattr(dmp, "bp_channels", -1)) != _BP_C
        or int(getattr(dmp, "bp_grid", -1)) != _BP_G
        or int(getattr(dmp, "dyn_channels", -1)) != _DYN_C
        or int(getattr(dmp, "d_model", -1)) != d_model
        or not _stencil_bufs_ok(dmp)
    ):
        return False
    net = getattr(dmp, "read_net", None)
    if not _read_net_ok(net, _READ_IN, d_model):
        return False
    if _has_hooks(dmp, net, net[0], net[1], net[2], net[3]):
        return False
    if not need_plan_conv:
        return True
    if str(getattr(dmp, "pool_mode", "adaptive")) == "fixed4m":
        return False
    mods = (dmp.fuse, dmp.gn_fuse, dmp.dw1, dmp.pw1, dmp.gn1, dmp.dw2, dmp.pw2, dmp.gn2)
    if _has_hooks(*mods):
        return False
    conv_specs = (
        (dmp.fuse, (_BP_C, _BP_C + _DYN_C, 1, 1), (1, 1), (0, 0), (1, 1), 1),
        (dmp.dw1, (_BP_C, 1, 3, 3), (3, 3), (1, 1), (1, 1), _BP_C),
        (dmp.pw1, (_BP_C, _BP_C, 1, 1), (1, 1), (0, 0), (1, 1), 1),
        (dmp.dw2, (_BP_C, 1, 3, 3), (3, 3), (1, 1), (1, 1), _BP_C),
        (dmp.pw2, (_BP_C, _BP_C, 1, 1), (1, 1), (0, 0), (1, 1), 1),
    )
    for cv, exp_shape, exp_k, exp_p, exp_d, exp_g in conv_specs:
        if (
            type(cv) is not torch.nn.Conv2d
            or cv.bias is not None
            or cv.weight.device.type != "cpu"
            or cv.weight.dtype != torch.float32
            or tuple(cv.weight.shape) != exp_shape
            or tuple(cv.kernel_size) != exp_k
            or tuple(cv.stride) != (1, 1)
            or tuple(cv.padding) != exp_p
            or tuple(cv.dilation) != exp_d
            or int(cv.groups) != exp_g
            or str(cv.padding_mode) != "zeros"
        ):
            return False
    for gn in (dmp.gn_fuse, dmp.gn1, dmp.gn2):
        if (
            type(gn) is not torch.nn.GroupNorm
            or int(gn.num_groups) != _GN_GROUPS
            or int(gn.num_channels) != _BP_C
            or gn.eps != 1e-5
            or gn.weight is None
            or gn.bias is None
            or tuple(gn.weight.shape) != (_BP_C,)
            or tuple(gn.bias.shape) != (_BP_C,)
            or gn.weight.device.type != "cpu"
            or gn.weight.dtype != torch.float32
            or gn.bias.device.type != "cpu"
            or gn.bias.dtype != torch.float32
        ):
            return False
    return True


_MAP_W_F = float(MAP_W)
_POS_SCALE_F = float(OBS_POS_SCALE)


def _get_km_plan(
    agent: Any,
    smap: Any,
    mb_m: Any,
    dmp: Any,
    d_model: int,
    has_s: bool,
    has_m_in: bool,
    has_d: bool,
    has_d_run: bool,
) -> tuple[Any, ...] | None:
    """Return version- and hook-checked cached parameter data pointers for KM modules."""
    nn_mod = torch.nn.modules.module
    if (
        nn_mod._global_forward_hooks
        or nn_mod._global_forward_pre_hooks
        or nn_mod._global_backward_hooks
        or nn_mod._global_backward_pre_hooks
    ):
        return None
    smap_pm = str(getattr(smap, "pool_mode", "adaptive")) if has_s else None
    dmp_pm = str(getattr(dmp, "pool_mode", "adaptive")) if has_d else None
    key = (smap, mb_m, dmp, d_model, has_s, has_m_in, has_d, has_d_run, smap_pm, dmp_pm)
    d = agent.__dict__
    cached = d.get("_km_cpu_plan")
    if cached is not None and cached[0] == key:
        _, hook_mods, child_checks, eps_checks, p_checks, ptrs = cached
        ok = True
        for m in hook_mods:
            if m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks:
                return None
        for parent, slot, child in child_checks:
            if parent._modules.get(slot) is not child:
                ok = False
                break
        if ok:
            for norm_mod, exp_eps in eps_checks:
                if norm_mod.eps != exp_eps:
                    ok = False
                    break
        if ok:
            for owner, attr, is_buf, t, ver, ptr in p_checks:
                cur = owner._buffers.get(attr) if is_buf else owner._parameters.get(attr)
                if cur is not t or t._version != ver or t.data_ptr() != ptr:
                    ok = False
                    break
        if ok:
            return ptrs

    if has_s and not _smap_ok(smap, d_model):
        return None
    if has_m_in and not _mb_ok(mb_m, d_model):
        return None
    if has_d and not _dmp_ok(dmp, d_model, need_plan_conv=has_d_run):
        return None
    if has_s and has_d:
        if not (torch.equal(smap._fwd_o, dmp._fwd_o) and torch.equal(smap._lat_o, dmp._lat_o)):
            return None

    hook_mods_l: list[Any] = []
    child_checks_l: list[tuple[Any, str, Any]] = []
    eps_checks_l: list[tuple[Any, float]] = []
    p_checks_l: list[tuple[Any, str, bool, torch.Tensor, int, int]] = []

    can_cache = True

    def _track_param(owner: Any, attr: str, is_buf: bool = False) -> int:
        nonlocal can_cache
        t = owner._buffers[attr] if is_buf else owner._parameters[attr]
        ptr = int(t.data_ptr())
        if t.is_inference():
            can_cache = False
        else:
            p_checks_l.append((owner, attr, is_buf, t, int(t._version), ptr))
        return ptr

    def _track_seq(parent: Any, seq_attr: str, seq: Any) -> None:
        child_checks_l.append((parent, seq_attr, seq))
        for idx_s in range(4):
            child_checks_l.append((seq, str(idx_s), seq[idx_s]))
        hook_mods_l.extend((parent, seq, seq[0], seq[1], seq[2], seq[3]))
        eps_checks_l.append((seq[1], 1e-5))

    if has_s:
        _track_seq(smap, "read_net", smap.read_net)
    if has_m_in:
        _track_seq(mb_m, "net", mb_m.net)
    if has_d:
        _track_seq(dmp, "read_net", dmp.read_net)
        if has_d_run:
            for c_attr in ("fuse", "gn_fuse", "dw1", "pw1", "gn1", "dw2", "pw2", "gn2"):
                c_mod = getattr(dmp, c_attr)
                child_checks_l.append((dmp, c_attr, c_mod))
                hook_mods_l.append(c_mod)
            eps_checks_l.extend(((dmp.gn_fuse, 1e-5), (dmp.gn1, 1e-5), (dmp.gn2, 1e-5)))

    # Ensure parameter tensors are contiguous (non-contiguous weights fall back cleanly).
    ref_mod = smap if has_s else dmp
    all_w: list[torch.Tensor] = []
    if ref_mod is not None:
        all_w.extend((ref_mod._fwd_o, ref_mod._lat_o))
    if has_s:
        all_w.extend((smap.read_net[0].weight, smap.read_net[1].weight, smap.read_net[1].bias, smap.read_net[3].weight))
    if has_m_in:
        all_w.extend((mb_m.net[0].weight, mb_m.net[1].weight, mb_m.net[1].bias, mb_m.net[3].weight))
    if has_d_run:
        all_w.extend((
            dmp.fuse.weight, dmp.gn_fuse.weight, dmp.gn_fuse.bias,
            dmp.dw1.weight, dmp.pw1.weight, dmp.gn1.weight, dmp.gn1.bias,
            dmp.dw2.weight, dmp.pw2.weight, dmp.gn2.weight, dmp.gn2.bias,
        ))
    if has_d:
        all_w.extend((dmp.read_net[0].weight, dmp.read_net[1].weight, dmp.read_net[1].bias, dmp.read_net[3].weight))
    for w_t in all_w:
        if not w_t.is_contiguous():
            return None

    fwd_ptr = _track_param(ref_mod, "_fwd_o", True) if ref_mod is not None else _NULL_V
    lat_ptr = _track_param(ref_mod, "_lat_o", True) if ref_mod is not None else _NULL_V
    if has_s and has_d:
        _track_param(dmp, "_fwd_o", True)
        _track_param(dmp, "_lat_o", True)

    sw0 = _track_param(smap.read_net[0], "weight") if has_s else _NULL_V
    slw = _track_param(smap.read_net[1], "weight") if has_s else _NULL_V
    slb = _track_param(smap.read_net[1], "bias") if has_s else _NULL_V
    sw3 = _track_param(smap.read_net[3], "weight") if has_s else _NULL_V

    mw0 = _track_param(mb_m.net[0], "weight") if has_m_in else _NULL_V
    mlw = _track_param(mb_m.net[1], "weight") if has_m_in else _NULL_V
    mlb = _track_param(mb_m.net[1], "bias") if has_m_in else _NULL_V
    mw3 = _track_param(mb_m.net[3], "weight") if has_m_in else _NULL_V

    fw = _track_param(dmp.fuse, "weight") if has_d_run else _NULL_V
    fgw = _track_param(dmp.gn_fuse, "weight") if has_d_run else _NULL_V
    fgb = _track_param(dmp.gn_fuse, "bias") if has_d_run else _NULL_V
    dw1 = _track_param(dmp.dw1, "weight") if has_d_run else _NULL_V
    pw1 = _track_param(dmp.pw1, "weight") if has_d_run else _NULL_V
    g1w = _track_param(dmp.gn1, "weight") if has_d_run else _NULL_V
    g1b = _track_param(dmp.gn1, "bias") if has_d_run else _NULL_V
    dw2 = _track_param(dmp.dw2, "weight") if has_d_run else _NULL_V
    pw2 = _track_param(dmp.pw2, "weight") if has_d_run else _NULL_V
    g2w = _track_param(dmp.gn2, "weight") if has_d_run else _NULL_V
    g2b = _track_param(dmp.gn2, "bias") if has_d_run else _NULL_V
    dw0 = _track_param(dmp.read_net[0], "weight") if has_d else _NULL_V
    dlw = _track_param(dmp.read_net[1], "weight") if has_d else _NULL_V
    dlb = _track_param(dmp.read_net[1], "bias") if has_d else _NULL_V
    dw3 = _track_param(dmp.read_net[3], "weight") if has_d else _NULL_V

    smap_fixed = has_s and str(getattr(smap, "pool_mode", "adaptive")) == "fixed4m"
    dmp_fixed = has_d and str(getattr(dmp, "pool_mode", "adaptive")) == "fixed4m"
    ptrs_t = (
        fwd_ptr, lat_ptr,
        sw0, slw, slb, sw3,
        mw0, mlw, mlb, mw3,
        fw, fgw, fgb, dw1, pw1, g1w, g1b, dw2, pw2, g2w, g2b, dw0, dlw, dlb, dw3,
        smap_fixed, dmp_fixed,
    )
    if can_cache:
        d["_km_cpu_plan"] = (
            key,
            tuple(hook_mods_l),
            tuple(child_checks_l),
            tuple(eps_checks_l),
            tuple(p_checks_l),
            ptrs_t,
        )
    else:
        d.pop("_km_cpu_plan", None)
    return ptrs_t


def _team_dim_m(
    env_dims: torch.Tensor | np.ndarray | float | int | None,
    bsz: int,
    n_t: int,
    ts: int,
) -> list[float] | None:
    if env_dims is None:
        return [_POS_SCALE_F] * n_t
    if isinstance(env_dims, bool):
        return None
    if isinstance(env_dims, (int, float, np.floating, np.integer)):
        v = float(env_dims)
        if not np.isfinite(v) or v <= 0.0:
            v = _POS_SCALE_F
        if v > _MAP_W_F:
            return None
        return [max(1.0, v)] * n_t
    if isinstance(env_dims, torch.Tensor):
        if env_dims.device.type != "cpu":
            return None
        t_f = env_dims.detach().to(torch.float32)
        if t_f.ndim == 0:
            v = float(t_f.item())
            if not np.isfinite(v) or v <= 0.0:
                v = _POS_SCALE_F
            if v > _MAP_W_F:
                return None
            return [max(1.0, v)] * n_t
        arr = t_f.numpy().reshape(-1)
    elif isinstance(env_dims, np.ndarray):
        if env_dims.ndim == 0:
            v = float(env_dims.item())
            if not np.isfinite(v) or v <= 0.0:
                v = _POS_SCALE_F
            if v > _MAP_W_F:
                return None
            return [max(1.0, v)] * n_t
        arr = env_dims.astype(np.float32, copy=False).reshape(-1)
    else:
        return None
    if arr.size != bsz:
        return None
    out: list[float] = []
    for e in range(n_t):
        sl = arr[e * ts : (e + 1) * ts]
        bad = ~(np.isfinite(sl) & (sl > np.float32(0.0)))
        sl_norm = np.where(bad, np.float32(_POS_SCALE_F), sl)
        v0 = float(sl_norm[0])
        if v0 > _MAP_W_F or not np.all(sl_norm == np.float32(v0)):
            return None
        out.append(max(1.0, v0))
    return out


def forward_batched(
    agent: Any,
    self_obs: torch.Tensor,
    *,
    static_blueprint: torch.Tensor | None = None,
    dynamic_map_plan: torch.Tensor | None = None,
    match_brief: torch.Tensor | None = None,
    match_brief_base: torch.Tensor | None = None,
    tokens: torch.Tensor | None = None,
    token_mask: torch.Tensor | None = None,
    rule_card: torch.Tensor | None = None,
    env_dims: torch.Tensor | np.ndarray | float | int | None = None,
    team_size: int | None = None,
) -> torch.Tensor | None:
    """Return fused ``(B, d_model)`` CPU float32 KM-1/KM-2 residual, or ``None`` to use PyTorch."""
    lib = LIB
    if (
        lib is None
        or agent.__dict__.get("training", True)
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cpu")
        or self_obs.ndim != 2
        or self_obs.device.type != "cpu"
        or self_obs.dtype != torch.float32
    ):
        return None

    bsz = int(self_obs.shape[0])
    d_model = int(agent.d_model)
    if bsz <= 0 or d_model <= 0:
        return None

    d = agent.__dict__
    mods = agent._modules
    smap = mods.get("static_map_encoder") if d.get("use_static_map_obs", False) else None
    mb_m = mods.get("match_brief_mlp") if d.get("use_match_brief", False) else None
    dmp = mods.get("dynamic_map_planner") if d.get("use_dynamic_map_planner", False) else None

    has_s = smap is not None and static_blueprint is not None
    has_m_in = mb_m is not None and (match_brief is not None or match_brief_base is not None)
    has_d_pre = dmp is not None and dynamic_map_plan is not None
    has_d_run = (
        dmp is not None
        and dynamic_map_plan is None
        and static_blueprint is not None
        and tokens is not None
        and token_mask is not None
    )
    has_d = has_d_pre or has_d_run
    if not (has_s or has_m_in or has_d):
        return None
    # Never return a partial KM residual (e.g. match-brief-only) when DMP is enabled
    # so actor_logits' fail-closed DMP guard cannot be bypassed in C99 eval mode.
    if dmp is not None and not has_d:
        return None

    if has_s and (static_blueprint.device.type != "cpu" or static_blueprint.dtype != torch.float32):
        return None
    if has_d_pre and (dynamic_map_plan.device.type != "cpu" or dynamic_map_plan.dtype != torch.float32):
        return None
    if has_d_run and (
        tokens.device.type != "cpu"
        or tokens.dtype != torch.float32
        or tokens.ndim != 3
        or token_mask.device.type != "cpu"
        or token_mask.ndim != 2
        or int(tokens.shape[0]) != bsz
        or int(token_mask.shape[0]) != bsz
        or int(token_mask.shape[1]) != int(tokens.shape[1])
    ):
        return None
    if rule_card is not None and (rule_card.device.type != "cpu" or rule_card.dtype != torch.float32):
        return None

    mb_t = match_brief if match_brief is not None else match_brief_base
    mb_is_ego = int(match_brief is not None)
    if has_m_in:
        if (
            mb_t is None
            or mb_t.device.type != "cpu"
            or mb_t.dtype != torch.float32
            or mb_t.ndim != 2
            or int(mb_t.shape[1]) != _BRIEF_DIM
            or int(mb_t.shape[0]) not in ((1, bsz) if mb_is_ego else (bsz,))
        ):
            return None

    ptrs = _get_km_plan(agent, smap, mb_m, dmp, d_model, has_s, has_m_in, has_d, has_d_run)
    if ptrs is None:
        return None
    (
        fwd_ptr, lat_ptr,
        sw0, slw, slb, sw3,
        mw0, mlw, mlb, mw3,
        fw, fgw, fgb, dw1, pw1, g1w, g1b, dw2, pw2, g2w, g2b, dw0, dlw, dlb, dw3,
        smap_fixed, dmp_fixed,
    ) = ptrs

    ts_i = int(team_size) if (team_size is not None and int(team_size) >= 1) else 0
    if ts_i > 0 and bsz % ts_i == 0:
        n_t = bsz // ts_i
        ts = ts_i
    else:
        n_t = bsz
        ts = 1

    bp_shape_ok = False
    if static_blueprint is not None:
        if (
            static_blueprint.ndim == 4
            and tuple(static_blueprint.shape[1:]) == (_BP_C, _BP_G, _BP_G)
            and int(static_blueprint.shape[0]) == bsz
        ):
            bp_shape_ok = True
        elif bsz == 1 and static_blueprint.ndim == 3 and tuple(static_blueprint.shape) == (_BP_C, _BP_G, _BP_G):
            bp_shape_ok = True
        if not bp_shape_ok:
            return None
    if dynamic_map_plan is not None:
        if not (
            dynamic_map_plan.ndim == 4
            and tuple(dynamic_map_plan.shape[1:]) == (_BP_C, _BP_G, _BP_G)
            and int(dynamic_map_plan.shape[0]) == bsz
        ) and not (
            bsz == 1
            and dynamic_map_plan.ndim == 3
            and tuple(dynamic_map_plan.shape) == (_BP_C, _BP_G, _BP_G)
        ):
            return None

    dim_ms = _team_dim_m(env_dims, bsz, n_t, ts)
    if dim_ms is None:
        return None
    if has_s and int(self_obs.shape[1]) < 6:
        return None
    if has_d and int(self_obs.shape[1]) < 6:
        return None
    if has_m_in and not mb_is_ego and int(self_obs.shape[1]) < 2:
        return None

    # Keep contiguous tensor references alive across the ctypes call.
    so_c = self_obs if self_obs.is_contiguous() else self_obs.contiguous()
    so_stride = int(so_c.shape[1])
    so_base = int(so_c.data_ptr())
    so_row_bytes = so_stride * 4

    bp_c = None
    bp_base = _NULL_V
    bp_per_row = 0
    if static_blueprint is not None:
        bp_c = static_blueprint if static_blueprint.is_contiguous() else static_blueprint.contiguous()
        bp_base = int(bp_c.data_ptr())
        if bp_c.ndim == 4 and int(bp_c.shape[0]) != 1:
            bp_per_row = _BP_C * _BP_G * _BP_G * 4

    pp_c = None
    pp_base = _NULL_V
    pp_per_row = 0
    if has_d_pre and dynamic_map_plan is not None:
        pp_c = dynamic_map_plan if dynamic_map_plan.is_contiguous() else dynamic_map_plan.contiguous()
        pp_base = int(pp_c.data_ptr())
        if pp_c.ndim == 4 and int(pp_c.shape[0]) != 1:
            pp_per_row = _BP_C * _BP_G * _BP_G * 4

    tk_c = None
    tm_c = None
    tk_k = 0
    tk_d = 0
    tk_base = _NULL_V
    tm_base = _NULL_V
    tk_row_bytes = 0
    tm_row_bytes = 0
    if has_d_run and tokens is not None and token_mask is not None:
        tk_c = tokens if tokens.is_contiguous() else tokens.contiguous()
        if token_mask.dtype == torch.bool:
            tm_t = token_mask.view(torch.uint8)
            tm_c = tm_t if tm_t.is_contiguous() else tm_t.contiguous()
        elif token_mask.dtype == torch.uint8:
            tm_c = token_mask if token_mask.is_contiguous() else token_mask.contiguous()
        else:
            tm_c = (token_mask > 0.5).to(torch.uint8).contiguous()
        tk_k = int(tk_c.shape[1])
        tk_d = int(tk_c.shape[2])
        tk_base = int(tk_c.data_ptr())
        tm_base = int(tm_c.data_ptr())
        tk_row_bytes = tk_k * tk_d * 4
        tm_row_bytes = tk_k

    rc_c = None
    rc_d = 0
    rc_base = _NULL_V
    rc_step_bytes = 0
    if has_d_run and rule_card is not None and rule_card.ndim >= 1 and rule_card.shape[-1] > 10:
        rc_d = int(rule_card.shape[-1])
        rc_c = rule_card if rule_card.is_contiguous() else rule_card.contiguous()
        rc_sz = int(rc_c.numel())
        if rc_sz not in (rc_d, n_t * rc_d, bsz * rc_d):
            return None
        rc_base = int(rc_c.data_ptr())
        if rc_sz == n_t * rc_d:
            rc_step_bytes = rc_d * 4
        elif rc_sz == bsz * rc_d:
            rc_step_bytes = ts * rc_d * 4

    mb_c = None
    mb_base = _NULL_V
    mb_rows = 0
    mb_row_bytes = 0
    if has_m_in and mb_t is not None:
        mb_c = mb_t if mb_t.is_contiguous() else mb_t.contiguous()
        mb_base = int(mb_c.data_ptr())
        if int(mb_c.shape[0]) == 1:
            mb_rows = 1
        else:
            mb_rows = ts
            mb_row_bytes = _BRIEF_DIM * 4

    out_t = torch.empty((bsz, d_model), dtype=torch.float32)
    out_base = int(out_t.data_ptr())
    out_row_bytes = d_model * 4
    fn = lib.ts_km_forward_1team
    hs_i = 1 if has_s else 0
    hm_i = 1 if has_m_in else 0
    hd_i = 1 if has_d else 0
    smap_fixed_inv = 1.0 / _MAP_W_F
    dmp_fixed_inv = 1.0 / _MAP_W_F

    for e in range(n_t):
        r0 = e * ts
        dim_m = dim_ms[e]
        smap_inv = smap_fixed_inv if smap_fixed else (1.0 / dim_m)
        dmp_inv = dmp_fixed_inv if dmp_fixed else (1.0 / dim_m)
        rc_c_code = fn(
            ts, tk_k, tk_d, so_stride, d_model,
            bp_base + r0 * bp_per_row if bp_base else _NULL_V,
            pp_base + r0 * pp_per_row if pp_base else _NULL_V,
            so_base + r0 * so_row_bytes,
            tk_base + r0 * tk_row_bytes if tk_base else _NULL_V,
            tm_base + r0 * tm_row_bytes if tm_base else _NULL_V,
            rc_base + e * rc_step_bytes if rc_base else _NULL_V,
            rc_d,
            mb_base + r0 * mb_row_bytes if mb_base else _NULL_V,
            mb_rows, mb_is_ego,
            fwd_ptr, lat_ptr,
            smap_inv, dmp_inv, dim_m, 0,
            hs_i, sw0, slw, slb, sw3,
            hm_i, mw0, mlw, mlb, mw3,
            hd_i, fw, fgw, fgb,
            dw1, pw1, g1w, g1b,
            dw2, pw2, g2w, g2b,
            dw0, dlw, dlb, dw3,
            out_base + r0 * out_row_bytes,
        )
        if rc_c_code != 0:
            return None
    _ = (so_c, bp_c, pp_c, tk_c, tm_c, rc_c, mb_c)
    return out_t


def _check_cached_plan(cached: tuple[Any, ...], key: Any) -> tuple[Any, ...] | None:
    nn_mod = torch.nn.modules.module
    if (
        nn_mod._global_forward_hooks
        or nn_mod._global_forward_pre_hooks
        or nn_mod._global_backward_hooks
        or nn_mod._global_backward_pre_hooks
    ):
        return None
    if cached[0] != key:
        return None
    _, hook_mods, child_checks, p_checks, ptrs = cached
    for m in hook_mods:
        if m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks:
            return None
    for parent, slot, child in child_checks:
        if parent._modules.get(slot) is not child:
            return None
    for owner, attr, is_buf, t, ver, ptr in p_checks:
        cur = owner._buffers.get(attr) if is_buf else owner._parameters.get(attr)
        if cur is not t or t._version != ver or t.data_ptr() != ptr:
            return None
    return ptrs


def _linear_ok(
    mod: Any,
    in_features: int,
    out_features: int,
    *,
    allow_bias: bool,
    require_no_bias: bool = False,
) -> bool:
    if type(mod) is not torch.nn.Linear:
        return False
    w = mod._parameters.get("weight")
    b = mod._parameters.get("bias")
    if (
        not isinstance(w, torch.Tensor)
        or w.device.type != "cpu"
        or w.dtype != torch.float32
        or tuple(w.shape) != (out_features, in_features)
        or not w.is_contiguous()
    ):
        return False
    if b is not None:
        if (
            not allow_bias
            or require_no_bias
            or not isinstance(b, torch.Tensor)
            or b.device.type != "cpu"
            or b.dtype != torch.float32
            or tuple(b.shape) != (out_features,)
            or not b.is_contiguous()
        ):
            return False
    return True


def _get_dmh_plan(dmh: Any, d_model: int) -> tuple[Any, ...] | None:
    nn_mod = torch.nn.modules.module
    if (
        nn_mod._global_forward_hooks
        or nn_mod._global_forward_pre_hooks
        or nn_mod._global_backward_hooks
        or nn_mod._global_backward_pre_hooks
    ):
        return None
    ctx_dim = int(getattr(dmh, "ctx_dim", -1))
    hidden_dim = int(getattr(dmh, "hidden_dim", -1))
    dd = dmh.__dict__
    if type(dmh).__name__ != "DirectionalMoveHead" or "forward" in dd:
        return None
    key = (d_model, ctx_dim, hidden_dim)
    cached = dd.get("_dmh_cpu_plan")
    if cached is not None:
        hit = _check_cached_plan(cached, key)
        if hit is not None:
            return hit

    if (
        int(getattr(dmh, "d_model", -1)) != d_model
        or ctx_dim <= 0
        or ctx_dim > _DMH_MAX_CTX
        or hidden_dim <= 0
        or hidden_dim > _DMH_MAX_HID
    ):
        return None
    mods = dmh._modules
    ctx_proj = mods.get("ctx_proj")
    ctx_to_hidden = mods.get("ctx_to_hidden")
    dir_proj = mods.get("dir_proj")
    out_proj = mods.get("out_proj")
    if (
        not _linear_ok(ctx_proj, d_model, ctx_dim, allow_bias=True)
        or not _linear_ok(ctx_to_hidden, ctx_dim, hidden_dim, allow_bias=False, require_no_bias=True)
        or not _linear_ok(dir_proj, _DMH_IN_DIM, hidden_dim, allow_bias=True)
        or not _linear_ok(out_proj, hidden_dim, 1, allow_bias=False, require_no_bias=True)
    ):
        return None
    if _has_hooks(dmh, ctx_proj, ctx_to_hidden, dir_proj, out_proj):
        return None
    bufs = dmh._buffers
    geo_mat = bufs.get("geo_mat")
    left_idx = bufs.get("left_idx")
    right_idx = bufs.get("right_idx")
    fwd_cone = bufs.get("fwd_cone")
    if (
        not isinstance(geo_mat, torch.Tensor)
        or geo_mat.device.type != "cpu"
        or geo_mat.dtype != torch.float32
        or tuple(geo_mat.shape) != (2, _DMH_DIRS)
        or not geo_mat.is_contiguous()
        or not isinstance(left_idx, torch.Tensor)
        or left_idx.device.type != "cpu"
        or not torch.equal(left_idx, _DMH_LEFT_EXP)
        or not isinstance(right_idx, torch.Tensor)
        or right_idx.device.type != "cpu"
        or not torch.equal(right_idx, _DMH_RIGHT_EXP)
        or not isinstance(fwd_cone, torch.Tensor)
        or fwd_cone.device.type != "cpu"
        or not torch.equal(fwd_cone, _DMH_FWD_EXP)
    ):
        return None

    can_cache = True
    p_checks: list[tuple[Any, str, bool, torch.Tensor, int, int]] = []
    pinned_refs: list[torch.Tensor] = []

    def _track(owner: Any, attr: str, is_buf: bool = False) -> int:
        nonlocal can_cache
        t = owner._buffers.get(attr) if is_buf else owner._parameters.get(attr)
        if t is None:
            return _NULL_V
        pinned_refs.append(t)
        ptr = int(t.data_ptr())
        if t.is_inference():
            can_cache = False
        else:
            p_checks.append((owner, attr, is_buf, t, int(t._version), ptr))
        return ptr

    w_ctx = _track(ctx_proj, "weight")
    b_ctx = _track(ctx_proj, "bias")
    w_c2h = _track(ctx_to_hidden, "weight")
    w_dir = _track(dir_proj, "weight")
    b_dir = _track(dir_proj, "bias")
    w_out = _track(out_proj, "weight")
    geo_ptr = _track(dmh, "geo_mat", True)
    _track(dmh, "left_idx", True)
    _track(dmh, "right_idx", True)
    _track(dmh, "fwd_cone", True)
    ptrs = (
        ctx_dim, hidden_dim, w_ctx, b_ctx, w_c2h, w_dir, b_dir, w_out,
        geo_ptr, geo_ptr + _DMH_DIRS * 4, tuple(pinned_refs),
    )
    if can_cache:
        dd["_dmh_cpu_plan"] = (
            key,
            (dmh, ctx_proj, ctx_to_hidden, dir_proj, out_proj),
            (
                (dmh, "ctx_proj", ctx_proj),
                (dmh, "ctx_to_hidden", ctx_to_hidden),
                (dmh, "dir_proj", dir_proj),
                (dmh, "out_proj", out_proj),
            ),
            tuple(p_checks),
            ptrs,
        )
    else:
        dd.pop("_dmh_cpu_plan", None)
    return ptrs


def dmh_forward(
    dmh: Any,
    feat: torch.Tensor,
    nav_obs: torch.Tensor,
    self_obs: torch.Tensor | None = None,
    prev_act: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Return fused ``(B, 8)`` CPU float32 ``DirectionalMoveHead`` output, or ``None`` to use fallback."""
    lib = LIB
    if (
        lib is None
        or not _dmh_bound
        or dmh.__dict__.get("training", True)
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cpu")
        or feat.ndim != 2
        or feat.device.type != "cpu"
        or feat.dtype != torch.float32
        or nav_obs.ndim != 2
        or nav_obs.device.type != "cpu"
        or nav_obs.dtype != torch.float32
        or int(nav_obs.shape[1]) < _DMH_NAV_MIN
        or int(nav_obs.shape[0]) != int(feat.shape[0])
    ):
        return None
    if self_obs is not None and (
        self_obs.ndim != 2
        or self_obs.device.type != "cpu"
        or self_obs.dtype != torch.float32
        or int(self_obs.shape[0]) != int(feat.shape[0])
    ):
        return None
    if prev_act is not None and (
        prev_act.ndim != 2
        or prev_act.device.type != "cpu"
        or prev_act.dtype != torch.float32
        or int(prev_act.shape[0]) != int(feat.shape[0])
    ):
        return None
    bsz = int(feat.shape[0])
    d_model = int(feat.shape[1])
    if bsz <= 0 or d_model <= 0:
        return None
    ptrs = _get_dmh_plan(dmh, d_model)
    if ptrs is None:
        return None
    ctx_dim, hidden_dim, w_ctx, b_ctx, w_c2h, w_dir, b_dir, w_out, geo_cos, geo_sin, dmh_refs = ptrs

    feat_c = feat if feat.is_contiguous() else feat.contiguous()
    nav_c = nav_obs if nav_obs.is_contiguous() else nav_obs.contiguous()
    so_c = None
    so_ptr = _NULL_V
    so_stride = 0
    if self_obs is not None:
        so_c = self_obs if self_obs.is_contiguous() else self_obs.contiguous()
        so_ptr = int(so_c.data_ptr())
        so_stride = int(so_c.shape[1])
    pa_c = None
    pa_ptr = _NULL_V
    pa_stride = 0
    if prev_act is not None:
        pa_c = prev_act if prev_act.is_contiguous() else prev_act.contiguous()
        pa_ptr = int(pa_c.data_ptr())
        pa_stride = int(pa_c.shape[1])

    out_t = torch.empty((bsz, _DMH_DIRS), dtype=torch.float32)
    if out_t.dtype != torch.float32:
        return None
    rc = lib.ts_dmh_forward(
        bsz, d_model, ctx_dim, hidden_dim,
        int(feat_c.data_ptr()),
        int(nav_c.data_ptr()), int(nav_c.shape[1]),
        so_ptr, so_stride,
        pa_ptr, pa_stride,
        w_ctx, b_ctx, w_c2h, w_dir, b_dir, w_out, geo_cos, geo_sin,
        int(out_t.data_ptr()),
    )
    _ = (feat_c, nav_c, so_c, pa_c, dmh_refs)
    return out_t if rc == 0 else None


def _get_move_plan(
    agent: Any,
    d_model: int,
    has_acm: bool,
    has_dmh: bool,
    aim_tbl_fallback: torch.Tensor | None,
) -> tuple[Any, ...] | None:
    nn_mod = torch.nn.modules.module
    if (
        nn_mod._global_forward_hooks
        or nn_mod._global_forward_pre_hooks
        or nn_mod._global_backward_hooks
        or nn_mod._global_backward_pre_hooks
    ):
        return None
    mods = agent._modules
    mh = mods.get("move_head")
    acm = mods.get("aim_comp_move_proj") if has_acm else None
    dmh = mods.get("dir_move_head") if has_dmh else None
    key = (mh, acm, dmh, d_model, has_acm, has_dmh, aim_tbl_fallback is not None)
    ad = agent.__dict__
    cached = ad.get("_move_cpu_plan")
    if cached is not None:
        hit = _check_cached_plan(cached, key)
        if hit is not None:
            return hit

    if not _linear_ok(mh, d_model, _DMH_MOVE_DIRS, allow_bias=True):
        return None
    if _has_hooks(mh):
        return None
    if has_acm:
        if not _linear_ok(acm, 3, d_model, allow_bias=False, require_no_bias=True) or _has_hooks(acm):
            return None
        nav_offs = agent._buffers.get("_acm_nav_offs")
        if nav_offs is not None and (
            not isinstance(nav_offs, torch.Tensor)
            or nav_offs.device.type != "cpu"
            or nav_offs.dtype != torch.float32
            or not torch.equal(nav_offs, _DMH_NAV_OFFS_EXP)
        ):
            return None
    dmh_ptrs: tuple[Any, ...] | None = None
    if has_dmh:
        if dmh is None:
            return None
        dmh_ptrs = _get_dmh_plan(dmh, d_model)
        if dmh_ptrs is None:
            return None

    can_cache = True
    p_checks: list[tuple[Any, str, bool, torch.Tensor, int, int]] = []
    pinned_refs: list[torch.Tensor] = []
    hook_mods: list[Any] = [mh]
    child_checks: list[tuple[Any, str, Any]] = [(agent, "move_head", mh)]

    def _track(owner: Any, attr: str, is_buf: bool = False) -> int:
        nonlocal can_cache
        t = owner._buffers.get(attr) if is_buf else owner._parameters.get(attr)
        if t is None:
            return _NULL_V
        pinned_refs.append(t)
        ptr = int(t.data_ptr())
        if t.is_inference():
            can_cache = False
        else:
            p_checks.append((owner, attr, is_buf, t, int(t._version), ptr))
        return ptr

    w_mh = _track(mh, "weight")
    b_mh = _track(mh, "bias")
    w_acm = _NULL_V
    b_acm = _NULL_V
    aim_tbl_ptr = _NULL_V
    num_aim = 0
    if has_acm:
        hook_mods.append(acm)
        child_checks.append((agent, "aim_comp_move_proj", acm))
        w_acm = _track(acm, "weight")
        b_acm = _track(acm, "bias")
        _track(agent, "_acm_nav_offs", True)
        tbl_buf = agent._buffers.get("_acm_aim_tbl")
        if tbl_buf is not None:
            if (
                not isinstance(tbl_buf, torch.Tensor)
                or tbl_buf.device.type != "cpu"
                or tbl_buf.dtype != torch.float32
                or tbl_buf.ndim != 1
                or tbl_buf.numel() <= 0
                or not tbl_buf.is_contiguous()
            ):
                return None
            aim_tbl_ptr = _track(agent, "_acm_aim_tbl", True)
            num_aim = int(tbl_buf.numel())
        elif aim_tbl_fallback is not None:
            if (
                aim_tbl_fallback.device.type != "cpu"
                or aim_tbl_fallback.dtype != torch.float32
                or aim_tbl_fallback.ndim != 1
                or aim_tbl_fallback.numel() <= 0
                or not aim_tbl_fallback.is_contiguous()
            ):
                return None
            pinned_refs.append(aim_tbl_fallback)
            aim_tbl_ptr = int(aim_tbl_fallback.data_ptr())
            num_aim = int(aim_tbl_fallback.numel())
            can_cache = False
        else:
            return None

    if has_dmh and dmh is not None:
        dmh_cached = dmh.__dict__.get("_dmh_cpu_plan")
        if dmh_cached is None:
            can_cache = False
        else:
            hook_mods.extend(dmh_cached[1])
            child_checks.append((agent, "dir_move_head", dmh))
            child_checks.extend(dmh_cached[2])
            p_checks.extend(dmh_cached[3])
    ptrs = (w_acm, b_acm, aim_tbl_ptr, num_aim, w_mh, b_mh, dmh_ptrs, tuple(pinned_refs))
    if can_cache:
        ad["_move_cpu_plan"] = (
            key,
            tuple(hook_mods),
            tuple(child_checks),
            tuple(p_checks),
            ptrs,
        )
    else:
        ad.pop("_move_cpu_plan", None)
    return ptrs


def move_logits_forward(
    agent: Any,
    feat: torch.Tensor,
    *,
    need_acm: bool,
    need_dmh: bool,
    nav_dir_base: torch.Tensor | None,
    nav_obs: torch.Tensor | None,
    self_obs: torch.Tensor | None,
    prev_act: torch.Tensor | None,
    move_mask: torch.Tensor | None,
    rule_card: torch.Tensor | None,
    raw_move_logits: bool,
    aim_action: torch.Tensor | None,
    aim_tbl_fallback: torch.Tensor | None = None,
    mask_fill: float = -1e4,
) -> torch.Tensor | None:
    """Return fused ``(B, 9)`` CPU float32 ``move_logits`` (ACM + move_head + DMH + mask), or ``None``."""
    lib = LIB
    if (
        lib is None
        or not _dmh_bound
        or agent.__dict__.get("training", True)
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cpu")
        or feat.ndim != 2
        or feat.device.type != "cpu"
        or feat.dtype != torch.float32
    ):
        return None
    bsz = int(feat.shape[0])
    d_model = int(feat.shape[1])
    if bsz <= 0 or d_model <= 0:
        return None

    has_acm = bool(need_acm and aim_action is not None and nav_dir_base is not None)
    has_dmh = bool(need_dmh and nav_dir_base is not None)
    if not (has_acm or has_dmh):
        return None

    if nav_dir_base is not None and (
        nav_dir_base.ndim != 2
        or nav_dir_base.device.type != "cpu"
        or nav_dir_base.dtype != torch.float32
        or int(nav_dir_base.shape[0]) != bsz
        or int(nav_dir_base.shape[1]) < _DMH_NAV_MIN
    ):
        return None
    if has_acm and aim_action is not None and (
        aim_action.ndim != 1
        or aim_action.device.type != "cpu"
        or aim_action.dtype != torch.int64
        or int(aim_action.shape[0]) != bsz
    ):
        return None
    if self_obs is not None and (
        self_obs.ndim != 2
        or self_obs.device.type != "cpu"
        or self_obs.dtype != torch.float32
        or int(self_obs.shape[0]) != bsz
    ):
        return None
    if prev_act is not None and (
        prev_act.ndim != 2
        or prev_act.device.type != "cpu"
        or prev_act.dtype != torch.float32
        or int(prev_act.shape[0]) != bsz
    ):
        return None

    apply_mask = bool(agent.use_move_mask and agent.ego_move_frame and not raw_move_logits)
    mask_c = None
    mask_ptr = _NULL_V
    nav_orig_c = None
    nav_orig_ptr = _NULL_V
    nav_orig_stride = 0
    rc_c = None
    rc_ptr = _NULL_V
    rc_stride = 0
    rc_rows = 0
    if apply_mask:
        if move_mask is not None:
            if (
                move_mask.ndim != 2
                or move_mask.device.type != "cpu"
                or tuple(move_mask.shape) != (bsz, _DMH_MOVE_DIRS)
            ):
                return None
            if move_mask.dtype == torch.bool:
                mt = move_mask.view(torch.uint8)
                mask_c = mt if mt.is_contiguous() else mt.contiguous()
            elif move_mask.dtype == torch.uint8:
                mask_c = move_mask if move_mask.is_contiguous() else move_mask.contiguous()
            else:
                return None
            mask_ptr = int(mask_c.data_ptr())
        elif nav_obs is not None:
            if (
                nav_obs.ndim != 2
                or nav_obs.device.type != "cpu"
                or nav_obs.dtype != torch.float32
                or int(nav_obs.shape[0]) != bsz
                or int(nav_obs.shape[1]) < _DMH_DIRS
            ):
                return None
            nav_orig_c = nav_obs if nav_obs.is_contiguous() else nav_obs.contiguous()
            nav_orig_ptr = int(nav_orig_c.data_ptr())
            nav_orig_stride = int(nav_orig_c.shape[1])
            if rule_card is not None:
                if rule_card.device.type != "cpu" or rule_card.dtype != torch.float32:
                    return None
                if rule_card.ndim == 1 and int(rule_card.shape[0]) >= 8:
                    rc_c = rule_card if rule_card.is_contiguous() else rule_card.contiguous()
                    rc_stride = int(rc_c.shape[0])
                    rc_rows = 1
                elif rule_card.ndim == 2 and int(rule_card.shape[1]) >= 8 and int(rule_card.shape[0]) in (1, bsz):
                    rc_c = rule_card if rule_card.is_contiguous() else rule_card.contiguous()
                    rc_stride = int(rc_c.shape[1])
                    rc_rows = int(rc_c.shape[0])
                else:
                    return None
                rc_ptr = int(rc_c.data_ptr())
        else:
            apply_mask = False

    ptrs = _get_move_plan(agent, d_model, has_acm, has_dmh, aim_tbl_fallback)
    if ptrs is None:
        return None
    w_acm, b_acm, aim_tbl_ptr, num_aim, w_mh, b_mh, dmh_ptrs, mv_refs = ptrs
    _ = (w_mh, b_mh)

    feat_c = feat if feat.is_contiguous() else feat.contiguous()
    nav_c = None
    nav_ptr = _NULL_V
    nav_stride = 0
    if nav_dir_base is not None:
        nav_c = nav_dir_base if nav_dir_base.is_contiguous() else nav_dir_base.contiguous()
        nav_ptr = int(nav_c.data_ptr())
        nav_stride = int(nav_c.shape[1])
    aim_c = None
    aim_ptr = _NULL_V
    if has_acm and aim_action is not None:
        aim_c = aim_action if aim_action.is_contiguous() else aim_action.contiguous()
        aim_ptr = int(aim_c.data_ptr())
    so_c = None
    so_ptr = _NULL_V
    so_stride = 0
    if self_obs is not None:
        so_c = self_obs if self_obs.is_contiguous() else self_obs.contiguous()
        so_ptr = int(so_c.data_ptr())
        so_stride = int(so_c.shape[1])
    pa_c = None
    pa_ptr = _NULL_V
    pa_stride = 0
    if prev_act is not None:
        pa_c = prev_act if prev_act.is_contiguous() else prev_act.contiguous()
        pa_ptr = int(pa_c.data_ptr())
        pa_stride = int(pa_c.shape[1])

    if dmh_ptrs is not None:
        ctx_dim, hidden_dim, w_ctx, b_ctx, w_c2h, w_dir, b_dir, w_out, geo_cos, geo_sin, dmh_refs = dmh_ptrs
    else:
        ctx_dim = hidden_dim = 0
        w_ctx = b_ctx = w_c2h = w_dir = b_dir = w_out = geo_cos = geo_sin = _NULL_V
        dmh_refs = ()

    realism_on = 1 if (agent.env_realism_rules is None or bool(agent.env_realism_rules)) else 0
    dyn_on = 1 if (agent.env_dynamic_movement is not None and bool(agent.env_dynamic_movement)) else 0

    mh_mod = agent._modules["move_head"]
    feat_eff = feat_c
    nav_eff_t = nav_c
    nav_eff_ptr = nav_ptr
    nav_eff_stride = nav_stride
    if has_acm and aim_c is not None:
        feat_eff = torch.empty((bsz, d_model), dtype=torch.float32)
        if has_dmh:
            nav_eff_t = torch.empty((bsz, _DMH_NAV_MIN), dtype=torch.float32)
            nav_eff_ptr = int(nav_eff_t.data_ptr())
            nav_eff_stride = _DMH_NAV_MIN
        else:
            nav_eff_t = None
            nav_eff_ptr = _NULL_V
            nav_eff_stride = 0
        rc_acm = lib.ts_acm_prep_cpu(
            bsz, d_model,
            int(feat_c.data_ptr()),
            aim_ptr, aim_tbl_ptr, num_aim,
            realism_on, dyn_on,
            w_acm, b_acm,
            nav_ptr, nav_stride,
            so_ptr, so_stride,
            int(feat_eff.data_ptr()),
            nav_eff_ptr,
        )
        if rc_acm != 0:
            _ = (feat_c, nav_c, aim_c, so_c, aim_tbl_fallback, mv_refs, dmh_refs)
            return None

    # Reuse PyTorch linear for move_head so logits match base / evaluate_actions bit-for-bit.
    out_t = torch._C._nn.linear(feat_eff, mh_mod._parameters["weight"], mh_mod._parameters.get("bias"))
    if out_t.dtype != torch.float32:
        _ = (feat_c, nav_c, aim_c, so_c, pa_c, mask_c, nav_orig_c, rc_c, aim_tbl_fallback, feat_eff, nav_eff_t, mv_refs, dmh_refs)
        return None
    if not out_t.is_contiguous():
        out_t = out_t.contiguous()
    if not has_dmh and not apply_mask:
        _ = (feat_c, nav_c, aim_c, so_c, pa_c, mask_c, nav_orig_c, rc_c, aim_tbl_fallback, feat_eff, nav_eff_t, mv_refs, dmh_refs)
        return out_t

    rc = lib.ts_dmh_add_and_mask_cpu(
        bsz, d_model,
        int(feat_eff.data_ptr()),
        1 if has_dmh else 0, ctx_dim, hidden_dim,
        w_ctx, b_ctx, w_c2h, w_dir, b_dir, w_out, geo_cos, geo_sin,
        nav_eff_ptr, nav_eff_stride,
        so_ptr, so_stride,
        pa_ptr, pa_stride,
        1 if apply_mask else 0,
        mask_ptr,
        nav_orig_ptr, nav_orig_stride,
        rc_ptr, rc_stride, rc_rows,
        float(mask_fill),
        int(out_t.data_ptr()),
    )
    _ = (feat_c, nav_c, aim_c, so_c, pa_c, mask_c, nav_orig_c, rc_c, aim_tbl_fallback, feat_eff, nav_eff_t, mv_refs, dmh_refs)
    return out_t if rc == 0 else None
