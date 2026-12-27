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

from sim.contract import MAP_W, OBS_POS_SCALE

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

_PF = ctypes.POINTER(ctypes.c_float)
_PU = ctypes.POINTER(ctypes.c_uint8)
_VP = ctypes.c_void_p
_CI = ctypes.c_int
_CF = ctypes.c_float
_NULL_V = 0
_NULL_F = ctypes.cast(None, _PF)
_NULL_U = ctypes.cast(None, _PU)

_bound: ctypes.CDLL | None = None
_load_failed = False
LIB: ctypes.CDLL | None = None


def _load() -> ctypes.CDLL | None:
    global _bound, _load_failed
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
