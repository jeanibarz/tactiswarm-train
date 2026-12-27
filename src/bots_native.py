"""ctypes bindings for the scripted bots' native kernels (``sim/tactiswarm_bots.c`` in ``libtactiswarm.so``).

The kernels are bit-exact replacements for runs of NumPy calls in ``src/bots.py``. The NumPy code stays in
place as the reference path:

- ``TACTISWARM_BOT_NATIVE=0`` in the environment selects the NumPy path for the whole process;
- ``set_enabled(False)`` / ``set_enabled(True)`` switches at run time (the parity tests use it);
- a library built before the kernels existed (no ``ts_bot_*`` symbols), or whose query layout differs from the
  constants below, falls back to NumPy with one warning.

The outputs are bit-exact for every token the simulator can emit and for NaN; also for far coordinates and ±inf,
which all paths report as not found once the squared distance reaches 1e11 m² (``_FOUND_D2_THRESH`` in bots.py).

``LIB`` is the bound library when the native path is active, else ``None``; callers test ``bn.LIB is not None``.
"""

from __future__ import annotations

import ctypes
import os
import warnings
from pathlib import Path

import numpy as np

_LIB_PATH = Path(__file__).resolve().parent.parent / "sim" / "libtactiswarm.so"
_VP = ctypes.c_void_p
_I = ctypes.c_int
_L = ctypes.c_long
_F = ctypes.c_float

# Query layout of ts_bot_tok_index. sim/tactiswarm_bots.c defines the same constants; _load() reads the library's
# copy through ts_bot_tok_index_layout and refuses a library whose layout differs.
TYPE_MAX = 5  # slots 0..TYPE_MAX are nearest(tok_type)
Q_THREAT_SOUND = 6
Q_HE_WARNING = 7
Q_SUPP_ENEMY = 8
Q_WOUNDED_ALLY = 9
Q_COUNT = 10
OUT_CH = 6  # dx_m, dy_m, dist_m, attr15, attr14, attr11
MAX_TOK = 64
MIN_TOK_DIM = 16
N_DIMS = 8
# The fixed parameters ts_bot_tok_index answers slots 8 and 9 with, as float32 (other values use NumPy).
TOK_INDEX_PARAMS: tuple[float, float, float, float] = (
    float(np.float32(0.30)),  # nearest_suppressed_enemy(min_supp)
    float(np.float32(0.01)),  # nearest_wounded_ally(min_hp)
    float(np.float32(0.80)),  # nearest_wounded_ally(max_hp)
    float(np.float32(5.5 * float(np.float32(1.0 / 32.0)))),  # nearest_wounded_ally(max_dist) / 32
)
_TOK_PARAMS_ARR = np.array(TOK_INDEX_PARAMS, dtype=np.float32)
_LAYOUT = (
    TYPE_MAX, Q_THREAT_SOUND, Q_HE_WARNING, Q_SUPP_ENEMY, Q_WOUNDED_ALLY, Q_COUNT, OUT_CH, MAX_TOK, N_DIMS,
    len(TOK_INDEX_PARAMS),
)
# The layout of the first kernel version (#209), which had no ts_bot_tok_index_layout export. Frozen on purpose:
# once the constants above change, a library that old must be refused, not assumed to match.
_LAYOUT_BEFORE_EXPORT = (5, 6, 7, 8, 9, 10, 6, 64, 7, 4)

_bound: ctypes.CDLL | None = None
_load_failed = False
LIB: ctypes.CDLL | None = None


def _load() -> ctypes.CDLL | None:
    global _bound, _load_failed
    if _bound is not None or _load_failed:
        return _bound
    try:
        lib = ctypes.CDLL(str(_LIB_PATH))
        fn = lib.ts_bot_tok_index
        layout = _lib_layout(lib)
        if layout != _LAYOUT:
            raise ValueError(f"ts_bot_tok_index layout {layout} != {_LAYOUT} expected by {Path(__file__).name}")
    except (OSError, AttributeError, ValueError) as exc:
        _load_failed = True
        warnings.warn(
            f"scripted-bot native kernels unavailable ({exc}); using the NumPy path. "
            f"Rebuild with `make -C {_LIB_PATH.parent}`.",
            RuntimeWarning,
            stacklevel=3,
        )
        return None
    fn.argtypes = [_VP, _VP, _VP, _VP, _VP, _VP, _VP]
    fn.restype = _I
    _bound = lib
    return lib


def _lib_layout(lib: ctypes.CDLL) -> tuple[int, ...]:
    """The library's ts_bot_tok_index layout (same order as ``_LAYOUT``)."""
    try:
        fn = lib.ts_bot_tok_index_layout
    except AttributeError:
        # Built from the first kernel version (#209), the only build without the export. While its layout still
        # equals _LAYOUT, a stale library keeps the native speed-up instead of dropping to NumPy.
        return _LAYOUT_BEFORE_EXPORT
    fn.argtypes = [_VP, _I]
    fn.restype = _I
    buf = (ctypes.c_int32 * 32)()
    n = fn(ctypes.addressof(buf), len(buf))
    return tuple(buf[: max(0, min(n, len(buf)))])


def available() -> bool:
    """Whether the native kernels can be used, without changing which path is active."""
    return _load() is not None


def set_enabled(enabled: bool) -> bool:
    """Select the native (True) or NumPy (False) bot path; returns whether native is now active."""
    global LIB
    LIB = _load() if enabled else None
    return LIB is not None


def enabled() -> bool:
    return LIB is not None


set_enabled(os.environ.get("TACTISWARM_BOT_NATIVE", "1").strip().lower() not in ("0", "false", "no", "off"))


def tok_index(tokens: np.ndarray, token_mask: np.ndarray):
    """Answer every _TokenIndex query in one native call, or return None when the arrays don't fit the kernel.

    Needs float32 tokens and 1-byte masks shaped [N, T, K, F] (F >= 16) / [N, T, K] whose per-agent (K, F) and
    (K,) blocks are contiguous; the N and T axes may be strided (team-half views).
    Returns (n_valid list[Q], found [Q, N, T] bool, out [Q, 6, N, T] float32); out channels are
    dx_m, dy_m, dist_m, attr15, attr14, attr11. ``found`` and ``out`` are read-only views of one buffer that
    every query of this index shares, so a caller that wants to modify a result must copy it first.
    """
    lib = LIB
    if lib is None:
        return None
    if (
        tokens.dtype != np.float32
        or token_mask.dtype.itemsize != 1
        or token_mask.dtype.kind not in "ub"
        or tokens.ndim != 4
        or token_mask.ndim != 3
        or tokens.shape[3] < MIN_TOK_DIM
        or tokens.shape[:3] != token_mask.shape
    ):
        return None
    s = tokens.strides
    ms = token_mask.strides
    n, t, k = token_mask.shape
    tok_dim = tokens.shape[3]
    if n * t == 0 or k > MAX_TOK or s[3] != 4 or (k > 1 and (s[2] != 4 * tok_dim or ms[2] != 1)) or s[0] % 4 or s[1] % 4:
        return None
    rows = n * t
    # One arena per index: [n_valid int32 x Q][found bool x Q*R][pad to 4][out float32 x Q*6*R].
    f_off = 4 * Q_COUNT
    o_off = (f_off + Q_COUNT * rows + 3) & ~3
    arena = np.empty(o_off + 4 * OUT_CH * Q_COUNT * rows, dtype=np.uint8)
    dims = np.array((n, t, s[0] // 4, s[1] // 4, ms[0], ms[1], k, tok_dim), dtype=np.int64)
    a0 = arena.ctypes.data
    rc = lib.ts_bot_tok_index(
        tokens.ctypes.data, token_mask.ctypes.data, dims.ctypes.data, _TOK_PARAMS_ADDR, a0, a0 + f_off, a0 + o_off
    )
    if rc != 0:
        raise RuntimeError(f"ts_bot_tok_index failed (rc={rc})")
    arena.flags.writeable = False  # every view below inherits this: no caller can write into a shared result
    n_valid = arena[:f_off].view(np.int32).tolist()
    found = arena[f_off : f_off + Q_COUNT * rows].view(np.bool_).reshape(Q_COUNT, n, t)
    out = arena[o_off:].view(np.float32).reshape(Q_COUNT, OUT_CH, n, t)
    return n_valid, found, out


_TOK_PARAMS_ADDR = _TOK_PARAMS_ARR.ctypes.data
