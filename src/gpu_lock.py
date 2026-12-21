"""Cross-process POSIX flock guard for single-GPU serialization.

Stdlib-only, re-entrant across nested Python/shell invocations via
``TACTISWARM_GPU_LOCK_HELD``, and safe across subprocess spawns because
Python opens descriptors with ``O_CLOEXEC`` (PEP 446).
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

DEFAULT_GPU_LOCK_PATH = str(Path.home() / ".cache" / "swe-compose-gpu.lock")
GPU_LOCK_ENV = "TACTISWARM_GPU_LOCK"
GPU_LOCK_HELD_ENV = "TACTISWARM_GPU_LOCK_HELD"


def resolve_gpu_lock_path(lock_path: str | Path | None = None) -> Path:
    """Resolve the GPU lockfile path: explicit > env > default."""
    explicit = str(lock_path).strip() if lock_path is not None else ""
    if explicit:
        return Path(explicit)
    env_val = os.environ.get(GPU_LOCK_ENV, "").strip()
    if env_val:
        return Path(env_val)
    return Path(DEFAULT_GPU_LOCK_PATH)


@contextmanager
def gpu_lock(
    lock_path: str | Path | None = None,
    *,
    enabled: bool = True,
    stream: TextIO | None = None,
) -> Iterator[Path | None]:
    """Acquire an exclusive advisory flock on the resolved GPU lockfile."""
    if not enabled:
        yield None
        return

    canon = os.path.realpath(str(resolve_gpu_lock_path(lock_path)))
    held_entries = [p for p in os.environ.get(GPU_LOCK_HELD_ENV, "").split(os.pathsep) if p]
    if canon in held_entries:
        yield Path(canon)
        return

    if fcntl is None:  # pragma: no cover - non-POSIX fallback
        yield Path(canon)
        return

    Path(canon).parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(canon, os.O_CREAT | os.O_RDWR, 0o644)
    locked = False
    prev_held = os.environ.get(GPU_LOCK_HELD_ENV)
    env_updated = False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            out = stream if stream is not None else sys.stderr
            out.write(f"[GPULock] waiting on {canon} ...\n")
            out.flush()
            t0 = time.monotonic()
            fcntl.flock(fd, fcntl.LOCK_EX)
            out.write(f"[GPULock] acquired {canon} after {time.monotonic() - t0:.1f}s\n")
            out.flush()
        locked = True
        os.environ[GPU_LOCK_HELD_ENV] = os.pathsep.join([*held_entries, canon])
        env_updated = True
        yield Path(canon)
    finally:
        if env_updated:
            if prev_held is None:
                os.environ.pop(GPU_LOCK_HELD_ENV, None)
            else:
                os.environ[GPU_LOCK_HELD_ENV] = prev_held
        if locked:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
        else:
            os.close(fd)
