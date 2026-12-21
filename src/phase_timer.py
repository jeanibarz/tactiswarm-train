"""Opt-in wall-clock accounting of the PPO training loop's phases (``--phase-timing``).

The training loop calls ``timer.mark("phase")`` at each phase boundary: the time since the previous mark is
charged to the phase that was running, and ``"phase"`` starts. ``mark(None)`` closes the running phase.
``pop()`` returns the per-phase seconds accumulated since the last ``pop()`` and resets them.

Modes:
  * ``off``  (default): every call returns at once, so the default training path is unchanged.
  * ``wall``: host wall-clock only, no device synchronization. Asynchronous CUDA work is charged to whichever
    phase next waits for it (a ``.cpu()``, ``.item()`` or explicit synchronize), so rollout overlap is kept but
    GPU time can land in a later phase.
  * ``sync``: ``torch.cuda.synchronize()`` before every mark, so each phase owns its own GPU time. This removes
    the CPU/GPU overlap that ``--overlap-rollout`` relies on, so the total is slower than a real run: use it to
    attribute time, and ``wall`` to measure the real total.
"""

from __future__ import annotations

import time

import torch

PHASE_TIMING_MODES = ("off", "wall", "sync")


class PhaseTimer:
    def __init__(self, mode: str = "off", device: torch.device | None = None) -> None:
        if mode not in PHASE_TIMING_MODES:
            raise ValueError(f"phase timing mode must be one of {PHASE_TIMING_MODES}, got {mode!r}")
        self.mode = mode
        self.enabled = mode != "off"
        self._sync = mode == "sync" and device is not None and device.type == "cuda" and torch.cuda.is_available()
        if mode == "sync" and not self._sync:
            self.mode = "wall"  # nothing to synchronize off CUDA: record what was actually measured
        self._totals: dict[str, float] = {}
        self._cur: str | None = None
        self._t0 = 0.0

    def mark(self, name: str | None) -> None:
        """Close the running phase and start ``name`` (``None`` starts nothing)."""
        if not self.enabled:
            return
        if self._sync:
            torch.cuda.synchronize()
        now = time.perf_counter()
        cur = self._cur
        if cur is not None:
            self._totals[cur] = self._totals.get(cur, 0.0) + (now - self._t0)
        self._cur = name
        self._t0 = now

    def pop(self) -> dict[str, float]:
        """Return seconds per phase since the last pop (insertion order) and reset; the running phase is kept."""
        out = {k: round(v, 6) for k, v in self._totals.items()}
        self._totals = {}
        return out
