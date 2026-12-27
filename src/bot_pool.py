"""Run scripted-bot instances in persistent worker processes, overlapped with the caller's own work.

Training calls up to 24 scripted ``act_batch`` per tick, one after another, on the CPU critical path (issue
#202). ``ScriptedBotPool`` moves those calls into worker processes:

- Each bot instance lives in exactly one worker for the whole run. The parent pickles the instance it built,
  so the worker starts from the same seed, RNG state and plan arrays. It then makes the same ``act_batch`` and
  ``reset_envs`` calls, in the same order and on the same observations, so its actions are bit-identical to
  the in-process path.
- ``launch(obs, env_active)`` copies the observation rows the bots read into shared memory and starts every
  worker. The caller then does other work (learner and opponent forwards) and calls ``collect(move, aim, act)``,
  which waits for the workers and writes the bots' actions into the caller's arrays exactly where the
  in-process loop would have.
- ``reset_envs(done_mask)`` is queued and delivered with the next ``launch``; each worker applies it before
  acting, which is the order the in-process loop uses.

The workers are fresh ``python -c`` processes: no CUDA or torch state is inherited, the parent's ``__main__`` is
not re-run, and they import only NumPy and ``src.bots``. A worker that dies makes the next ``collect`` raise
instead of hanging, and so does a worker that has not answered after ``timeout_s`` (default
``TACTISWARM_BOT_POOL_TIMEOUT_S`` or 600 s). Workers ignore SIGINT: on Ctrl-C only the parent is interrupted,
and it stops them through ``close()``. A worker also exits when its parent goes away (its socket closes) the
next time it waits for a message.
"""

from __future__ import annotations

import mmap
import os
import pickle
import socket
import subprocess
import sys
import time
import traceback
from multiprocessing import shared_memory
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_OBS_FIELDS = ("self_obs", "ray_obs", "tokens", "token_mask", "rule_card", "global_state")
# Only forward optional fields that scripted bots actually read (src/bots.py).
# Skipping vis_obs/slam_obs/audio_obs keeps shm/IPC overhead at ~+4% instead of ~+1,460%.
_OPT_OBS_FIELDS = ("nav_obs", "callout_mask")
_ALL_OBS_FIELDS = _OBS_FIELDS + _OPT_OBS_FIELDS
_DEFAULT_TIMEOUT_S = 600.0  # a tick whose replies take longer than this has a stuck worker, not a slow bot
_STARTUP_TIMEOUT_S = 120.0  # floor for the start-up wait: workers import NumPy and src.bots concurrently
_CLOSE_GRACE_S = 5.0  # total time close() gives the workers to exit before killing them


def _layout(shapes: dict[str, tuple[tuple[int, ...], str]]) -> tuple[dict[str, int], int]:
    """Byte offsets (64-aligned) of each named array in one shared block, and the block size."""
    offs: dict[str, int] = {}
    pos = 0
    for name, (shape, dtype) in shapes.items():
        offs[name] = pos
        pos += int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
        pos = (pos + 63) & ~63
    return offs, max(pos, 64)


def _views(buf: Any, shapes: dict[str, tuple[tuple[int, ...], str]], offs: dict[str, int]) -> dict[str, np.ndarray]:
    return {
        name: np.ndarray(shape, dtype=np.dtype(dtype), buffer=buf, offset=offs[name])
        for name, (shape, dtype) in shapes.items()
    }


def _act_job(bot: Any, sl: slice, team: int, team_size: int, n_active: int, obs: Any, active: np.ndarray,
             out: dict[str, np.ndarray], row0: int) -> None:
    """One bot's turn: same slicing and calls as train.py's in-process ``_run_scripted_bots``.

    MUST STAY IN SYNC with ``_run_scripted_bots`` in src/train.py (tests/test_bot_pool.py extracts that
    function's source as the reference), and ``_OPT_OBS_FIELDS`` must cover every optional ``BatchObs``
    field read by ``act_batch`` in src/bots.py.
    """
    from sim.contract import BatchObs

    if not active.any():
        return
    cols = slice(team_size, n_active) if team == 1 else slice(0, team_size)
    lsl = slice(sl.start - row0, sl.stop - row0)
    if active.all():
        sub = BatchObs(**{f: None if obs[f] is None else obs[f][lsl] for f in _ALL_OBS_FIELDS})
        bm, ba, bs = bot.act_batch(sub, team=team, team_size=team_size)
        out["move"][lsl, cols] = bm
        out["aim"][lsl, cols] = ba
        out["act"][lsl, cols] = bs
        bp = getattr(bot, "last_postures", None)
        out["posture"][lsl, cols] = bp if bp is not None else 0
    else:
        active_local = np.flatnonzero(active)
        rows = lsl.start + active_local
        sub = BatchObs(**{f: None if obs[f] is None else obs[f][rows] for f in _ALL_OBS_FIELDS})
        bm, ba, bs = bot.act_batch(sub, team=team, team_size=team_size, env_indices=active_local)
        out["move"][rows, cols] = bm
        out["aim"][rows, cols] = ba
        out["act"][rows, cols] = bs
        bp = getattr(bot, "last_postures", None)
        out["posture"][rows, cols] = bp if bp is not None else 0


def _worker_entry() -> None:
    """Child-process entry (``python -c``): argv[1] is the inherited socket fd; the rest comes over it."""
    import sys
    from multiprocessing.connection import Connection

    conn = Connection(int(sys.argv[1]))
    try:
        init = conn.recv()
    except EOFError:
        return
    # Map the parent's block directly: attaching through SharedMemory would register it with this process's
    # resource tracker, which unlinks it when the worker exits (Python < 3.13).
    fd = os.open(f"/dev/shm/{init['shm_name'].lstrip('/')}", os.O_RDWR)
    try:
        shm = mmap.mmap(fd, init["size"])
    finally:
        os.close(fd)
    try:
        _serve(conn, _views(shm, init["shapes"], init["offs"]), pickle.loads(init["jobs"]), init["team_size"],
               init["n_active"], init["row0"])
    except EOFError:  # the parent closed the socket or exited
        pass
    except BaseException:
        try:
            conn.send(("error", traceback.format_exc()))
        except OSError:
            pass
        raise
    finally:
        try:
            shm.close()
        except BufferError:  # views still held by a traceback frame; the OS frees the mapping at exit
            pass


def _serve(conn: Any, v: dict[str, np.ndarray], jobs: list, team_size: int, n_active: int, row0: int) -> None:
    obs = {f: v.get(f) for f in _ALL_OBS_FIELDS}
    out = {"move": v["move"], "aim": v["aim"], "act": v["act"], "posture": v["posture"]}
    env_active = v["env_active"]
    conn.send(("ready", os.getpid()))
    while True:
        msg = conn.recv()
        if msg[0] == "close":
            return
        if msg[0] == "act":
            for done in msg[1]:
                for bot, sl, _team in jobs:
                    bot.reset_envs(done[sl])
            for bot, sl, team in jobs:
                _act_job(bot, sl, team, team_size, n_active, obs, env_active[sl.start - row0 : sl.stop - row0],
                         out, row0)
            conn.send(("ok",))
        elif msg[0] == "get_bots":
            conn.send(("bots", pickle.dumps([b for b, _sl, _t in jobs], protocol=pickle.HIGHEST_PROTOCOL)))


class ScriptedBotPool:
    """Scripted bots of one training run, spread over ``n_workers`` processes.

    ``jobs`` lists ``(bot, env_slice, team)`` in the order the in-process loop would call them; the pool takes
    ownership of the bot objects (the caller must not use them afterwards). ``obs`` is any observation batch
    of the run, for shapes and dtypes only. Bots read env rows ``[min slice start, max slice stop)``.
    """

    def __init__(self, jobs: Sequence[tuple[Any, slice, int]], obs: Any, *, team_size: int, n_active: int,
                 act_dtype: Any, n_workers: int, timeout_s: float | None = None) -> None:
        if not jobs:
            raise ValueError("ScriptedBotPool needs at least one bot")
        if timeout_s is None:
            timeout_s = float(os.environ.get("TACTISWARM_BOT_POOL_TIMEOUT_S", _DEFAULT_TIMEOUT_S))
        if not timeout_s > 0:
            raise ValueError(f"timeout_s must be > 0, got {timeout_s}")
        self._timeout_s = float(timeout_s)
        self._broken: str | None = None  # set when a worker failed; the pool then refuses further work
        self._closed = False
        self._procs: list[subprocess.Popen] = []
        self._conns: list[Any] = []
        self._jobs = list(jobs)
        self._n_active = int(n_active)
        self.row0 = min(sl.start for _b, sl, _t in self._jobs)
        self.row1 = max(sl.stop for _b, sl, _t in self._jobs)
        n_rows = self.row1 - self.row0
        n_agents = int(np.asarray(obs.self_obs).shape[1])
        self._shapes: dict[str, tuple[tuple[int, ...], str]] = {}
        self._opt_fields: tuple[str, ...] = tuple(
            f for f in _OPT_OBS_FIELDS if getattr(obs, f, None) is not None
        )
        self._active_obs_fields: tuple[str, ...] = _OBS_FIELDS + self._opt_fields
        for f in self._active_obs_fields:
            a = np.asarray(getattr(obs, f))
            self._shapes[f] = ((n_rows, *a.shape[1:]), a.dtype.str)
        for f in ("move", "aim", "act"):
            self._shapes[f] = ((n_rows, n_agents), np.dtype(act_dtype).str)
        self._shapes["posture"] = ((n_rows, n_agents), np.dtype(np.uint8).str)
        self._shapes["env_active"] = ((n_rows,), np.dtype(np.bool_).str)
        offs, size = _layout(self._shapes)
        self._pending_resets: list[np.ndarray] = []
        self._in_flight = False
        self._shm = shared_memory.SharedMemory(create=True, size=size)
        try:
            self._start(offs, size, team_size, n_active, n_workers)
        except BaseException:
            # Nothing else holds this half-built pool (the caller never gets it): stop what was started now.
            self._broken = self._broken or "start-up failed"
            self.close()
            raise

    def _start(self, offs: dict[str, int], size: int, team_size: int, n_active: int, n_workers: int) -> None:
        self._v = _views(self._shm.buf, self._shapes, offs)
        n_rows, n_agents = self._v["move"].shape
        for arr in self._v.values():
            arr.fill(0)
        # Cells the bots write this tick: [rows, agents] mask, rebuilt at each launch from env_active.
        self._written = np.zeros((n_rows, n_agents), dtype=np.bool_)
        self._team_cols = [
            (sl.start - self.row0, sl.stop - self.row0,
             slice(team_size, n_active) if team == 1 else slice(0, team_size))
            for _b, sl, team in self._jobs
        ]
        n_workers = max(1, min(int(n_workers), len(self._jobs)))
        # Round-robin over the call order spreads both PFSP pools and both sides across workers.
        groups: list[list[tuple[Any, slice, int]]] = [[] for _ in range(n_workers)]
        for i, job in enumerate(self._jobs):
            groups[i % n_workers].append(job)
        self._groups = groups
        # Workers are plain `python -c` children (not multiprocessing.spawn, which would re-run the parent's
        # __main__ script). They import only NumPy and src.bots, and run one BLAS/OpenMP thread each.
        env = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[k] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONPATH"] = os.pathsep.join([str(_REPO_ROOT), *filter(None, [os.environ.get("PYTHONPATH")])])
        # Workers ignore SIGINT from their first statement (before the slow imports): Ctrl-C reaches the whole
        # process group, and a worker that died of it would make the parent's pending wait report "worker died"
        # on top of its own KeyboardInterrupt. The parent owns shutdown (close(), or its socket closing).
        code = ("import signal; signal.signal(signal.SIGINT, signal.SIG_IGN); "
                "from src.bot_pool import _worker_entry; _worker_entry()")
        for g in groups:
            mine, theirs = socket.socketpair()
            try:
                p = subprocess.Popen(
                    [sys.executable, "-c", code, str(theirs.fileno())],
                    pass_fds=(theirs.fileno(),),
                    env=env,
                    cwd=str(_REPO_ROOT),
                )
            except BaseException:
                mine.close()
                raise
            finally:
                theirs.close()
            conn = Connection(mine.detach())
            self._conns.append(conn)
            self._procs.append(p)
            conn.send({
                "shm_name": self._shm.name,
                "size": size,
                "shapes": self._shapes,
                "offs": offs,
                "jobs": pickle.dumps(g, protocol=pickle.HIGHEST_PROTOCOL),
                "team_size": int(team_size),
                "n_active": int(n_active),
                "row0": self.row0,
            })
        deadline = time.monotonic() + max(self._timeout_s, _STARTUP_TIMEOUT_S)
        for c in self._conns:
            self._recv(c, "ready", deadline)

    @property
    def n_workers(self) -> int:
        return len(self._procs)

    def _fail(self, why: str) -> RuntimeError:
        self._broken = why
        return RuntimeError(why)

    def _check_usable(self) -> None:
        if self._closed:
            raise RuntimeError("ScriptedBotPool is closed")
        if self._broken is not None:
            raise RuntimeError(f"ScriptedBotPool is unusable after an earlier failure: {self._broken}")

    def _recv(self, conn: Any, expect: str, deadline: float) -> tuple:
        """The worker's next message, which must be ``expect``; raises if it fails, dies or misses ``deadline``.

        A dead worker closes its socket, so ``poll`` returns and ``recv`` raises EOFError at once. Only a live
        worker that is stuck (its socket stays open) runs into the deadline.
        """
        try:
            if not conn.poll(max(0.0, deadline - time.monotonic())):
                proc = self._procs[self._conns.index(conn)]
                raise self._fail(
                    f"scripted-bot worker pid {proc.pid} sent no {expect!r} reply in time "
                    f"(timeout {self._timeout_s:g} s; raise TACTISWARM_BOT_POOL_TIMEOUT_S if its bots are "
                    "legitimately that slow)"
                )
            msg = conn.recv()
        except (EOFError, OSError) as exc:
            dead = [p.pid for p in self._procs if p.poll() is not None]
            raise self._fail(f"scripted-bot worker died (dead pids {dead})") from exc
        if msg[0] == "error":
            raise self._fail(f"scripted-bot worker failed:\n{msg[1]}")
        if msg[0] != expect:
            raise self._fail(f"scripted-bot worker protocol error: expected {expect!r}, got {msg[0]!r}")
        return msg

    def reset_envs(self, done_mask: np.ndarray) -> None:
        """Queue ``bot.reset_envs(done_mask[slice])`` for every bot; workers apply it before their next act."""
        self._pending_resets.append(np.array(done_mask, dtype=bool, copy=True).reshape(-1))

    def launch(self, obs: Any, env_active: np.ndarray) -> None:
        """Copy the bots' observation rows to shared memory and start all workers on this tick.

        ``env_active[e]`` says whether env ``e``'s opponent slot is scripted this tick (training's
        ``env_opp_slot == SLOT_SCRIPTED``).
        """
        self._check_usable()
        if self._in_flight:
            raise RuntimeError("ScriptedBotPool.launch called twice without collect")
        r0, r1 = self.row0, self.row1
        v = self._v
        na = self._n_active
        for f in _OPT_OBS_FIELDS:
            src = getattr(obs, f, None)
            if f in self._opt_fields and src is None:
                raise ValueError(
                    f"ScriptedBotPool expected optional field {f!r} (present at __init__), got None at launch"
                )
            if f not in self._opt_fields and src is not None:
                raise ValueError(
                    f"ScriptedBotPool saw optional field {f!r} at launch, but it was None at __init__"
                )
        for f in self._active_obs_fields:
            src = getattr(obs, f)
            if src.ndim >= 3:  # [env, agent, ...]: bots read only their own team's agents, all < n_active
                np.copyto(v[f][:, :na], src[r0:r1, :na])
            else:
                np.copyto(v[f], src[r0:r1])
        act = np.asarray(env_active, dtype=bool)[r0:r1]
        np.copyto(v["env_active"], act)
        w = self._written
        w[:] = False
        for lo, hi, cols in self._team_cols:
            w[lo:hi, cols] = act[lo:hi, None]
        msg = ("act", self._pending_resets)
        try:
            for c in self._conns:
                c.send(msg)
        except OSError as exc:
            self._pending_resets = []
            raise self._fail(f"scripted-bot worker send failed: {exc}") from exc
        self._pending_resets = []
        self._in_flight = True

    def collect(
        self,
        move: np.ndarray,
        aim: np.ndarray,
        act: np.ndarray,
        posture: np.ndarray | None = None,
    ) -> None:
        """Wait for the workers and write the bots' actions into rows ``[row0, row1)`` of the caller's arrays."""
        self._check_usable()
        if not self._in_flight:
            raise RuntimeError("ScriptedBotPool.collect called without launch")
        deadline = time.monotonic() + self._timeout_s  # one budget for the whole tick, not one per worker
        for c in self._conns:
            self._recv(c, "ok", deadline)
        self._in_flight = False
        r0, r1 = self.row0, self.row1
        w = self._written
        np.copyto(move[r0:r1], self._v["move"], where=w)
        np.copyto(aim[r0:r1], self._v["aim"], where=w)
        np.copyto(act[r0:r1], self._v["act"], where=w)
        if posture is not None:
            np.copyto(posture[r0:r1], self._v["posture"], where=w)

    def bots(self) -> list[Any]:
        """Return copies of the bot objects as the workers hold them now (tests and debugging)."""
        self._check_usable()
        if self._in_flight:
            raise RuntimeError("collect before reading bots")
        by_id: dict[int, Any] = {}
        for g, c in zip(self._groups, self._conns):
            c.send(("get_bots",))
            got = pickle.loads(self._recv(c, "bots", time.monotonic() + self._timeout_s)[1])
            for job, b in zip(g, got):
                by_id[id(job[0])] = b
        return [by_id[id(b)] for b, _sl, _t in self._jobs]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            # A worker that failed or stopped answering will not read "close": kill at once. Otherwise all workers
            # share one grace period (not one each).
            grace = 0.0 if self._broken is not None else _CLOSE_GRACE_S
            for c in self._conns:
                try:
                    c.send(("close",))
                except OSError:
                    pass
            deadline = time.monotonic() + grace
            for p in self._procs:
                try:
                    p.wait(timeout=max(0.0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    pass
        finally:
            # Runs even when a second Ctrl-C interrupts the grace wait: workers ignore SIGINT, so a worker that
            # is still running here would otherwise outlive the parent.
            for p in self._procs:
                if p.poll() is None:
                    p.kill()
            for p in self._procs:
                p.wait()
            for c in self._conns:
                c.close()
            self._v = {}
            shm = getattr(self, "_shm", None)
            if shm is not None:
                try:
                    shm.close()
                except BufferError:  # a view is still held (e.g. by a traceback frame); unlinking still frees it
                    pass
                finally:
                    shm.unlink()

    def __enter__(self) -> "ScriptedBotPool":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter teardown
            pass
