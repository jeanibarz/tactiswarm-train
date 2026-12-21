"""Standalone functional smoke test for the public TactiSwarm training mirror."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from sim.contract import MAX_AGENTS, MAX_PER_TEAM, SELF_OBS_DIM, TSMutatorSpec
from sim.env import TactiSwarmVecEnv, load_lib
from src.bots import make_bot
from src.model import TactiSwarmAgent

REPO_ROOT = Path(__file__).resolve().parent.parent


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    return env


def test_abi_and_param_invariants() -> None:
    # load_lib() verifies exact C/Python ABI struct sizes and version match.
    load_lib()
    assert ctypes.sizeof(TSMutatorSpec) == 64
    assert SELF_OBS_DIM >= 50
    agent = TactiSwarmAgent()
    assert agent.count_parameters() <= 850_000


def test_vec_env_rollout_smoke() -> None:
    n_envs = 2
    team_size = 5
    env = TactiSwarmVecEnv(n_envs=n_envs, auto_reset=True)
    try:
        obs = env.reset(seeds=42)
        bot_t = make_bot("tactical", seed=1)
        bot_ct = make_bot("rush", seed=2)
        move = np.zeros((n_envs, MAX_AGENTS), dtype=np.int32)
        aim = np.zeros((n_envs, MAX_AGENTS), dtype=np.int32)
        stance = np.zeros((n_envs, MAX_AGENTS), dtype=np.int32)
        for _ in range(20):
            m0, a0, s0 = bot_t.act(obs, team=0, team_size=team_size)
            m1, a1, s1 = bot_ct.act(obs, team=1, team_size=team_size)
            move[:, :team_size] = m0
            aim[:, :team_size] = a0
            stance[:, :team_size] = s0
            move[:, MAX_PER_TEAM : MAX_PER_TEAM + team_size] = m1
            aim[:, MAX_PER_TEAM : MAX_PER_TEAM + team_size] = a1
            stance[:, MAX_PER_TEAM : MAX_PER_TEAM + team_size] = s1
            obs, rew, done = env.step(move, aim, stance)
        assert obs.self_obs.shape == (n_envs, MAX_AGENTS, SELF_OBS_DIM)
        assert rew.shape[0] == n_envs
        assert done.shape == (n_envs,)
    finally:
        env.close()


def test_cli_train_and_eval_smoke(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    eval_out = tmp_path / "eval_s23.json"
    env = _cpu_env()

    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "--run-name",
            "smoke_gate",
            "--out-dir",
            str(runs_dir),
            "--device",
            "cpu",
            "--n-envs",
            "2",
            "--rollout-len",
            "8",
            "--total-steps",
            "32",
            "--critic-warmup-updates",
            "1",
            "--eval-every",
            "0",
        ],
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )

    ckpt = runs_dir / "smoke_gate" / "latest.pt"
    assert ckpt.is_file(), f"missing checkpoint {ckpt}"

    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.eval_v2",
            str(ckpt),
            "--seed",
            "23",
            "--episodes",
            "2",
            "--sections",
            "bots",
            "--device",
            "cpu",
            "--out",
            str(eval_out),
        ],
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )

    payload = json.loads(eval_out.read_text(encoding="utf-8"))
    assert isinstance(payload, dict) and payload, "eval JSON must be a non-empty object"
