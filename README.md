# tactiswarm-train — Tactical Swarm RL Training & Eval Kit

Headless C99/OpenMP (+ optional CUDA) **3v3–12v12 tactical shooter RL training and Seed-23 evaluation harness** powering the AI squads showcased at [jean-ibarz.com/tactiswarm](https://www.jean-ibarz.com/tactiswarm/).

This repository intentionally contains only the **training, simulation, scripted bots, and evaluation components**. The 2.5D web viewer, broadcast/commentary stack, and internal tooling remain private.

## Quickstart

```bash
git clone https://github.com/jeanibarz/tactiswarm-train.git
cd tactiswarm-train
uv sync --python 3.12
make -C sim
OMP_NUM_THREADS=1 uv run pytest -q tests/test_smoke.py
```

## Train a Squad

CPU smoke run:

```bash
uv run python -m src.train --run-name smoke_cpu --device cpu \
  --n-envs 8 --rollout-len 32 --total-steps 20000 --eval-every 0
```

GPU self-play run (RTX 3090, 5M steps):

```bash
uv run python -m src.train --run-name my_squad \
  --n-envs 256 --total-steps 5000000 --amp
```

## Honest Evaluation (Seed-23 vs Scripted Bots)

```bash
uv run python -m src.eval_v2 runs/my_squad/latest.pt \
  --preset confirm --out runs/my_squad/eval_s23.json
```

## Repository Layout

- `sim/` — Bit-deterministic C99/OpenMP (+ optional CUDA) tactical simulation engine & Python ctypes contract
- `src/train.py` — MAPPO + CTDE + Factorized Mini-JEPA + PFSP self-play trainer
- `src/eval_v2.py` — Seed-23 evaluation harness vs scripted bots & ablations
- `src/model.py` — `TactiSwarmAgent`, `CTDECritic`, checkpoint save/load
- `src/bots.py` — Honest-view scripted baselines (`rush`, `hold`, `tactical`, etc.)
- `docs/mechanics-guide.md` — Engine mechanics & `TS_RULE_*` flag reference
- `tests/test_smoke.py` — Standalone build, ABI, rollout, train & eval smoke test

## Security Notice

Only load `.pt` checkpoints you trained locally or explicitly trust: `src/model.py:load_checkpoint()` uses `torch.load(..., weights_only=False)`.

Optional experimental flags referencing private research modules (`--semantic-coef`, `--ldcb-proposer`, `--vlm-tactical-coach`) are not bundled in this public training mirror.
