.PHONY: build cuda test train-smoke clean

build:
	$(MAKE) -C sim

cuda:
	$(MAKE) -C sim cuda

test: build
	OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run pytest -q tests/test_smoke.py

train-smoke: build
	uv run python -m src.train --run-name smoke_cpu --device cpu --n-envs 4 --rollout-len 16 --total-steps 256 --eval-every 0

clean:
	$(MAKE) -C sim clean
