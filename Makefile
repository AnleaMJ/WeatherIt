export XLA_PYTHON_CLIENT_PREALLOCATE=false

PYTHON ?= python
PYTEST ?= $(PYTHON) -m pytest

.PHONY: test-phase1 smoke-nio test-phase2 infer-wnc-dev infer-cloudie run-eval test-phase34 build-bundle test-phase5

test-phase1:
	$(PYTEST) tests/test_aligner.py -v

smoke-nio:
	$(PYTHON) -m src.data.aligner --config configs/nio_storms.yaml --smoke

test-phase2:
	XLA_PYTHON_CLIENT_PREALLOCATE=false $(PYTEST) tests/test_wnc_runner.py -v

infer-wnc-dev:
	XLA_PYTHON_CLIENT_PREALLOCATE=false $(PYTHON) -m src.models.wnc_mini_runner --config configs/models.yaml --storms configs/nio_storms.yaml --out data/outputs/wnc_mini_ensembles.parquet --members 10 --dry-run-synthetic

infer-cloudie:
	$(PYTHON) -m src.models.cloudie_runner --config configs/models.yaml --crops-dir data/crops --sensor insat3d --out data/outputs/cloudie_insat3d.parquet
	$(PYTHON) -m src.models.cloudie_runner --config configs/models.yaml --crops-dir data/crops --sensor satweave --out data/outputs/cloudie_satweave.parquet

run-eval:
	$(PYTHON) -m src.pipeline.run_eval --config configs/conformal.yaml --out-dir data/outputs --fig-dir figures

test-phase34:
	$(PYTEST) tests/test_phase34.py -v

build-bundle:
	$(PYTHON) -m src.pipeline.build_demo_bundle

test-phase5:
	$(PYTEST) tests/test_phase5.py -v
