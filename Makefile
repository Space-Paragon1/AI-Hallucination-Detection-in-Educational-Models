# Hallucination Guard — common tasks. `make help` lists them.
PY ?= $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)
NPM ?= npm

.DEFAULT_GOAL := help
.PHONY: help setup lint test test-fast api web dev smoke benchmark featurize baseline train evaluate report reproduce retrain processbench eval-real eval-ineq eval-values eval-trig eval-cond eval-matrix eval-identity eval-school teacher-status eval-teacher up down clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-11s\033[0m %s\n", $$1, $$2}'

PYTHON ?= python3

setup: ## Create .venv (Python 3.10+; e.g. make setup PYTHON=python3.12) and install all dependencies
	@$(PYTHON) -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Python 3.10+ is required; run: make setup PYTHON=python3.12")'
	[ -x .venv/bin/python ] || $(PYTHON) -m venv .venv
	.venv/bin/pip install -q -r requirements-dev.txt
	cd frontend && $(NPM) ci --no-audit --no-fund

lint: ## Ruff (Python) and ESLint (frontend)
	$(PY) -m ruff check backend experiments tests
	cd frontend && $(NPM) run lint

test: ## All tests: pytest (with coverage) and vitest
	$(PY) -m pytest --cov=backend --cov-report=term-missing:skip-covered
	cd frontend && $(NPM) test

test-fast: ## Backend tests, skipping the slow process-pool test
	$(PY) -m pytest -q -m "not slow"

api: ## Run the API with auto-reload on http://localhost:8000 (docs at /docs)
	$(PY) -m uvicorn backend.app.main:app --reload --port 8000

web: ## Run the UI dev server on http://localhost:5173 (proxies the API)
	cd frontend && $(NPM) run dev

smoke: ## Score one wrong answer against a running API
	curl -s -X POST http://localhost:8000/v1/score -H "Content-Type: application/json" \
	  -d '{"question":"Solve for x: 2x + 5 = 17","model_answer":"2x = 12 -> x = 5","student_level":"Algebra I"}' \
	  | $(PY) -m json.tool

# ---- research pipeline (results in experiments/results, report in docs/results.md) ----
benchmark: ## Regenerate HG-Bench (deterministic, seed 2026)
	$(PY) -m experiments.benchmark.generate

featurize: ## Run verification over every split (cached by verifier code hash)
	$(PY) -m experiments.featurize

baseline: ## Rebuild the v0.2 baseline from git history and score the held-out splits
	$(PY) -m experiments.baselines.legacy_v02

train: featurize processbench ## Train + calibrate the risk model and its review section -> backend/models/risk_model.json
	$(PY) -m experiments.train

evaluate: ## Evaluate all systems on test / test_ood / challenge -> experiments/results/metrics.json
	$(PY) -m experiments.evaluate

report: ## Render docs/results.md and figures
	$(PY) -m experiments.report

reproduce: benchmark featurize baseline train evaluate report ## Everything, from data to report

retrain: ## Fold teacher feedback into a candidate model (add PROMOTE=1 to deploy it)
	$(PY) -m experiments.retrain_from_feedback $(if $(PROMOTE),--promote,)

processbench: ## Download ProcessBench (real LLM solutions, expert labels) at a pinned revision
	$(PY) -m experiments.external.processbench

eval-real: processbench ## Evaluate on ProcessBench dev (SPLIT=pb_test for the held-out split)
	$(PY) -m experiments.external.eval_processbench --split $(or $(SPLIT),pb_dev)

eval-ineq: ## Regenerate the inequality set and evaluate on its dev split
	$(PY) -m experiments.benchmark.inequalities
	$(PY) -m experiments.external.eval_processbench --split ineq_dev

eval-values: ## Regenerate the value-problem set and evaluate on its dev split
	$(PY) -m experiments.benchmark.values
	$(PY) -m experiments.external.eval_processbench --split value_dev

eval-trig: ## Regenerate the trigonometric-equation set and evaluate on its dev split
	$(PY) -m experiments.benchmark.trig
	$(PY) -m experiments.external.eval_processbench --split trig_dev

eval-cond: ## Regenerate the systems / integer-conditions set and evaluate on its dev split
	$(PY) -m experiments.benchmark.conditions
	$(PY) -m experiments.external.eval_processbench --split cond_dev

eval-matrix: ## Regenerate the matrix set and evaluate on its dev split
	$(PY) -m experiments.benchmark.matrices
	$(PY) -m experiments.external.eval_processbench --split matrix_dev

eval-identity: ## Regenerate the proofs-of-identities set and evaluate on its dev split
	$(PY) -m experiments.benchmark.identities
	$(PY) -m experiments.external.eval_processbench --split identity_dev

eval-school: ## Regenerate the school-question set and evaluate on its dev split
	$(PY) -m experiments.benchmark.school
	$(PY) -m experiments.external.eval_processbench --split school_dev

teacher-status: ## Teacher labelling: pool, batches, labels and the last agreement figures
	$(PY) -m experiments.teacher status

eval-teacher: ## Build the teacher-labelled splits from data/teacher/labels and evaluate on dev
	$(PY) -m experiments.teacher build
	$(PY) -m experiments.external.eval_processbench --split teacher_dev
	$(PY) -m experiments.streaming_eval --split teacher_dev

# ---- containers ----
up: ## docker compose: UI on :8080, API on :8000
	docker compose up --build -d

down: ## Stop the containers
	docker compose down

clean: ## Remove caches and build output (keeps data, model and results)
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov experiments/cache frontend/dist
	find . -name __pycache__ -type d -prune -not -path './.venv/*' -exec rm -rf {} +
