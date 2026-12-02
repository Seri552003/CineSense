#!/bin/bash
# Offline ranking metrics, retrieval latency benchmark, report generation, unit tests.
# The load test needs a running API:  python -m src.evaluation.load_test --concurrency 5000
set -euo pipefail
python -m src.evaluation.offline_eval
python -m src.evaluation.benchmark_latency
python -m src.evaluation.report
pytest -q tests/
