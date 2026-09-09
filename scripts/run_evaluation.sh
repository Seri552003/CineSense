#!/bin/bash
set -e
python -m src.evaluation.benchmark_latency
pytest tests/
