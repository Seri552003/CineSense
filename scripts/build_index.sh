#!/bin/bash
set -euo pipefail
python -m src.retrieval.faiss_index --build
