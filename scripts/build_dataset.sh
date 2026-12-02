#!/bin/bash
# Week 1: download MovieLens 25M, clean it, fetch TMDB metadata, build the chronological split.
set -euo pipefail
python -m src.data.download
python -m src.data.preprocess
python -m src.data.tmdb_client          # needs TMDB_API_KEY in .env (cached + resumable)
python -m src.data.split "$@"           # e.g. --sample-users 20000 for a quick run
