#!/bin/bash
set -e
python -m src.data.download
python -m src.data.preprocess
