#!/bin/bash
set -e
python -m src.models.matrix_factorization
python -m src.features.text_embeddings
python -m src.features.image_embeddings
python -m src.models.two_tower
python -m src.models.lightgcn
