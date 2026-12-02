#!/bin/bash
# Weeks 2-5: features, models, serving artifacts, FAISS index and ranker.
set -euo pipefail
python -m src.features.text_embeddings --backend sbert
python -m src.features.image_embeddings --backend clip
python -m src.features.multimodal
python -m src.models.matrix_factorization          # also writes the cold-start RMSE report
python -m src.models.two_tower
python -m src.models.lightgcn --epochs "${LIGHTGCN_EPOCHS:-10}" ${LIGHTGCN_STEPS:+--steps-per-epoch $LIGHTGCN_STEPS}
python -m src.recommender --export
python -m src.retrieval.faiss_index --build
python -m src.models.ranker
