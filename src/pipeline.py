"""
Run the full CineSense pipeline end to end.

    data split -> SBERT/CLIP features -> multimodal fusion -> MF (cold-start) ->
    two-tower -> LightGCN -> serving artifacts -> FAISS HNSW -> ranker ->
    offline eval -> latency benchmark -> report

Real data (after ``python -m src.data.download && python -m src.data.preprocess
&& python -m src.data.tmdb_client``)::

    python -m src.pipeline

Offline smoke test on synthetic MovieLens-shaped data (no downloads)::

    CINESENSE_HOME=/tmp/cinesense_demo python -m src.pipeline --synthetic --fast
"""

from __future__ import annotations

import argparse

from src.utils import get_logger, timer

logger = get_logger("pipeline")


def run(synthetic: bool = False, fast: bool = False, sample_users: int | None = None,
        text_backend: str = "auto", image_backend: str = "clip", skip_eval: bool = False,
        synthetic_users: int = 2000, synthetic_movies: int = 3000) -> None:
    from src.data import preprocess, split, synthetic as synth
    from src.evaluation import benchmark_latency, offline_eval, report
    from src.features import image_embeddings, multimodal, text_embeddings
    from src.models import lightgcn, matrix_factorization, ranker, two_tower
    from src.recommender import export_serving_artifacts
    from src.retrieval import faiss_index

    if synthetic:
        text_backend, image_backend = "tfidf", "none"
        with timer(logger, "synthetic data"):
            synth.main(synthetic_users, synthetic_movies)
            preprocess.main()

    ep = (lambda full, quick: quick if fast else full)  # noqa: E731
    with timer(logger, "split"):
        split.main(sample_users)
    with timer(logger, "text embeddings"):
        text_embeddings.main(text_backend)
    with timer(logger, "image embeddings"):
        image_embeddings.main(image_backend)
    with timer(logger, "multimodal fusion"):
        multimodal.main()
    with timer(logger, "matrix factorisation + cold-start"):
        matrix_factorization.main(epochs=ep(8, 4))
    with timer(logger, "two-tower"):
        two_tower.train(epochs=ep(3, 3), batch_size=ep(4096, 1024))
    with timer(logger, "LightGCN"):
        lightgcn.train(epochs=ep(10, 4), steps_per_epoch=ep(None, 40), batch_size=ep(8192, 2048))
    with timer(logger, "serving artifacts"):
        export_serving_artifacts()
    with timer(logger, "FAISS HNSW"):
        faiss_index.main()
    with timer(logger, "ranker"):
        ranker.train(epochs=ep(15, 15))
    if not skip_eval:
        with timer(logger, "offline evaluation"):
            offline_eval.main(max_users=ep(10000, 2000))
        with timer(logger, "latency benchmark"):
            benchmark_latency.main(n_queries=ep(2000, 500))
    report.main()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true", help="generate synthetic MovieLens-format data first")
    p.add_argument("--fast", action="store_true", help="few epochs - for smoke tests")
    p.add_argument("--sample-users", type=int, default=None)
    p.add_argument("--text-backend", default="auto", choices=["auto", "sbert", "tfidf"])
    p.add_argument("--image-backend", default="clip", choices=["clip", "none"])
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--synthetic-users", type=int, default=2000)
    p.add_argument("--synthetic-movies", type=int, default=3000)
    a = p.parse_args()
    run(a.synthetic, a.fast, a.sample_users, a.text_backend, a.image_backend, a.skip_eval,
        a.synthetic_users, a.synthetic_movies)
