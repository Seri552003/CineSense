"""
CLIP poster embeddings for every movie (Week 3).

1. Download TMDB posters (``poster_path`` from the TMDB cache) to
   ``data/external/posters/{tmdbId}.jpg`` with a thread pool (skips existing).
2. Encode posters with CLIP ViT-B/32's image tower (512-d, L2-normalised).
3. Movies with no poster get CLIP's *text* embedding of a poster-style caption
   instead - CLIP aligns both towers in one space, so every item still has an
   image-space vector. ``image_source.npy`` records 1=poster, 2=caption, 0=none.

Usage:
    python -m src.features.image_embeddings [--backend clip|none] [--skip-download]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from src.config import CLIP_DIM, CLIP_MODEL_NAME, EMBEDDING_DIR, POSTER_DIR, PROCESSED_DIR, TMDB_IMAGE_BASE_URL
from src.utils import get_logger, l2_normalize, save_json

logger = get_logger(__name__)


def poster_file(tmdb_id) -> Path:
    return POSTER_DIR / f"{int(tmdb_id)}.jpg"


def download_posters(items: pd.DataFrame, workers: int = 16) -> int:
    POSTER_DIR.mkdir(parents=True, exist_ok=True)
    todo = items.dropna(subset=["poster_path", "tmdbId"])
    todo = todo[[not poster_file(t).exists() for t in todo["tmdbId"]]]
    if todo.empty:
        return 0
    session = requests.Session()

    def fetch(row) -> bool:
        try:
            r = session.get(TMDB_IMAGE_BASE_URL + row.poster_path, timeout=15)
            r.raise_for_status()
            poster_file(row.tmdbId).write_bytes(r.content)
            return True
        except requests.RequestException:
            return False

    with ThreadPoolExecutor(workers) as pool:
        ok = sum(tqdm(pool.map(fetch, todo.itertuples(index=False)), total=len(todo), desc="posters"))
    logger.info("Downloaded %d/%d posters", ok, len(todo))
    return ok


def caption(row) -> str:
    genres = ", ".join(row.genres) if len(row.genres) else "feature"
    return f"a movie poster for {row.clean_title}, a {genres} film"


def _features(out):
    """transformers <5 returns the projected embedding as a tensor; >=5 returns an output
    object whose ``pooler_output`` holds the projected embedding."""
    return out if hasattr(out, "cpu") else out.pooler_output


def encode_clip(items: pd.DataFrame, batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(device).eval()
    proc = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)

    emb = np.zeros((len(items), CLIP_DIM), dtype=np.float32)
    source = np.zeros(len(items), dtype=np.int8)
    has_poster = np.array([pd.notna(t) and poster_file(t).exists() for t in items["tmdbId"]])

    poster_rows = np.where(has_poster)[0]
    for start in tqdm(range(0, len(poster_rows), batch_size), desc="CLIP images"):
        idx = poster_rows[start:start + batch_size]
        images, keep = [], []
        for i in idx:
            try:
                images.append(Image.open(poster_file(items.iloc[i]["tmdbId"])).convert("RGB"))
                keep.append(i)
            except OSError:
                continue
        if not images:
            continue
        with torch.no_grad():
            feats = _features(model.get_image_features(**proc(images=images, return_tensors="pt").to(device)))
        emb[keep] = feats.cpu().numpy()
        source[keep] = 1

    text_rows = np.where(source == 0)[0]
    for start in tqdm(range(0, len(text_rows), batch_size * 4), desc="CLIP captions"):
        idx = text_rows[start:start + batch_size * 4]
        caps = [caption(items.iloc[i]) for i in idx]
        with torch.no_grad():
            inputs = proc(text=caps, return_tensors="pt", padding=True, truncation=True).to(device)
            feats = _features(model.get_text_features(**inputs))
        emb[idx] = feats.cpu().numpy()
        source[idx] = 2

    return l2_normalize(emb), source


def main(backend: str = "clip", skip_download: bool = False) -> np.ndarray:
    items = pd.read_parquet(PROCESSED_DIR / "items.parquet")
    if backend == "none":
        logger.warning("Image backend 'none': image modality disabled (zeros)")
        emb, source = np.zeros((len(items), CLIP_DIM), dtype=np.float32), np.zeros(len(items), dtype=np.int8)
    else:
        if not skip_download:
            download_posters(items)
        emb, source = encode_clip(items)
    np.save(EMBEDDING_DIR / "image.npy", emb)
    np.save(EMBEDDING_DIR / "image_source.npy", source)
    save_json({"backend": backend, "posters": int((source == 1).sum()), "captions": int((source == 2).sum()),
               "missing": int((source == 0).sum())}, EMBEDDING_DIR / "image_meta.json")
    logger.info("Saved image embeddings %s (posters=%d, captions=%d)", emb.shape, (source == 1).sum(), (source == 2).sum())
    return emb


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["clip", "none"], default="clip")
    p.add_argument("--skip-download", action="store_true")
    a = p.parse_args()
    main(a.backend, a.skip_download)
