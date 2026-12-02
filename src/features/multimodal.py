"""
Fuse SBERT text, CLIP image and genre features into one multimodal item vector.

Static fusion (used by the content baseline, hybrid MF and the ranker):
each modality is L2-normalised, weighted, concatenated, projected with PCA to
``CONTENT_DIM`` and re-normalised. Items without an image vector simply drop
that block, so every one of the 62K movies gets a comparable representation.

The two-tower model additionally learns a *gated* fusion of the raw modalities
end-to-end (see ``src/models/two_tower.py``).

Usage:
    python -m src.features.multimodal
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CONTENT_DIM, EMBEDDING_DIR, GENRES, MODALITY_WEIGHTS, PROCESSED_DIR, RANDOM_SEED
from src.utils import get_logger, l2_normalize, save_json

logger = get_logger(__name__)
GENRE_LIST = [g for g in GENRES if g != "(no genres listed)"]


def genre_matrix(items: pd.DataFrame) -> np.ndarray:
    pos = {g: j for j, g in enumerate(GENRE_LIST)}
    m = np.zeros((len(items), len(GENRE_LIST)), dtype=np.float32)
    for i, gs in enumerate(items["genres"]):
        for g in gs:
            if g in pos:
                m[i, pos[g]] = 1.0
    return m


def fuse(text: np.ndarray, image: np.ndarray, image_mask: np.ndarray, genres: np.ndarray,
         out_dim: int = CONTENT_DIM, weights: dict = MODALITY_WEIGHTS, seed: int = RANDOM_SEED) -> np.ndarray:
    from sklearn.decomposition import PCA

    blocks = [weights["text"] * l2_normalize(text)]
    if image_mask.any():
        blocks.append(weights["image"] * l2_normalize(image) * image_mask[:, None])
    blocks.append(weights["genre"] * l2_normalize(genres))
    x = np.concatenate(blocks, axis=1)
    n_comp = min(out_dim, x.shape[0] - 1, x.shape[1])
    z = PCA(n_components=n_comp, random_state=seed, svd_solver="randomized").fit_transform(x)
    if n_comp < out_dim:
        z = np.pad(z, ((0, 0), (0, out_dim - n_comp)))
    return l2_normalize(z)


def load_modalities() -> dict[str, np.ndarray]:
    items = pd.read_parquet(PROCESSED_DIR / "items.parquet")
    text = np.load(EMBEDDING_DIR / "text.npy")
    img_path = EMBEDDING_DIR / "image.npy"
    if img_path.exists():
        image = np.load(img_path)
        source = np.load(EMBEDDING_DIR / "image_source.npy")
    else:
        logger.warning("No image embeddings found - fusing text + genres only")
        image, source = np.zeros((len(items), 512), np.float32), np.zeros(len(items), np.int8)
    return {"text": text, "image": image, "image_mask": (source > 0).astype(np.float32),
            "genres": genre_matrix(items)}


def main() -> np.ndarray:
    m = load_modalities()
    content = fuse(m["text"], m["image"], m["image_mask"], m["genres"])
    np.save(EMBEDDING_DIR / "genres.npy", m["genres"])
    np.save(EMBEDDING_DIR / "content.npy", content)
    save_json({"dim": int(content.shape[1]), "image_coverage": float(m["image_mask"].mean()),
               "weights": MODALITY_WEIGHTS}, EMBEDDING_DIR / "content_meta.json")
    logger.info("Saved fused multimodal content vectors %s", content.shape)
    return content


if __name__ == "__main__":
    main()
