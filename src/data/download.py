"""
Download and unpack the MovieLens 25M dataset.

Usage:
    python -m src.data.download
"""

import logging
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from src.config import MOVIELENS_DIR_NAME, MOVIELENS_URL, MOVIELENS_ZIP_NAME, RAW_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def download_file(url: str, dest: Path, chunk_size: int = 8192) -> None:
    """Stream a file to disk with a progress bar, skipping if already present."""
    if dest.exists():
        logger.info("File already exists, skipping download: %s", dest)
        return

    logger.info("Downloading %s -> %s", url, dest)
    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))

    with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
        for chunk in response.iter_content(chunk_size=chunk_size):
            f.write(chunk)
            bar.update(len(chunk))


def unzip_file(zip_path: Path, extract_to: Path) -> None:
    """Extract the archive if it hasn't been extracted already."""
    marker = extract_to / MOVIELENS_DIR_NAME
    if marker.exists():
        logger.info("Already extracted, skipping: %s", marker)
        return

    logger.info("Extracting %s -> %s", zip_path, extract_to)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)


def main() -> None:
    zip_path = RAW_DIR / MOVIELENS_ZIP_NAME
    download_file(MOVIELENS_URL, zip_path)
    unzip_file(zip_path, RAW_DIR)
    logger.info("MovieLens 25M ready at %s", RAW_DIR / MOVIELENS_DIR_NAME)


if __name__ == "__main__":
    main()
