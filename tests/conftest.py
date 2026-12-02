"""
Test fixtures.

``CINESENSE_HOME`` is pointed at a temp directory *before* ``src.config`` is
imported, so tests never touch real data. The ``pipeline`` fixture runs the
whole pipeline once per session on a tiny synthetic MovieLens-format dataset.
"""

import os
import tempfile

os.environ.setdefault("CINESENSE_HOME", tempfile.mkdtemp(prefix="cinesense_test_"))
os.environ["GROQ_API_KEY"] = ""  # never call a real LLM from tests
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def pipeline():
    pytest.importorskip("torch")
    from src.pipeline import run

    run(synthetic=True, fast=True, synthetic_users=400, synthetic_movies=600)
    from src import config

    return config
