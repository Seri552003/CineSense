"""
Container entrypoint: copy the model artifacts off the host bind mount onto the
container's own disk, then exec uvicorn.

On Docker Desktop (Windows/macOS) a bind-mounted host folder is slow to page
from, so memory-mapping it directly thrashes, while loading every array into
each worker's RAM gets the container OOM-killed on an 8 GB laptop. Local copies
are memory-mapped instead: the page cache is shared by all workers and, unlike
anonymous memory, the kernel can reclaim it under pressure.

    COPY_ARTIFACTS=0      serve straight from /app/artifacts (e.g. on a Linux host)
    WEB_CONCURRENCY=N     uvicorn workers (default 1)
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

SRC = Path("/app/artifacts")
LOCAL_HOME = Path(os.getenv("LOCAL_HOME", "/srv/cinesense"))


def stage_artifacts(env: dict) -> None:
    dst = LOCAL_HOME / "artifacts"
    dst.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for name in ("serving", "faiss_index"):
        if (SRC / name).is_dir():
            shutil.rmtree(dst / name, ignore_errors=True)
            shutil.copytree(SRC / name, dst / name)
    reports = dst / "reports"
    if not reports.exists():
        (SRC / "reports").mkdir(parents=True, exist_ok=True)
        reports.symlink_to(SRC / "reports")  # reports still land in the host folder
    env["CINESENSE_HOME"] = str(LOCAL_HOME)
    print(f"[entrypoint] staged model artifacts in {dst} ({time.time() - t0:.0f}s)", flush=True)


def main() -> None:
    env = dict(os.environ)
    if env.get("COPY_ARTIFACTS", "1") == "1" and (SRC / "serving").is_dir():
        stage_artifacts(env)
    args = ["uvicorn", "src.serving.main:app", "--host", "0.0.0.0", "--port", "8000",
            "--workers", env.get("WEB_CONCURRENCY", "1"), "--backlog", "8192", "--no-access-log"]
    os.execvpe(args[0], args, env)


if __name__ == "__main__":
    main()
