# CineSense API: numpy + FAISS inference, no torch in the image.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 WEB_CONCURRENCY=1
# Lean memory for small Docker VMs: concurrency comes from async requests, not per-call threads,
# and Arrow's default pool keeps freed Parquet buffers reserved.
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ARROW_DEFAULT_MEMORY_POOL=system
WORKDIR /app

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src ./src
# Model artifacts are produced by the training pipeline and mounted at /app/artifacts; the entrypoint
# copies them onto the container's disk and memory-maps them (see src/serving/docker_entry.py).
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=120s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["python", "-m", "src.serving.docker_entry"]
