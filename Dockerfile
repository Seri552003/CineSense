# CineSense API: numpy + FAISS inference, no torch in the image.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 WEB_CONCURRENCY=4
WORKDIR /app

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src ./src
# Model artifacts are produced by the training pipeline and mounted at /app/artifacts.
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["sh", "-c", "uvicorn src.serving.main:app --host 0.0.0.0 --port 8000 --workers ${WEB_CONCURRENCY} --backlog 8192 --no-access-log"]
