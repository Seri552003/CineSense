.PHONY: install data train evaluate report serve redis load-test load-test-docker frontend test demo docker retrain clean-demo

PY ?= python
DEMO_HOME ?= /tmp/cinesense_demo

install:            ## Python + frontend dependencies
	$(PY) -m pip install -r requirements.txt
	cd frontend && npm install

data:               ## Download ML-25M, preprocess, TMDB metadata, split
	bash scripts/build_dataset.sh

train:              ## Embeddings, MF, two-tower, LightGCN, FAISS, ranker
	bash scripts/train_pipeline.sh

evaluate:           ## NDCG/recall, cold-start RMSE, latency benchmark, docs/evaluation_report.md
	bash scripts/run_evaluation.sh

report:
	$(PY) -m src.evaluation.report

redis:
	docker run -d --rm --name cinesense-redis -p 6379:6379 redis:7-alpine

serve:              ## API on :8000
	uvicorn src.serving.main:app --host 0.0.0.0 --port 8000 --workers 4 --backlog 8192 --no-access-log

load-test:          ## 5,000 concurrent connections against a running API
	ulimit -n 65535; $(PY) -m src.evaluation.load_test --concurrency 5000 --requests 100000 --explain
	$(PY) -m src.evaluation.report

load-test-docker:   ## same load test, run inside the API container (Docker Desktop on Windows/macOS)
	docker compose exec api python -m src.evaluation.load_test --concurrency 5000 --requests 100000 --explain --processes 2
	$(PY) -m src.evaluation.report

frontend:
	cd frontend && npm run dev

test:
	$(PY) -m pytest -q

demo:               ## Whole pipeline on synthetic MovieLens-format data (no downloads), then serve it
	CINESENSE_HOME=$(DEMO_HOME) $(PY) -m src.pipeline --synthetic --fast
	CINESENSE_HOME=$(DEMO_HOME) uvicorn src.serving.main:app --port 8000

retrain:            ## Fold logged feedback into the data and retrain
	$(PY) -m src.serving.export_feedback
	$(PY) -m src.data.split
	bash scripts/train_pipeline.sh

docker:
	docker compose up --build

clean-demo:
	rm -rf $(DEMO_HOME)
