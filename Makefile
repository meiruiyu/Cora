# Common tasks.  Usage: make test | make run | make run-7b | make docker | make smoke | make eval-offline
PY ?= python

install:
	$(PY) -m pip install -r requirements-dev.txt

test:
	$(PY) -m pytest -q

run:            # needs Ollama with qwen2.5:1.5b pulled
	CORA_MODEL=qwen2.5:1.5b $(PY) -m uvicorn api.main:app --port 8000

run-7b:
	CORA_MODEL=qwen2.5:7b $(PY) -m uvicorn api.main:app --port 8000

docker:
	docker build -t cora . && docker run --rm -p 8000:8000 cora

smoke:          # query every endpoint of a running server
	bash scripts/smoke_test.sh http://localhost:8000

eval-offline:   # evaluations that need no model
	$(PY) eval/guard_redteam.py
	$(PY) eval/audit_commercial.py
	$(PY) eval/analyze_abcd.py
	$(PY) eval/summarize.py

.PHONY: install test run run-7b docker smoke eval-offline
