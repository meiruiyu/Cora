#!/usr/bin/env bash
# Container entrypoint: start the local model server (Ollama), make sure the
# "cora" model exists, then start the FastAPI server on port 8000.
set -u
export OLLAMA_HOST=${OLLAMA_HOST:-http://127.0.0.1:11434}

ollama serve >/tmp/ollama.log 2>&1 &
for i in $(seq 1 60); do ollama list >/dev/null 2>&1 && break; sleep 1; done

bash /app/scripts/prepare_model.sh || echo "[cora] model setup failed - see /health; API still starting"

cd /app
exec uvicorn api.main:app --host 0.0.0.0 --port "${PORT:-8000}"
