#!/usr/bin/env bash
# Container entrypoint: start the local model server (Ollama), make sure the
# "cora" model exists (in the background, so the API answers immediately and
# /health reports when the model is ready), then start FastAPI on port 8000.
set -u
export OLLAMA_HOST=${OLLAMA_HOST:-http://127.0.0.1:11434}

ollama serve >/tmp/ollama.log 2>&1 &
for i in $(seq 1 60); do ollama list >/dev/null 2>&1 && break; sleep 1; done

(bash /app/scripts/prepare_model.sh > /tmp/prepare_model.log 2>&1 \
  || echo "[cora] model setup failed - see /tmp/prepare_model.log") &

cd /app
exec uvicorn api.main:app --host 0.0.0.0 --port "${PORT:-8000}"
