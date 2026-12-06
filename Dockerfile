# Cora API + local open-source model in one container. No API keys needed.
#   docker build -t cora .
#   docker run -p 8000:8000 cora        ->  http://localhost:8000  (docs at /docs)
FROM ollama/ollama:latest

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 \
    CORA_BACKEND=ollama CORA_MODEL=cora OLLAMA_HOST=http://127.0.0.1:11434
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY cora ./cora
COPY api ./api
COPY data/retail ./data/retail
COPY models/MODEL ./models/MODEL
COPY scripts/start.sh scripts/prepare_model.sh ./scripts/

# Download the model at build time so the container answers right away.
# (If this step fails, the container downloads the model when it starts.)
ARG CORA_BASE_MODEL=""
RUN (ollama serve >/tmp/ollama.log 2>&1 &) && sleep 5 && \
    CORA_BASE_MODEL="$CORA_BASE_MODEL" bash scripts/prepare_model.sh || echo "model will be pulled at runtime"

EXPOSE 8000
ENTRYPOINT ["bash", "/app/scripts/start.sh"]
