#!/usr/bin/env bash
# Create the Ollama model "cora" from the model named in models/MODEL
# (our fine-tuned GGUF on Hugging Face, or the base Qwen2.5 model).
# Falls back to the base model if the fine-tuned one cannot be downloaded.
set -u
FALLBACK="qwen2.5:1.5b"
BASE="${CORA_BASE_MODEL:-$(grep -v '^#' /app/models/MODEL | head -1 | tr -d '[:space:]')}"
BASE="${BASE:-$FALLBACK}"

if ollama list 2>/dev/null | grep -q '^cora:'; then
  echo "[cora] model 'cora' already present"; exit 0
fi
echo "[cora] pulling $BASE"
if ! ollama pull "$BASE"; then
  echo "[cora] could not pull $BASE - falling back to $FALLBACK"
  BASE="$FALLBACK"; ollama pull "$BASE" || exit 1
fi
cat > /tmp/Modelfile <<MF
FROM $BASE
PARAMETER num_ctx 8192
PARAMETER temperature 0
PARAMETER stop <|im_end|>
PARAMETER stop <|endoftext|>
MF
ollama create cora -f /tmp/Modelfile && echo "$BASE" > /root/.ollama/cora_base.txt
