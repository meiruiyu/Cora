"""Language-model backends. Cora only needs `generate(messages) -> str`.

* ollama  - local open-source model served by Ollama (default; runs in Docker, no API key)
* hf      - Hugging Face transformers (+ optional LoRA adapter) for GPUs / notebooks
* openai  - any OpenAI-compatible API, used for the commercial baseline
* scripted - canned replies, used in tests and the offline demo
"""

from __future__ import annotations

import os
from typing import Callable, Protocol

import httpx

Message = dict[str, str]


class LLM(Protocol):
    name: str

    def generate(self, messages: list[Message]) -> str: ...


class OllamaLLM:
    def __init__(self, model: str, host: str = "http://localhost:11434", num_ctx: int = 8192,
                 timeout: float = 300.0):
        self.model, self.host, self.num_ctx = model, host.rstrip("/"), num_ctx
        self.name = f"ollama:{model}"
        self._client = httpx.Client(timeout=timeout)

    def generate(self, messages: list[Message]) -> str:
        r = self._client.post(f"{self.host}/api/chat", json={
            "model": self.model, "messages": messages, "stream": False,
            "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": 400, "repeat_penalty": 1.1,
                        "stop": ["\nCustomer:", "<|im_end|>"]},
            "keep_alive": "30m",
        })
        r.raise_for_status()
        return r.json()["message"]["content"]

    def ready(self) -> bool:
        try:
            r = self._client.get(f"{self.host}/api/tags", timeout=3)
            names = {m["name"] for m in r.json().get("models", [])}
            return self.model in names or f"{self.model}:latest" in names
        except Exception:  # noqa: BLE001
            return False


class OpenAICompatibleLLM:
    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1", api_key: str | None = None,
                 timeout: float = 120.0):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.name = f"openai:{model}"
        self._client = httpx.Client(timeout=timeout)

    def generate(self, messages: list[Message]) -> str:
        r = self._client.post(f"{self.base_url}/chat/completions",
                              headers={"Authorization": f"Bearer {self.api_key}"},
                              json={"model": self.model, "messages": messages, "temperature": 0,
                                    "max_tokens": 512})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""

    def ready(self) -> bool:
        return bool(self.api_key)


class HFLLM:
    """transformers backend; imports torch lazily so the API image stays small."""

    def __init__(self, model: str, adapter: str | None = None, max_new_tokens: int = 512):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = f"hf:{model}" + (f"+{adapter}" if adapter else "")
        self.tok = AutoTokenizer.from_pretrained(model)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype, device_map="auto")
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def generate(self, messages: list[Message]) -> str:
        import torch

        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

    def ready(self) -> bool:
        return True


class ScriptedLLM:
    """Returns replies from a list, or from a function of the conversation."""

    def __init__(self, replies: list[str] | Callable[[list[Message]], str]):
        self.name = "scripted"
        self._replies = replies
        self._i = 0

    def generate(self, messages: list[Message]) -> str:
        if callable(self._replies):
            return self._replies(messages)
        reply = self._replies[min(self._i, len(self._replies) - 1)]
        self._i += 1
        return reply

    def ready(self) -> bool:
        return True


def llm_from_env() -> LLM:
    backend = os.getenv("CORA_BACKEND", "ollama").lower()
    if backend == "ollama":
        return OllamaLLM(os.getenv("CORA_MODEL", "cora"), os.getenv("OLLAMA_HOST", "http://localhost:11434"),
                         int(os.getenv("CORA_NUM_CTX", "8192")))
    if backend == "openai":
        return OpenAICompatibleLLM(os.getenv("CORA_MODEL", "gpt-4o-mini"),
                                   os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    if backend == "hf":
        return HFLLM(os.getenv("CORA_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"), os.getenv("CORA_ADAPTER") or None)
    raise ValueError(f"Unknown CORA_BACKEND={backend}")
