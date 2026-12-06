# Architecture

**The model proposes; the policy guard decides; the customer confirms.**

```
customer ──► POST /chat ──► CoraSession (cora/agent.py)
                                │  conversation so far
                                ▼
                     language model (cora/llm.py: Ollama | HF + LoRA | OpenAI-compatible)
                                │  one action, e.g. <tool_call>{"name": "cancel_pending_order", ...}</tool_call>
                                ▼
                     PolicyGuard.check (cora/policy.py, 14 rules)
              ┌─────────────────┼──────────────────────────┐
         blocked          allowed except the            allowed
   (rule + reason sent    customer's "yes"                  │
    back to the model)          │                           ▼
                        held by the server:          Store (cora/store.py, τ²-bench retail
                        pending_action, asks the      data, one copy per session)
                        customer; on "yes" /                ▲
                        POST /sessions/{id}/confirm         │
                        the stored action runs ─────────────┘
                                │
   every proposal, block, hold, confirmation and execution ──► audit log (GET /audit/{id})
```

## Components

| File | Responsibility |
|---|---|
| `cora/store.py` | The simulated store (500 customers, 1,000 orders, 50 products) and its 16 actions, ported from τ²-bench. Each session gets its own copy. |
| `cora/policy.py` | `PolicyGuard`: 14 rules from the store policy (see `POLICY_MAPPING.md`). Keeps per-conversation state: verified customer, last customer message, Cora's last reply, orders locked after an item change. |
| `cora/agent.py` | `CoraSession`: the loop (up to 8 model steps per customer message), held changes (`pending_action`), guard-driven replies after repeated blocked attempts, the audit log. |
| `cora/llm.py` | Model back ends behind one `generate(messages) -> str` interface. |
| `cora/prompts.py` | System prompt (role + full policy + tool schemas + one worked example) and the `<tool_call>` / `<tool_response>` text format shared by training and serving. |
| `api/main.py` | FastAPI: `/chat`, `/sessions`, `/sessions/{id}/confirm`, `/audit`, `/orders`, `/users`, `/policy`, `/policy/check`, `/health`, `/demo/customers`. |
| `api/static/` | Demo web page (front end). |
| `training/` | Data building (SFT, DPO pairs), LoRA SFT, DPO, GGUF export, Colab notebook. |
| `eval/` | Commercial-agent audit, guard red-team, next-step accuracy, end-to-end scenarios/simulation, ABCD request mix. |

## Why three layers

1. **Fine-tuned model** - knows the store's workflow (verify, look up, list the change, act). Probabilistic.
2. **Policy guard** - deterministic; a rule that can be checked mechanically is never broken, whatever the model does.
3. **Server-held confirmation** - a change runs only after the customer confirms *that exact change*; the model cannot confirm for the customer, and a confirmation is refused if the order changed in between.

## Deployment

One Docker image (`Dockerfile`): Ollama serves the model on CPU inside the container, FastAPI serves the API and page on port 8000. The model named in `models/MODEL` is downloaded at build time (fallback: base `qwen2.5:1.5b`). No API keys.
