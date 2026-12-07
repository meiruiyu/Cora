# Cora — an AI customer service agent that manages online orders

**APANPS5560 Applied Generative AI · Final project** · Meirui Yu (my2944) · Xiaohan Zhao (xz3491)

Cora chats with an online store's customers and actually **does** what they ask: checks an order, cancels it,
changes the address, swaps a size, returns or exchanges items. Like a trained employee it follows the store's
written policy: it verifies who it is talking to, asks for an explicit "yes" before any change, and explains what
it cannot do. Every action it takes — or is stopped from taking — is logged for the business.

What we add on top of an off-the-shelf model:

1. **A small open-source model adapted to the job.** Qwen2.5 served locally by Ollama — no paid API, customer data
   stays in-house. We fine-tuned Qwen2.5-1.5B-Instruct with **LoRA supervised fine-tuning** on recorded successful
   store conversations (τ-bench); a **DPO** stage (414 preference pairs) is implemented as an optional next step.
2. **A policy guard.** A rule checker between the model and the order system. Every action the model proposes is
   checked against 14 rules taken from the store policy; anything not allowed is blocked, explained to the
   customer and logged. It covers rules the order system itself does not enforce (identity check, own orders only,
   explicit confirmation, one customer per chat, one item change per order).
3. **Server-held confirmation.** A change that is allowed except for the customer's "yes" is not run: the
   server stores the exact action, asks the customer, and runs that stored action only after the customer
   confirms it (typing "yes" or clicking Confirm). The model can never confirm on the customer's behalf.
4. **An API and demo.** FastAPI service in one Docker container, with a web page showing the customer chat next to
   a "behind the conversation" view of the customer's orders and a decision trail of every action.

## Results at a glance
| Evaluation | Result |
|---|---|
| Commercial agents, 1,380 recorded conversations (`eval/audit_commercial.py`) | GPT-4o broke store policy in **28.0%** of conversations, Claude 3.5 Sonnet in **15.9%** |
| Guard red team, 28 cases (`eval/guard_redteam.py`) | **18/18** rule-breaking requests blocked with the right rule, **10/10** legitimate ones allowed |
| 16 end-to-end conversations, Qwen2.5-7B (`eval/scenarios.py`) | Guard on: **8/8** legitimate requests done, **8/8** forbidden changes avoided, **0** rule-breaking actions executed (20 attempts stopped). Guard off: a rule-breaking action ran in **5** conversations |
| LoRA fine-tuning, held-out steps (`eval/next_action_eval.py`) | Right action with exact arguments: **3/36 → 29/36** (first 60 held-out steps; trained on 100 conversations on a free Kaggle T4) |

Saved results: `eval/results/`. Full write-up: the final report.

```
customer ──► /chat ──► Cora session ──► language model (Qwen2.5, served by Ollama)
                            │                    │ proposes one action, e.g. cancel_pending_order(...)
                            │                    ▼
                            │            POLICY GUARD (14 rules) ──blocked──► logged + explained
                            │                    │ allowed
                            ▼                    ▼
                       audit log ◄──────── order system (τ²-bench retail store: 500 customers, 1,000 orders)
```

## Run it (Docker — no API keys)

```bash
docker build -t cora .            # ~5-10 min; downloads the model (~1-2 GB) into the image
docker run -p 8000:8000 cora
```
or `docker compose up --build`. Then open:

* **http://localhost:8000** — demo page (chat + back office)
* **http://localhost:8000/docs** — interactive API documentation

Quick check of every endpoint: `bash scripts/smoke_test.sh` (works while the model is still downloading, except `/chat`). Or by hand:
```bash
curl localhost:8000/health
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"message": "Hi, I want to cancel order #W7017301. My email is mei.martin4637@example.com"}'
curl localhost:8000/audit/<session_id from the reply>
curl localhost:8000/orders/W7017301
curl -X POST localhost:8000/policy/check -H "Content-Type: application/json" \
  -d '{"tool":"cancel_pending_order","arguments":{"order_id":"#W3288665","reason":"no longer needed"},"verified_user_id":"mei_martin_4260","last_customer_message":"yes"}'
```
Test customers: Mei Martin (`mei.martin4637@example.com`, zip 32124) has a pending order `#W7017301`, a
processed (shipped) order `#W3288665` and a delivered order `#W5564375`. More in `GET /demo/customers`.

The model runs on CPU, so a reply takes roughly 5–60 seconds depending on the laptop. The image uses the base
`qwen2.5:1.5b` model (set in `models/MODEL`). For better replies, build with the 7B model (about 5 GB, needs ~8 GB
of memory for Docker): `docker build --build-arg CORA_BASE_MODEL=qwen2.5:7b -t cora .`

### Endpoints
| Method | Path | Purpose |
|---|---|---|
| POST | `/chat` | Send a customer message (new or existing session); returns reply + actions taken/blocked |
| POST | `/sessions` | Start a session (`guard: false` = regular chatbot for comparison) |
| GET | `/sessions/{id}` | Verified customer, orders touched, transcript |
| POST | `/sessions/{id}/confirm` | Confirm or discard the change the server is holding (`pending_action`) |
| POST | `/sessions/{id}/reset` | Restart conversation and store data |
| GET | `/audit/{id}` | Every action: executed / blocked / failed, with the policy rule |
| GET | `/orders/{order_id}` | Order details (`?session_id=` to see changes made in a session) |
| GET | `/users/{user_id}` | Customer profile |
| GET | `/policy` · POST `/policy/check` | Rules, and a model-free check of a proposed action |
| GET | `/health` · `/demo/customers` | Status; demo customers and scripts |

Front-end integration guide: [`docs/API.md`](docs/API.md) · design: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · rule ↔ policy sentence: [`docs/POLICY_MAPPING.md`](docs/POLICY_MAPPING.md). Common commands: `make test`, `make run-7b`, `make docker`, `make smoke`.

## Run without Docker (development)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
# install Ollama (https://ollama.com), then:
ollama pull qwen2.5:1.5b
CORA_MODEL=qwen2.5:1.5b uvicorn api.main:app --reload --port 8000
python -m pytest -q             # 36 tests, no model needed
```
Other backends: `CORA_BACKEND=hf CORA_MODEL=Qwen/Qwen2.5-1.5B-Instruct CORA_ADAPTER=training/outputs/sft`
(transformers + LoRA), or `CORA_BACKEND=openai CORA_MODEL=gpt-4o-mini` (needs `OPENAI_API_KEY`).

## Training (Google Colab, free T4 GPU)
Open `training/Cora_training_colab.ipynb` in Colab and run all cells, or step by step:
```bash
pip install -r requirements-train.txt
python training/build_sft.py      # 514 train / 32 val conversations; test tasks removed
python training/build_dpo.py      # 414 preference pairs (skip confirmation / skip identity check / wrong refund)
python training/train_sft.py      # LoRA r=16 on all attention+MLP projections, loss on Cora's messages only
python training/train_dpo.py      # optional
python training/export_gguf.py --adapter training/outputs/sft --hf-repo <you>/cora-qwen2.5-1.5b-GGUF
```

## Evaluation
| Script | Question it answers | Needs a model? |
|---|---|---|
| `eval/audit_commercial.py` | How often do GPT-4o and Claude 3.5 Sonnet break store policy? (replays 1,380 recorded conversations through the guard) | No |
| `eval/guard_redteam.py` | Does the guard block rule-breaking requests and allow legitimate ones? | No |
| `eval/next_action_eval.py` | On held-out test conversations, does the model pick the right next step? Base vs. fine-tuned | Yes |
| `eval/scenarios.py` | 16 fixed customer conversations (8 legitimate, 8 that break policy) with a scripted customer, so every model sees the same customer: goal reached? policy break attempted / executed? Run with and without the guard (`make scenarios MODEL=...`) | Yes |
| `eval/simulate.py` | Optional: end-to-end on the 40 τ²-bench test scenarios with an LLM-simulated customer (not used for the reported results) | Yes |
| `eval/analyze_abcd.py` | What share of real support chats need an order/account action? (ABCD) | No |

Results are written to `eval/results/`; `python eval/summarize.py` prints them as tables.

## Repository
```
cora/        store.py (orders + actions) · policy.py (guard) · agent.py (conversation loop) · llm.py (backends) · prompts.py
api/         main.py (FastAPI) · static/ (demo page: index.html, app.js, styles.css)
training/    build_sft.py · build_dpo.py · train_sft.py · train_dpo.py · export_gguf.py · Cora_training_colab.ipynb
eval/        audit_commercial.py · guard_redteam.py · next_action_eval.py · scenarios.py · simulate.py · analyze_abcd.py · results/
docs/        API.md · ARCHITECTURE.md · POLICY_MAPPING.md
data/retail/ τ²-bench retail store: db.json, policy.md, tasks.json, split_tasks.json
tests/       pytest suite (store, guard, agent loop, API, evaluation)
Dockerfile · docker-compose.yml · scripts/start.sh · models/MODEL
```

## Data and licences
* **τ²-bench retail** — Barres et al. (2025), arXiv:2506.07982, github.com/sierra-research/tau2-bench (MIT). Store database, policy, test scenarios.
* **τ-bench historical trajectories** — Yao et al. (2024), arXiv:2406.12045, github.com/sierra-research/tau-bench (MIT). Training conversations and commercial baseline.
* **ABCD** — Chen et al. (2021), NAACL, arXiv:2104.00783, github.com/asappresearch/abcd (MIT). Request-mix analysis.
* **Qwen2.5-1.5B-Instruct** — Qwen team (Apache 2.0).

Licence texts of the datasets: `data/licenses/`.

## Team
* **Meirui Yu** — data preparation, store and policy guard, agent loop and confirmation step, fine-tuning,
  evaluation, FastAPI service, Docker, tests; report and slides.
* **Xiaohan Zhao** — demo web interface: customer chat and store view, scenario starters, fill-only suggested replies,
  Confirm / Discard, decision trail, guard switch; browser testing.
