---
title: SHL Assessment Recommender
emoji: 🧭
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# SHL Conversational Assessment Recommender

A stateless FastAPI service that takes a recruiter from a vague hiring intent
("I'm hiring a Java developer") to a grounded shortlist of **SHL Individual Test
Solutions** through dialogue. It clarifies when the request is vague, recommends
when it has enough context, refines an existing shortlist on the fly, compares
assessments using catalog facts, and refuses anything out of scope.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Readiness probe → `{"status": "ok"}` (HTTP 200) |
| `POST` | `/chat` | Stateless turn: takes full history, returns the next reply + optional shortlist |

### `POST /chat` contract

```jsonc
// request
{ "messages": [ {"role": "user", "content": "Hiring a Java developer"}, ... ] }

// response  (schema is fixed — the evaluator depends on it)
{
  "reply": "Got it. Here are 5 assessments ...",
  "recommendations": [
    {"name": "Core Java (Advanced Level) (New)", "url": "https://www.shl.com/...", "test_type": "K"}
  ],
  "end_of_conversation": false
}
```

`recommendations` is empty while clarifying or refusing, and holds 1–10 items once
the agent commits to a shortlist.

## Architecture

```
POST /chat  ──►  Agent (stateless)
                   │
                   ├─ Planner (LLM, cheap model): clarify | recommend | refine | compare | refuse
                   │        └─ also distills a retrieval query from the whole conversation
                   │
                   ├─ Hybrid Retrieval:  BM25 (lexical) ⊕ dense embeddings  ──RRF──►  top-K candidates
                   │
                   └─ Grounded Generator (LLM): picks 1–10 candidates by NAME
                            └─ names resolved back to catalog records → URLs/test_type are never hallucinated
```

- **Catalog** (`data/catalog.json`) — reconstructed from the Internet Archive
  (the live SHL catalog was retired in 2026). ~500 Individual Test Solutions with
  name, URL, test type, keys, duration, languages, job levels, and description.
- **Retrieval** — hybrid lexical + dense, fused with Reciprocal Rank Fusion, so
  exact skill names ("Docker", "SQL") and paraphrased intent both retrieve well.
- **Grounding** — the LLM only ever emits product *names*; the service maps them
  to catalog records, guaranteeing every returned URL comes from the catalog.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows;  source .venv/bin/activate on *nix
pip install -r requirements.txt
cp .env.example .env              # then set GEMINI_API_KEY
```

Build the catalog + embedding index (one-time; both are cached under `data/`):

```bash
python -m scraper.scrape_catalog  # writes data/catalog.json
python -c "from app.retrieval import get_retriever; get_retriever().warmup()"
```

## Run

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
# GET  http://localhost:8000/health
# POST http://localhost:8000/chat
```

## Evaluate

```bash
python -m eval.run_eval               # Recall@10 (scripted replay) + behavior probes
python -m eval.run_eval --probes-only
python -m eval.run_eval --traces C1,C9
```

## Deploy

Deployment-agnostic `Dockerfile` (catalog + embeddings baked in, embedding model
pre-downloaded). Target: **Hugging Face Spaces (Docker)**; Render/Fly/Railway work
unchanged. The container respects the platform `$PORT`.

## Configuration

All tunables live in `.env` (see `.env.example`): Gemini models, embedding model,
retrieval `top_k` / RRF constant, turn cap, and per-call timeout.
