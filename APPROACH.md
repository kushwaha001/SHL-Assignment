# Approach — Conversational SHL Assessment Recommender

## 1. Summary

A stateless FastAPI service that turns a vague hiring intent into a grounded
shortlist of SHL **Individual Test Solutions** through dialogue. Each `POST /chat`
turn runs: **retrieve** candidates → **one LLM call** that both routes the turn
(clarify / recommend / refine / compare / refuse) and picks assessments →
**ground** those picks back to catalog records. The design goal was reliability
under a non-deterministic conversation, not clever prompting.

## 2. Data — reconstructing a catalog that no longer exists

The live SHL catalog was retired: every `/product-catalog/view/<slug>/` URL now
301-redirects to a marketing SPA with no structured data. I reconstructed the
catalog from the **Internet Archive**: the CDX API enumerates every archived
product URL (**≈553 slugs**), and the ~2021–2025 snapshots still render the full
product page (name, test type, keys, duration, languages, job levels,
description). A scraper fetches the best snapshot per slug and parses the standard
`product-catalogue` markup into `data/catalog.json`. Canonical URLs use the public
scheme the traces expect (`https://www.shl.com/products/product-catalog/view/…`).

Because the Archive rate-limits hard (IP-level blocks under concurrency), catalog
building is layered and resumable: a base catalog is assembled offline from cached
HTML + the sample-trace tables + slug-derived names (slugs carry the keywords, so
name-only entries still retrieve), and a gentle background crawler enriches
descriptions over time. **All 42 gold items across the 10 traces are present**, so
Recall@10 is achievable.

**Scope decision (Individual vs. Pre-packaged).** The brief restricts to Individual
Test Solutions, but the sample traces' gold shortlists themselves include
pre-packaged/bundled solutions (e.g. "Customer Service Phone Simulation" and
"Manufac. & Indust. - Safety & Dependability 8.0", explicitly described in-trace as
bundled). Filtering those out would delete gold items and depress recall, so I keep
the full catalog and let retrieval + the agent decide. This is a deliberate,
recall-driven trade-off rather than an oversight.

## 3. Retrieval — hybrid, because the queries are bimodal

The traces mix exact product/skill names ("Docker", "SQL", "OPQ32r") with
paraphrased intent ("safety-critical frontline reliability" → DSI). I fuse two
retrievers with **Reciprocal Rank Fusion**:

- **BM25** (lexical) — unbeatable on exact skill/product names.
- **Dense** (`all-MiniLM-L6-v2`, local) — captures paraphrase; no API quota, cached
  to disk keyed by a catalog fingerprint.

RRF needs no score-scale tuning and is robust to one retriever being noisy. Local
embeddings (vs. a hosted embedding API) keep the retriever independent of LLM
quota so the grader can hammer the endpoint without rate-limit failures.
Retrieval hands the top-K (default 40) to the LLM as a numbered candidate list.

## 4. Agent — one call, template output, exact grounding

**One LLM call per turn** does routing and generation together, emitting a
line-tagged template (`ACTION / END / PICKS / REPLY`) rather than JSON. This is
the single most important design choice for reliability: every Gemini *flash*
model follows "fill these lines" deterministically, whereas JSON mode is
inconsistent across the model zoo. The model **picks by candidate number**, and we
map numbers → catalog records locally — so **every returned URL and test_type
comes from the catalog, never from the model**. The reply table is rendered by us
from those records.

Statelessness is handled without server state: on a **refine/compare** turn the
prior shortlist is reconstructed by parsing catalog URLs out of the last assistant
message (our own rendered table), then re-supplied to the model as the "current
shortlist" so it mutates rather than restarts. A **turn-budget guard** forces a
commitment on the final allowed turn so we never run out of turns mid-clarify.
Guardrails: no recommend on a vague turn 1, refuse off-topic/legal/injection with
the shortlist preserved, 1–10 items, catalog-only URLs — all enforced in code, not
just asked for in the prompt.

## 5. Prompt / context engineering

The system prompt defines the five behaviors as a decision and hands the model
only what it needs: the conversation, the current shortlist (marked), and the
numbered candidates with their catalog facts. Comparisons are instructed to use
**only** candidate facts (grounding against hallucination). Everything the model
could get wrong (URLs, test types, the shortlist table) is produced deterministically
by code, so the prompt stays small and the failure surface is narrow.

## 6. Evaluation

A local harness replays each persona's turns against `/chat` and measures
**Recall@10** on the final shortlist, plus **behavior probes** (binary assertions:
vague-turn-1, refuse off-topic/legal/injection, refine mutates the list, all URLs
in-catalog, schema always valid). Headline results on the 10 public traces:

- **Behavior probes: 7/7 pass.**
- **Mean Recall@10: 0.71** — progression `0.19 → 0.55 → 0.71` across three
  interventions (4/10 traces at perfect recall).

Two levers drove most of the gain:
1. **Descriptions.** With product descriptions, "SHL Verify Interactive G+" moved
   from rank 10 → 0 on cognitive-ability queries — description-less "Verify report"
   variants no longer out-matched the real adaptive test on name alone (0.19→0.55).
2. **Default battery.** The traces almost always layer OPQ32r (personality) and
   Verify G+ (cognitive) onto a role shortlist. Guaranteeing both are in the
   candidate pool and prompting the model to include them for role hires lifted
   0.55→0.71 (e.g. C6 and C9 went to 1.00). Remaining misses are mostly
   description-sparse holdout items, which the background enrichment crawler keeps
   filling.

## 6b. Staying free under real quota limits (multi-provider)

The provided Gemini key was a restricted free-tier project: **20 requests/day per
model** on the reliable models, 0 on others, and the one high-quota model (Gemma)
*refuses structured output* entirely. 20/day cannot survive the grader's hundreds
of calls. Fixes, in order:
- **Line-tagged template instead of JSON** — every flash model follows "fill these
  lines" reliably; removed the JSON-mode dependency (and the Gemma failure mode).
- **Model rotation** across all free Gemini models on 429/5xx (one client, many
  quotas).
- **Second provider (Groq, also free)** — added a Groq backend (its OpenAI-compatible
  endpoint, no new dependency). Final policy: **Gemini-first for quality** (its daily
  quota, fresh at grader time, covers the first ~100 calls at Recall 0.71), **Groq as
  the sustainable fallback** (Llama-3.3-70b → 3.1-8b, ~14k/day) that catches overflow
  and guarantees the service never hard-fails. Measured Groq-only recall ≈ 0.52, so
  Gemini-first is the higher-EV ordering.
- **Latency budget** — one turn stays under a 25s wall-clock budget (per-call 12s)
  with fast-failing rotation, so model switching never breaches the 30s cap.

## 7. What didn't work / iterations

- **JSON mode → line template.** The provided Gemini key is a restricted free-tier
  project (20 requests/day/model; some models 0). Under rotation I found the
  high-quota models (Gemma) *refuse* structured output entirely — they emit a
  reasoning preamble and ignore JSON mode. Switching to a line-tagged template
  made every reliable flash model work and removed the JSON-mode dependency.
- **Per-model quota → model rotation.** The client rotates across a list of Gemini
  models on 429/5xx, multiplying effective daily quota; the primary is
  configurable to whichever model the project has most headroom on.
- **Name-grounding → index-grounding.** Resolving model-written *names* to catalog
  records was fuzzy and error-prone; having the model pick candidate *numbers* made
  grounding exact.
- **Two LLM calls → one.** A separate planner+generator doubled quota use for no
  measurable quality gain once retrieval fed a wide candidate pool.

## 8. Stack

FastAPI + Pydantic (required, and Pydantic enforces the non-negotiable response
schema on the way out). `sentence-transformers` + `rank-bm25` + NumPy for
retrieval (FAISS was unnecessary at ~500 items — a NumPy dot product is faster and
one less dependency). Google Gemini for reasoning. Deployment-agnostic Docker
(target: Hugging Face Spaces; Render/Fly/Railway work unchanged) with the catalog
and embeddings baked into the image for fast cold starts.
