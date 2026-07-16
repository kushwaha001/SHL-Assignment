# Architecture & Internal Working — SHL Conversational Assessment Recommender

> A teaching-oriented walkthrough. For each component we cover **what it does**, **how it works
> internally**, and **why this approach was chosen over the alternatives**. Read it top to bottom
> once; after that it doubles as a reference.

---

## 0. The one-paragraph mental model

The system is a **Retrieval-Augmented Generation (RAG)** agent behind a **stateless HTTP API**.
A recruiter sends the *entire* conversation on every `POST /chat`. For each turn the service does three
things in order: **(1) Retrieve** a set of candidate assessments from a local index, **(2) Reason**
with one Large-Language-Model (LLM) call that both *decides what kind of turn this is* and *picks
candidates by number*, and **(3) Ground** those numbers back into real catalog records so the URLs it
returns are guaranteed to be real. Everything else (the catalog, the guardrails, the fallbacks) exists
to make those three steps reliable when the conversation is unpredictable.

---

## 1. High-level component diagram

```
                                   ┌──────────────────────────────────────────────┐
   HTTP client / SHL grader        │                FastAPI app (main.py)          │
   ───────────────────────────────▶│  GET /health   → {"status":"ok"}              │
   POST /chat {messages:[...]}      │  GET /         → chat UI (static/index.html)  │
                                    │  POST /chat    → Agent.respond(messages)      │
                                    └───────────────┬──────────────────────────────┘
                                                    │ (Pydantic-validated request)
                                                    ▼
                          ┌───────────────────────────────────────────────┐
                          │                 Agent (agent.py)               │
                          │  ┌─────────────────────────────────────────┐  │
                          │  │ 1. Deterministic gates (bare-role → clarify) │
                          │  │ 2. Reconstruct prior shortlist from history  │
                          │  │ 3. Build candidate pool                     │
                          │  │ 4. One LLM call (route + select)            │
                          │  │ 5. Ground picks → catalog records           │
                          │  │ 6. Render reply + recommendations           │
                          │  └─────────────────────────────────────────┘  │
                          └───┬───────────────┬───────────────┬───────────┘
                              │               │               │
             ┌────────────────▼──┐  ┌─────────▼────────┐  ┌───▼───────────────┐
             │ HybridRetriever   │  │ FamilyIndex      │  │ LLMClient         │
             │ (retrieval.py)    │  │ (relationships.py)│  │ (llm.py)          │
             │ BM25 ⊕ dense ⊕RRF │  │ instrument→report │  │ multi-provider    │
             └───────┬───────────┘  └──────────────────┘  │ failover + budget │
                     │                                     └───┬───────────────┘
             ┌───────▼───────────┐                            │
             │ Catalog (catalog.py)                           │ Gemini SDK / Groq HTTP
             │ 556 products, in-memory                        ▼
             │ resolve/lookup    │                     External LLM providers
             └───────┬───────────┘
                     │ loads
             ┌───────▼───────────┐        (built offline, once)
             │ data/catalog.json │◀──── scraper/ (Wayback reconstruction)
             │ data/embeddings.npy│◀──── retrieval.warmup()
             └───────────────────┘
```

The dotted, offline half (the `scraper/`) runs on a developer machine to *produce* `catalog.json`;
the online half (the `app/`) only ever *reads* it.

---

## 2. Module-by-module breakdown

### 2.1 `app/config.py` — typed configuration (the "single source of truth" pattern)

Every tunable (model names, API keys, `top_k`, RRF constant, turn cap, timeouts) is read **once** from
environment variables into a frozen `Settings` dataclass. Importing `settings` anywhere gives the same
validated object.

*Why a central config object instead of scattered `os.getenv` calls?* Because configuration then has a
**single, testable surface**, and you can compute derived values in one place. The most important
derived value is the **provider rotation**:

```python
@property
def provider_rotation(self) -> list[tuple[str, str]]:
    gemini = [("gemini", m) for m in self.gemini_model_list] if self.gemini_api_key else []
    groq   = [("groq", m.strip()) for m in self.groq_models.split(",") if m.strip()] if self.groq_api_key else []
    if _get("LLM_PRIMARY_PROVIDER", "gemini").lower() == "groq":
        return groq + gemini
    return gemini + groq
```

This returns an ordered list of `(provider, model)` pairs. The order *is* the failover policy, and it
is data, not code — so changing the policy is a one-line env change.

### 2.2 `app/schemas.py` — the API contract (schema-first / "contract-first" design)

Pydantic models define the request and the **non-negotiable** response shape
`{reply, recommendations:[{name,url,test_type}], end_of_conversation}`. Validation runs at the FastAPI
boundary, so a malformed body is *structurally impossible* to emit. A validator also hard-caps
`recommendations` to 10 items — the assignment's upper bound — regardless of what the agent produces.

*Why enforce the schema in a library instead of by hand?* The assignment says "deviating breaks the
evaluator." Hand-built dicts drift; a typed contract cannot. This turns a "must-remember" into a
"cannot-forget."

### 2.3 `app/catalog.py` — the in-memory corpus + name resolution

Loads `catalog.json` into `Product` dataclasses and builds three lookup dictionaries: by slug, by URL,
and by *normalized* name. It exposes `resolve(name)` which maps an imperfect name to a real record via
exact → normalized → fuzzy (`difflib.SequenceMatcher`). It is wrapped in an LRU-cached singleton
`get_catalog()` so the ~556-item corpus is parsed exactly once per process.

*Note:* the agent no longer relies on `resolve()` for grounding (it uses indices, see §4.3) — but the
resolver remains the safety net and is what the fallback path uses.

### 2.4 `app/retrieval.py` — hybrid retrieval (the heart of the "R" in RAG). See §3.

### 2.5 `app/relationships.py` — the catalog knowledge graph. See §3.5.

### 2.6 `app/llm.py` — the multi-provider LLM abstraction. See §5.

### 2.7 `app/prompts.py` — the system prompt and the template contract. See §6.

### 2.8 `app/agent.py` — the orchestrator / state machine. See §4.

### 2.9 `app/main.py` — the HTTP layer

FastAPI app with a **lifespan** context manager that warms the retriever at startup (builds/loads the
index) so the first real request is fast; a root `/` serving a small chat UI; `/health`; and `/chat`
wrapped in a try/except that *always* returns a schema-valid body even on an unexpected error.

---

## 3. Retrieval, in depth

### 3.1 The problem: queries are bimodal

Studying the ten sample conversations, two very different query shapes appear:

* **Lexical / exact:** "Docker", "SQL", "OPQ32r", "Excel". The user names the thing.
* **Semantic / paraphrastic:** "safety-critical frontline reliability", "senior leadership benchmark".
  The user describes the *need*, and the matching product's name shares no words with the query.

No single retriever is good at both. So we run two and fuse them.

### 3.2 Sparse retrieval: BM25 (the lexical half)

`rank_bm25.BM25Okapi` scores a document against a query using the **BM25** ranking function — the
standard evolution of TF-IDF. Intuitively, for each query term it rewards documents where the term is
**frequent** (term frequency) but discounts terms that are **common across the whole corpus** (inverse
document frequency), and it **saturates** term frequency (the 20th occurrence of "java" barely adds
over the 5th) and **normalizes for document length** (a long description is not automatically more
relevant). The formula per term *t* in query *q* against document *d*:

```
score(d, t) = IDF(t) · ( f(t,d) · (k1 + 1) ) / ( f(t,d) + k1 · (1 - b + b · |d|/avgdl) )
```

where `f(t,d)` is term frequency, `|d|` document length, `avgdl` the average, and `k1`, `b` tuning
constants. **Why BM25 and not plain keyword search?** Keyword search is all-or-nothing; BM25 gives a
graded, length-aware relevance that ranks "Docker (New)" above a page that merely mentions docker in
passing. It is unbeatable when the user types the exact product/skill name — which our slugs preserve.

### 3.3 Dense retrieval: a bi-encoder (the semantic half)

We embed both the corpus and the query with a **bi-encoder** (Sentence-Transformers,
`all-MiniLM-L6-v2`). A bi-encoder is a transformer that maps a whole sentence to a single fixed-length
vector such that *semantically similar* texts land near each other. "Dependability and safety" and
"reliability, never cutting corners" end up close even with zero shared words, which is exactly the
paraphrase case BM25 misses.

We **L2-normalize** every vector, so the dot product equals the **cosine similarity** — the cosine of
the angle between vectors, a magnitude-independent similarity in `[-1, 1]`:

```python
q = model.encode([query], normalize_embeddings=True)[0]
return self._embeddings @ q     # matrix·vector = cosine score for all 556 products at once
```

**Why a *bi*-encoder and not a *cross*-encoder?** A cross-encoder (which jointly encodes query+document)
is more accurate but must run the transformer once *per document per query* — 556 forward passes per
turn, far too slow inside a 30-second budget. A bi-encoder encodes the corpus **once, offline**, and at
query time does a single encode + one matrix multiply. It trades a little accuracy for a massive
latency win, and the fusion below recovers most of the accuracy.

**Why compute embeddings *locally* and not via an embedding API?** Because a hosted embedding API shares
the same rate limits as the chat LLM. Keeping embeddings local means retrieval can **never** be
rate-limited while grading — the retriever is always available even when the LLM quota is exhausted.

### 3.4 Fusion: Reciprocal Rank Fusion (RRF)

Now we have two score arrays on incompatible scales (BM25 scores can be 0–30; cosine is −1–1). Naively
adding them lets one dominate. **RRF** sidesteps this entirely by throwing away the raw scores and using
only the **rank** each item got from each retriever:

```
RRF(item) = Σ over retrievers  1 / (k + rank_in_that_retriever)
```

with `k = 60` (a standard constant that dampens the influence of very top ranks so a single retriever
can't monopolize the result). Our implementation:

```python
for arr in (bm25, dense):
    order = np.argsort(-arr)              # indices sorted best→worst
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(order))  # invert to get each item's rank
    scores += 1.0 / (rrf_k + ranks + 1)   # accumulate reciprocal-rank contribution
top_idx = np.argsort(-scores)[:top_k]
```

**Why RRF over a weighted score sum?** A weighted sum needs per-corpus tuning of the weight *and*
score normalization, and it is fragile when one retriever occasionally returns garbage scores. RRF is
**parameter-light, scale-free, and robust**: an item ranked well by *either* retriever floats up; an
item ranked poorly by both sinks. It is the same technique search engines use to blend heterogeneous
rankers.

**Why not FAISS / a vector database?** FAISS shines at *millions* of vectors via approximate nearest
neighbour. At 556 vectors, an **exact** brute-force `embeddings @ q` is a sub-millisecond NumPy call —
faster than building and querying a FAISS index, with one fewer dependency and zero approximation
error. Choosing the simpler tool at this scale is a deliberate engineering call, not a shortcut.

### 3.5 Knowledge-graph expansion (raising the ceiling)

We discovered (via the coverage metric, see doc 2) that ~26% of "gold" assessments never even reached
the candidate pool — many were **reports tied to an instrument** (OPQ32r → *OPQ Leadership Report*,
*Universal Competency Report*). Similarity retrieval surfaced the instrument but dropped its reports.

`FamilyIndex` builds a tiny **domain knowledge graph** purely from product names: it groups products by
shared **instrument acronym** (OPQ, GSA, DSI, MQ, SVAR…) and by shared **name stem** ("global skills",
"sales transformation"). At query time the agent expands the retrieved set with the *siblings* of what
was retrieved:

```python
for p in self.family.expand(pool, limit=12):   # add report/variant siblings
    ...
```

This is **candidate-set expansion** driven by an ontology rather than by similarity, and it is free (no
LLM, pure lexical). It lifted pool coverage 0.74 → 0.79 and fixed the recurring OPQ-report misses.

### 3.6 The embedding cache (fast, correct startup)

Embeddings are expensive to compute (a transformer forward pass over 556 docs). We cache them to
`data/embeddings.npy`, keyed by a **fingerprint** = SHA-256 of (model name + product count + every
search document). On startup, if the fingerprint matches, we `np.load` in milliseconds; if the catalog
changed, the fingerprint changes and we transparently rebuild. This is *content-addressed caching*: the
cache can never be silently stale.

---

## 4. The agent: a turn as a state machine

`Agent.respond(messages)` is the whole brain. Walk it as a pipeline; each stage can short-circuit.

### 4.1 Stage 0 — trivial guards

Empty history → a greeting. This keeps the very first probe well-defined.

### 4.2 Stage 1 — reconstruct state from the transcript (statelessness)

The service stores **nothing** between calls, yet "refine" needs the previous shortlist. The trick:
every time we recommend, we render a Markdown table *containing the catalog URLs* into the reply. So to
recover the prior shortlist we just parse those URLs back out of the most recent assistant message:

```python
_VIEW_URL_RE = re.compile(r"/products/product-catalog/view/([a-z0-9\-]+)/", re.I)
slugs = _VIEW_URL_RE.findall(assistant_message.content)
prior = [catalog.get_by_slug(s) for s in slugs]
```

The response payload **is** the serialized conversation state. This is why refine mutates the list
instead of starting over — and it needs no database, no session id, no server memory.

### 4.3 Stage 2 — the deterministic clarify gate (a policy pre-filter)

Before spending an LLM call, a rule checks whether the *first* user turn is a **bare role** (≤3 content
words after stripping filler, no digits, short). If so, we force a clarification deterministically:

```python
def _is_bare_first_ask(self, messages, prior, must_commit) -> bool:
    if prior or must_commit: return False
    users = self._user_texts(messages)
    if len(users) != 1: return False
    text = users[0].strip().lower()
    if any(ch.isdigit() for ch in text) or len(text) > 60: return False
    content = [w for w in re.findall(r"[a-z][a-z+.#]*", text) if w not in self._FILLER]
    return len(content) <= 3
```

*Why a hard-coded rule for something an LLM could decide?* Because "never recommend on a vague turn 1"
is a **binary probe**, and we found the weaker fallback model was *inconsistent* on the borderline
("I'm hiring a Java developer" flipped between clarify and recommend). Moving this one decision into
deterministic code makes the probe **model-independent** — it passes no matter which provider serves
the turn — and it saves an LLM call. Everything *non-trivial* still goes to the model; only the
unambiguous vague case is gated.

### 4.4 Stage 3 — build the candidate pool

Order matters. We assemble, de-duplicating by slug:

1. the **prior shortlist** first (so refine/compare can reference it by number),
2. then **hybrid retrieval** hits for the accumulated query,
3. then the **default-battery anchors** (OPQ32r, Verify G+) — always selectable, because the traces
   layer these onto nearly every role hire,
4. then **knowledge-graph siblings**,
5. finally capped at 48 items to bound the prompt's token size.

The accumulated query concatenates all user turns and repeats the latest once, giving recency weight
without losing earlier constraints.

### 4.5 Stage 4 — one LLM call (routing + selection together)

We send the conversation + the numbered pool and ask for a **line-tagged template** (see §6). One call
returns the dialogue act, the picks (as numbers), an end flag, and the prose reply.

*Why one call and not a planner + a generator?* An earlier two-call design (classify, then generate)
**doubled latency and quota for no measurable recall gain** once retrieval already fed a wide pool. In
a 30-second, quota-scarce environment, halving the calls is pure win.

### 4.6 Stage 5 — parse, ground, and enforce invariants

We parse the template with anchored regexes, then **ground**: `PICKS` are integers, mapped to
`pool[index]`. Out-of-range or duplicate indices are dropped. The model never provides a URL — it
provides a number — so a hallucinated URL is impossible by construction:

```python
for tok in re.findall(r"\d+", picks_line):
    idx = int(tok)
    if 0 <= idx < len(pool): out.append(pool[idx])
```

Then policy: `clarify`/`refuse` return **empty** recommendations; `recommend`/`refine`/`compare` return
1–10 grounded items; a `must_commit` flag (final turn) upgrades a stray clarify into a recommendation so
we never run out of turns; and a closure regex sets `end_of_conversation` when the user confirms.
Finally we render the table from the *grounded* records (not the model's text), which both guarantees
correct URLs and seeds the next turn's state reconstruction.

### 4.7 Stage 6 — graceful degradation

If **all** providers fail (total outage / quota), `respond` catches it and calls `_fallback`, which
returns the top-5 retrieval hits (or the prior shortlist) as a schema-valid response. The service
**never hard-fails**: worst case it degrades from "reasoned shortlist" to "retrieval shortlist," still
grounded and still valid.

---

## 5. The LLM layer: multi-provider failover

`LLMClient.complete()` iterates the `(provider, model)` rotation and returns the first non-empty
response, under a **wall-clock budget** that behaves like a circuit breaker:

```python
start = time.monotonic()
for provider, model_name in self.rotation:
    for attempt in range(2):                       # one retry per model on a fast-resetting limit
        remaining = self.total_budget - (time.monotonic() - start)
        if remaining < 3: return self._giveup(last_err)      # budget exhausted → stop
        try:
            out = self._call(provider, model_name, ..., timeout=min(self.timeout, remaining))
            if out: return out
            break
        except _RateLimited as rl:                 # Groq TPM: refills in seconds
            if attempt == 0 and remaining > rl.retry_after + 3:
                time.sleep(min(rl.retry_after, 5)); continue   # brief wait, retry SAME model
            break                                  # else rotate
        except Exception:                          # quota/5xx/timeout → rotate
            break
```

Key ideas, and why:

* **Adapter pattern.** `_call_gemini` (Google SDK) and `_call_groq` (Groq's OpenAI-compatible HTTP
  endpoint) hide behind one `_call`. The rest of the app knows only "give me text." Adding a provider is
  a new adapter, not a change anywhere else.
* **Failover ordering = quality-then-scale.** Gemini 2.5-flash gives the best recall (0.71) but only
  ~20 requests/day/model on the free tier. Groq (Llama-3.3-70b) is weaker (~0.52) but ~14k/day. Gemini
  first captures quality while its quota lasts; Groq guarantees the service keeps working.
* **Wall-clock budget as a circuit breaker.** Quota/5xx errors fail instantly (cheap to rotate past),
  but a genuine network hang could otherwise stack across 5 models and blow the 30-second cap. The
  budget stops rotation once too little time remains, so a hang in one provider can never cascade.
* **Distinguishing a *fast* rate limit from a *hard* one.** Groq's tokens-per-minute bucket refills in
  seconds, so a 429 there is worth a short sleep-and-retry on the *best* model. Gemini's daily quota
  won't refill in-request, so that just rotates. Encoding this difference recovers quality without
  wasting the budget.

---

## 6. The prompt protocol

The system prompt defines a **policy over five dialogue acts** (clarify, recommend, refine, compare,
refuse) and demands output in a strict, line-tagged form:

```
ACTION: <clarify|recommend|refine|compare|refuse>
END: <true|false>
PICKS: <comma-separated candidate numbers, or empty>
REPLY: <prose to the user>
```

**Why a line template and not JSON mode / function-calling?** We tested JSON mode across the free model
pool: it was inconsistent, and the one high-quota model (Gemma) *refused* structured output entirely,
emitting reasoning bullets. Every flash-class model, however, reliably follows "fill in these four
lines." The template is a form of **lightweight constrained generation** that is robust across
providers, trivially parseable with four regexes, and degrades gracefully (a missing line just defaults).

Two more deliberate choices in the prompt:

* **Selection by number** (grounding by reference) instead of by name — exact and impossible to
  hallucinate into a bad URL.
* **Everything error-prone is produced by code, not the model** — URLs, test-type codes, and the
  rendered table. The model only makes the *judgement* (which items, what to say); the *facts* come from
  the catalog. This keeps the prompt small and the failure surface narrow.

---

## 7. Invariants the system guarantees (and how)

| Invariant (from the assignment) | Mechanism that enforces it |
|---|---|
| Response schema never deviates | Pydantic models at the boundary (`schemas.py`) |
| Every URL comes from the catalog | Grounding by reference: model picks numbers; code maps to records |
| 1–10 recommendations when committing | Cap in the agent + a Pydantic validator |
| Empty recommendations while clarifying/refusing | Agent returns `[]` for those acts |
| 8-turn cap honored | `must_commit` forces a shortlist on the final turn |
| Stays in scope (refuses off-topic/legal/injection) | `refuse` act in the policy prompt |
| Vague turn 1 never recommends | Deterministic clarify gate (model-independent) |
| Never crashes the caller | `/chat` try/except + `_fallback` degradation |
| Under 30s/turn | Wall-clock budget across the provider rotation |

---

## 8. Data layer & offline build

`data/catalog.json` is produced offline by `scraper/` (see doc 2 for the reconstruction story) and read
online by `Catalog`. `data/embeddings.npy` is produced by `retrieval.warmup()` and content-addressed to
the catalog. Both are baked into the Docker image so the running container needs **no network** to
start serving — important for fast, reliable cold starts (see doc 3).

---

## 9. Why this shape overall

The recurring principle is **"put the hard guarantees in code, and ask the model only for judgement."**
Retrieval is deterministic and local; grounding is deterministic; the schema, the turn cap, the vague
gate, and the failover are deterministic. The single LLM call is confined to the genuinely fuzzy part —
*what does the user want, and what should I say* — and even there its output is a constrained template
whose risky fields we ignore in favour of catalog facts. That separation is what lets a
non-deterministic conversation run through a system that behaves deterministically where it counts.
