# Errors Encountered & How They Were Fixed

> Each entry follows the same shape: **Symptom → Root cause (the internal mechanism) → Fix (with code)
> → Lesson.** These are the real problems hit while building this system, in roughly the order they
> occurred. They double as a debugging masterclass because most of them are *classes* of bug you will
> meet again.

---

## 1. The live catalog no longer exists

**Symptom.** Fetching `https://www.shl.com/products/product-catalog/view/<slug>/` returned a generic
340 KB marketing page for *every* slug; no product fields anywhere.

**Root cause.** SHL decommissioned the catalog. The server now issues a **301 redirect** from every
catalog path to `/products/` (a single-page marketing app). A 301 is a permanent redirect; `requests`
follows it silently, so we were parsing the marketing page 553 times without realizing it.

**Fix.** Reconstruct the corpus from the **Internet Archive**. The old pages were captured 2021–2025.
The Wayback CDX API can *enumerate* every archived URL matching a pattern:

```python
CDX = "http://web.archive.org/cdx/search/cdx"
params = {"url": "shl.com/solutions/products/product-catalog/view/*",
          "output": "json", "fl": "original,timestamp,statuscode",
          "filter": "statuscode:200", "collapse": "digest"}
rows = requests.get(CDX, params=params).json()[1:]      # every archived product snapshot
```

and the raw (un-rewritten) capture of any snapshot is fetched with the `id_` suffix:

```python
WAYBACK_RAW = "http://web.archive.org/web/{ts}id_/{url}"
```

**Lesson.** When a data source "returns 200 but the content is wrong," check the **final URL after
redirects** (`response.url`) and the response length — a constant length across different inputs is the
tell that you're hitting one canonical page.

---

## 2. Wayback rate-limiting / connection refused under concurrency

**Symptom.** The scraper fetched ~25 pages, then throughput collapsed to **0/min**; direct probes threw
`ConnectionError: Max retries exceeded` (the connection was *refused*, not slow).

**Root cause.** The Internet Archive applies **IP-level throttling**. A burst of concurrent requests
trips a temporary block on the whole host, not a per-URL 429. Our 5–6 worker threads were the burst.

**Fix.** Three changes: make the crawl **resumable** (cache each raw page to disk so restarts are free),
run it **single-threaded and politely** with backoff, and separate enumeration (cheap, cached) from
fetching:

```python
def _fetch_html(slug, ts, orig):
    cache = RAW_DIR / f"{slug}.html"
    if cache.exists() and cache.stat().st_size > 2000:   # resume: skip already-fetched
        return cache.read_text(encoding="utf-8", errors="ignore")
    r = _get(WAYBACK_RAW.format(ts=ts, url=orig), tries=4, sleep=3.0)   # retry w/ backoff
    if r and r.status_code == 200 and len(r.text) > 2000:
        cache.write_text(r.text, encoding="utf-8", errors="ignore")
        return r.text
```

A separate gentle crawler (`enrich_catalog.py`) then filled the remaining pages over time with a
`POLITE_DELAY` between requests and a long `BLOCK_BACKOFF` on a refusal.

**Lesson.** For any rate-limited third-party source, design for **resumability first**. A crawl you can
stop and restart for free turns an all-or-nothing job into a background trickle, and it means an IP
block costs you nothing but time.

---

## 3. Two scrapers running at once (self-inflicted DoS)

**Symptom.** Even after slowing down, Wayback kept blocking. `Get-CimInstance Win32_Process` showed
**two** `python -m scraper.scrape_catalog` processes.

**Root cause.** A previous run had been launched with a different interpreter and never stopped; both
processes were hammering Wayback from the same IP, doubling the burst.

**Fix.** Identify and kill by command line, then relaunch a single instance:

```powershell
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -like '*scrape_catalog*' } |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
```

**Lesson.** Background jobs are invisible until you *look*. Before blaming the remote host for
throttling, enumerate your own processes — you may be your own worst client.

---

## 4. `test_type` corrupted to all eight codes

**Symptom.** The deployed `/chat` returned `test_type: "K,A,B,C,D,E,P,S"` for *Core Java* (which should
just be `K`). 387 of 556 products were affected.

**Root cause.** The parser grabbed **every** element with the CSS class `product-catalogue__key`:

```python
# BUG: matches the product's key AND the page's legend/tooltip listing all 8 keys
[s.get_text() for s in soup.find_all("span", class_="product-catalogue__key")]
```

Each archived page renders a *legend* explaining all eight test-type codes, using the same class as the
product's own key. So we collected the product's real key **plus the whole legend**.

**Fix.** Scope the search to the specific paragraph that starts with the label "Test Type:":

```python
tt_label = soup.find(lambda t: t.name == "p" and "Test Type:" in t.get_text())
key_spans = tt_label.find_all("span", class_="product-catalogue__key") if tt_label else []
test_type = ",".join(dict.fromkeys(s.get_text(strip=True) for s in key_spans if s.get_text(strip=True)))
```

**Lesson.** CSS classes are **not** unique identifiers; the same class is reused all over a page. Always
scope a scrape to the nearest *labelled* container, not to a bare class selector. (And validate: a
histogram of `test_type` lengths would have flagged "387 products have 8 codes" instantly.)

---

## 5. Gemini free tier: 20 requests/day/model

**Symptom.** After a handful of calls, every Gemini request threw
`ResourceExhausted: 429 ... quota_metric: ... limit: 20`.

**Root cause.** The provided key was on a restricted project: **20 requests per day, per model** (not
per minute). The behavior probes plus the start of one eval exhausted it, producing 115 quota errors and
a meaningless 0.19 recall (the agent had silently fallen back to retrieval-only).

**Fix (part 1) — model rotation.** Each *model* has its own daily bucket, so rotating multiplies
headroom. This became the `provider_rotation` list consumed by `LLMClient.complete()` (doc 1, §5).

**Fix (part 2) — a second free provider.** Even ~5 Gemini models × 20 = ~100/day is too little for the
grader, so we added **Groq** (≈14k/day) behind the same adapter interface.

**Lesson.** *Measure the quota before designing around it.* A "429" can mean per-minute (wait and retry)
or per-day (you are simply out) — the fix is completely different. Always read the quota metric in the
error body.

---

## 6. Gemma refuses structured output; JSON mode is unreliable

**Symptom.** The one high-quota Gemini-family model, `gemma-4-31b-it`, ignored `response_mime_type:
application/json` and every instruction to emit JSON; it replied with reasoning bullets like
`* Input: ... * Goal: ...` and never produced a JSON object. It even 500'd on an assistant-prefill
trick.

**Root cause.** Not all models honour JSON mode or system instructions equally; some instruction-tuned
open models are trained to "think out loud" and will not be forced into a rigid machine format.

**Fix.** Abandon JSON entirely for a **line-tagged template** that models follow as ordinary text:

```
ACTION: recommend
END: false
PICKS: 2, 5, 9
REPLY: For a senior backend engineer ...
```

parsed with four anchored regexes:

```python
_ACTION_RE = re.compile(r"^\s*ACTION:\s*([a-z]+)", re.I | re.M)
_PICKS_RE  = re.compile(r"^\s*PICKS:\s*([0-9,\s]*)", re.I | re.M)
```

**Lesson.** "Structured output" is a *spectrum*, not a switch. JSON mode / function-calling are the
strictest and least portable; a human-readable template with delimiters is the most portable and
degrades gracefully. Choose the weakest structure that your parser can rely on.

---

## 7. Groq's tokens-per-minute limit under rapid calls

**Symptom.** Groq worked on single calls but threw `HTTPError` on nearly every call during a fast eval
loop.

**Root cause.** Groq's free tier limits **tokens per minute** (12k for Llama-3.3-70b), not just requests.
Our prompts were ~3.2k tokens (40 candidates with descriptions), so ~4 calls exhausted the minute
bucket, and the eval fired far faster than that.

**Fix.** Two levers. **(a)** Shrink the prompt (fewer candidates, terser descriptions) so more calls fit
per minute. **(b)** Treat a Groq 429 as a *fast-resetting* limit worth a brief retry on the same model,
distinct from Gemini's daily exhaustion:

```python
if r.status_code == 429:
    raise _RateLimited(float(r.headers.get("retry-after", 2)))   # signal: worth a short wait
...
except _RateLimited as rl:
    if attempt == 0 and remaining > rl.retry_after + 3:
        time.sleep(min(rl.retry_after, 5)); continue             # retry SAME model
```

**Lesson.** Rate limits have *dimensions* (requests, tokens, concurrency) and *reset horizons* (seconds
vs a day). Read the `x-ratelimit-*` response headers to learn the real limit, and let your retry policy
depend on the reset horizon.

---

## 8. Model rotation could blow the 30-second cap

**Symptom.** Not observed in production, but reasoned out during a line-by-line audit: if a provider
*hangs* (network stall) rather than failing fast, rotating through five models at a 20s timeout each
could take 100s — over the grader's 30s-per-call cap.

**Root cause.** Timeouts are per-call; without a *global* deadline, retries and rotation stack.

**Fix.** A **wall-clock budget** across the whole rotation; each attempt's timeout is clamped to the
time remaining, and rotation stops when too little remains:

```python
remaining = self.total_budget - (time.monotonic() - start)
if remaining < 3: return self._giveup(last_err)
out = self._call(..., timeout=min(self.timeout, remaining))
```

**Lesson.** Any retry/failover loop needs a **budget**, not just per-attempt timeouts. Think in terms of
"how long may this whole operation take," then subordinate every attempt to that.

---

## 9. Few-shot examples backfired

**Symptom.** After adding trace exemplars to the prompt to teach the "battery" pattern, the vague-turn-1
behavior regressed: "I'm hiring a Java developer" started **recommending** instead of clarifying (4/7
on the boundary, was 7/7).

**Root cause.** Two of the three exemplars ended in `PICKS: ...` (a recommendation). On the weaker
fallback model, those examples acted as a prior biasing it toward *always* producing picks — the
few-shot taught "recommend" more strongly than it taught "clarify." Using the word "Java" in both a
clarify and a recommend example made it worse.

**Fix.** Delete the few-shot, and move the one decision it was meant to protect into **deterministic
code** (the bare-role clarify gate, doc 1 §4.3). The battery pattern was already covered by the default
anchors and the knowledge graph, so nothing was lost.

**Lesson.** Few-shot examples are *training signal in disguise*: unbalanced exemplars skew behavior. If a
behavior must be reliable and is simple to detect, a deterministic gate beats trying to coax a weak
model with examples.

---

## 10. `git add -A` tried to commit the entire home directory

**Symptom.** `git add -A` emitted thousands of `warning: could not open directory '.gradle/...:
Filename too long` and began staging `AppData`, `.gradle`, everything.

**Root cause.** `git rev-parse --show-toplevel` returned `C:/Users/ASUS` — a stray `git init` had made
the **home directory** a repository, so the project folder was just a subdirectory of it.

**Fix.** Unstage, then give the project its **own** repository:

```bash
git reset                # undo the accidental staging (non-destructive)
git init                 # create SHL_ASS/.git so this folder is its own repo
```

**Lesson.** Before your first `git add` in a new project, run `git rev-parse --show-toplevel` and
confirm the repo root is where you think it is. A repo at `$HOME` is a classic footgun.

---

## 11. Hugging Face ignored the Space configuration

**Symptom.** The first Space build didn't pick up the Docker/app-port settings from `README.md`.

**Root cause.** HF reads the Space config from a **YAML front-matter block that must be the very first
thing in `README.md`**. Ours had an HTML comment above the `---`, so HF didn't recognize the block.

**Fix.** Make the `---` the first line:

```markdown
---
title: SHL Assessment Recommender
sdk: docker
app_port: 7860
---
```

**Lesson.** Front-matter parsers are strict about position. If a platform reads config from a file
header, that header must start at byte 0.

---

## 12. Container port vs platform port

**Symptom.** Potential "app not reachable" on HF if the container listened on the wrong port.

**Root cause.** HF Spaces (Docker) expect the app on the port declared as `app_port` (default 7860);
they do not inject `$PORT` the way Render does. Our Dockerfile hard-coded `ENV PORT=8000`, which would
mismatch HF's 7860.

**Fix.** Remove the hard-coded port and honour the platform's, defaulting to 7860:

```dockerfile
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
```

Now HF (no `$PORT`, app_port 7860) and Render (`$PORT` injected) both work with one line.

**Lesson.** Never hard-code the listen port in a container image. Read it from the environment with a
sensible default; different platforms provide it differently.

---

## 13. Opening the base URL showed `{"detail":"Not Found"}`

**Symptom.** Visiting `https://…hf.space/` returned a 404 body `{"detail":"Not Found"}`.

**Root cause.** An API has no route for `/` by default; only `/health` and `/chat` existed. FastAPI
correctly returns 404 for the root. It *looked* broken but wasn't.

**Fix.** Add a friendly root route serving a small self-contained chat UI (nice for humans and manual
reviewers; irrelevant to the grader):

```python
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> HTMLResponse:
    return HTMLResponse((_STATIC_DIR / "index.html").read_text(encoding="utf-8"))
```

**Lesson.** A 404 at `/` is normal for an API. If humans will visit it, give them a landing page so the
service doesn't *appear* dead.

---

## 14. FastAPI `on_event("startup")` deprecation

**Symptom.** `DeprecationWarning: on_event is deprecated, use lifespan event handlers instead.`

**Root cause.** Newer FastAPI/Starlette replaced startup/shutdown events with a single **lifespan**
async context manager.

**Fix.**

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    get_retriever().warmup()   # build/load the index before serving
    yield

app = FastAPI(lifespan=lifespan)
```

**Lesson.** Warm expensive singletons (indexes, models) in the lifespan so the first request isn't slow,
and keep up with framework deprecations before they become removals.

---

## 15. The agent recommended on a bare job title

**Symptom.** "Research Scientist roles" and "I'm hiring a Java developer" produced a shortlist on turn 1
— but the assignment frames *exactly* "I am hiring a Java developer" as the vague intent that should be
handled *through dialogue*.

**Root cause.** The prompt listed "a role" as sufficient signal to recommend, so the model acted too
eagerly, and the weaker model was inconsistent even after prompt tweaks.

**Fix.** The deterministic clarify gate (§9 above and doc 1 §4.3): a bare role always clarifies, in
code, before any model call. Verified 9/9 on the boundary set, model-independent.

**Lesson.** For a scored *binary* behavior, prefer a deterministic rule at the boundary over prompt
persuasion — especially when a weaker fallback model may serve the turn.

---

## 16. PDF upload failed with `[object Object]`

**Symptom.** Uploading the approach PDF to the submission form showed the error `[object Object]`.

**Root cause.** `[object Object]` is a JavaScript artifact: the form's error handler stringified an
*error object* instead of its message, so the real cause was hidden. The PDF itself was valid (it
rendered fine), but it was produced by Chrome's engine (`Producer: Skia/PDF`), which some strict
enterprise validators dislike; and an open file handle or stale session can also trigger a generic
upload failure.

**Fix.** Normalize the PDF into a conventional structure with standard metadata using `pypdf`, and try
the fresh file (plus the usual hard-refresh / different-browser / close-the-open-file steps):

```python
from pypdf import PdfReader, PdfWriter
r, w = PdfReader("APPROACH.pdf"), PdfWriter()
for p in r.pages: w.add_page(p)
w.add_metadata({"/Title": "SHL Approach", "/Producer": "pypdf"})
w.write(open("SHL_Approach.pdf", "wb"))
```

**Lesson.** `[object Object]` almost always means "the front-end failed to render the *real* error." Two
moves: (a) make the artifact as standard as possible (normalize/re-encode), and (b) isolate whether the
error fires *on file-select* (the file) or *on submit* (a different field). Don't trust the file being
"valid" to mean "accepted."

---

## Cross-cutting lessons

1. **Verify the thing you think you fetched** (final URL, length, a spot-check field). Most data bugs
   are "200 OK but wrong."
2. **Design rate-limited work to be resumable**; then throttling costs time, not correctness.
3. **Read error bodies and response headers** — quota dimension, reset horizon, real message.
4. **Push hard guarantees into deterministic code**; ask the model only for judgement.
5. **Every retry loop needs a global budget**, not just per-attempt timeouts.
6. **Validate data with a quick distribution check** (a `test_type`-length histogram would have caught
   the legend bug immediately).
