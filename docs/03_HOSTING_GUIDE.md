# Hosting Guide — Deploying the Service (What We Did, and Why)

> This is the exact deployment used for this project (Hugging Face Spaces, Docker SDK), explained so you
> could reproduce it *and* understand the machinery underneath: container images, the Spaces build
> lifecycle, secrets, ports, and cold starts. Render is covered as a drop-in alternative because the
> image is platform-agnostic.

---

## 1. Choosing the platform (and why HF Spaces)

The service holds an in-memory catalog + an embedding index (a few hundred MB of RAM with the model
loaded), needs no GPU, and must expose a public HTTP endpoint on a free tier.

| Platform | Free tier | Cold start | Fit here |
|---|---|---|---|
| **Hugging Face Spaces (Docker)** | 2 vCPU / 16 GB, no card | Rarely sleeps; wakes fast | **Chosen** |
| Render (free) | 512 MB–ish, spins down after ~15 min idle | ~50 s wake | Good fallback |
| Fly / Railway | Needs card / trial credit | Fast | Viable, more setup |

**Why HF Spaces:** no credit card, generous RAM (the embedding model + index fit comfortably), a plain
`Dockerfile` gives full control of the runtime, and the container rarely sleeps, so the grader is
unlikely to hit a cold start. The image is written to honour the platform's `$PORT`, so the *same*
artifact runs on Render or Fly unchanged.

---

## 2. The container image (`Dockerfile`) explained

A Docker image is a stack of read-only **layers**; each instruction adds one. Ordering instructions from
"least likely to change" to "most likely to change" maximizes **build-cache reuse** — unchanged layers
are not rebuilt. That is why dependencies are installed *before* app code is copied.

```dockerfile
FROM python:3.11-slim                      # small, stable base (Debian slim + Python 3.11)

ENV PYTHONUNBUFFERED=1 \                    # logs flush immediately (no hidden buffering)
    PYTHONDONTWRITEBYTECODE=1 \             # don't litter .pyc files
    HF_HOME=/app/.cache/huggingface         # keep the model cache inside the image

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*          # toolchain for any wheels; clean apt cache to stay small

COPY requirements.txt .                     # copy deps FIRST so this layer caches
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app                              # app code changes often → later layer
COPY data ./data                            # baked-in catalog.json (+ any committed artifacts)

# Pre-download the embedding model at BUILD time so the first request never waits on the HF hub:
RUN python -c "from sentence_transformers import SentenceTransformer; import os; \
    SentenceTransformer(os.getenv('EMBEDDING_MODEL','sentence-transformers/all-MiniLM-L6-v2'))"

# Warm the embedding index into the image (no-op if data/embeddings.npy already valid):
RUN python -c "from app.retrieval import get_retriever; get_retriever().warmup()" || true

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
```

Two deliberate build-time steps matter most:

* **Model pre-download.** `all-MiniLM-L6-v2` is fetched *during the build*, not at first request. So the
  running container needs no network to serve, and cold starts don't stall on a model download.
* **Index warm-up baked in.** `warmup()` builds `embeddings.npy` into the image (content-addressed to
  the catalog). The container starts with the index already on disk. `|| true` keeps a warm-up hiccup
  from failing the whole build (the app will just rebuild the index lazily on first use).

**Why bake the data in instead of fetching at boot?** A self-contained image has **no runtime
dependency on the network** (no Wayback, no hub, no object store). That is the single biggest lever on
cold-start reliability, which is exactly what the grader's 2-minute `/health` allowance is testing.

`.dockerignore` keeps the image lean and secret-free by excluding `.venv/`, `data/raw_html/`, the
scraper, tests, and crucially `.env`.

---

## 3. The port contract (the #1 deployment gotcha)

Different platforms tell your app which port to listen on in different ways:

* **HF Spaces (Docker):** expects the app on the port declared as `app_port` in the README front-matter
  (default **7860**); it does **not** set `$PORT`.
* **Render / Fly:** inject a `$PORT` environment variable and expect you to bind it.

One line satisfies both:

```dockerfile
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
```

`${PORT:-7860}` means "bind `$PORT` if set (Render), else 7860 (HF, local)." **Never hard-code the
port** — that was Error #12 in doc 2.

---

## 4. The Space configuration lives in `README.md`

HF reads a Space's SDK and port from a **YAML front-matter block at the very top of `README.md`**:

```markdown
---
title: SHL Assessment Recommender
emoji: 🧭
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---
```

`sdk: docker` tells HF to build from our `Dockerfile` (as opposed to the Streamlit/Gradio SDKs).
`app_port: 7860` must match the container's listen port. **The `---` must be the first line** — an HTML
comment or blank line above it makes HF ignore the block (Error #11).

---

## 5. Deploying without git: the Hub API

Instead of `git push` (which needs the repo wired to the Space and can be fiddly on Windows), we deploy
programmatically with `huggingface_hub`. `deploy_hf.py` creates the Space if needed, sets secrets, and
uploads only the files the image needs:

```python
from huggingface_hub import HfApi
api = HfApi(token=TOKEN)                                   # a WRITE token from hf.co/settings/tokens

api.create_repo(repo_id="user/space", repo_type="space", space_sdk="docker", exist_ok=True)
api.add_space_secret(repo_id="user/space", key="GEMINI_API_KEY", value=GEMINI_KEY)   # never in git
api.add_space_secret(repo_id="user/space", key="GROQ_API_KEY",   value=GROQ_KEY)

api.upload_folder(
    repo_id="user/space", repo_type="space", folder_path=".",
    allow_patterns=["app/**", "data/catalog.json", "Dockerfile", "requirements.txt", "README.md", ".dockerignore"],
    ignore_patterns=[".venv/**", ".env", "data/raw_html/**", "data/embeddings.*", "scraper/**", "eval/**", "tests/**"],
)
```

Why this shape:

* **`allow_patterns` (allowlist), not just an ignore list.** We upload *exactly* what the image builds
  from. An allowlist is safer than a denylist: you can't accidentally leak a new file.
* **Secrets via the API, never in the repo.** `add_space_secret` stores the API keys encrypted on the
  Space; they surface to the container as environment variables (which `config.py` reads). `.env` is in
  both `.gitignore` and `.dockerignore`, so keys never touch the image or any commit.
* **Uploads are content-hashed.** Re-running the deploy only transfers files that actually changed, so a
  redeploy after a one-file edit is fast.

Run it:

```bash
python deploy_hf.py --space kanishk001/shl-assessment-recommender \
  --token hf_xxx --gemini-key AQ... --groq-key gsk_...
```

---

## 6. The Spaces build lifecycle (what "it's deploying" actually means)

After an upload, HF rebuilds the image and swaps it in **with zero downtime**. The runtime `stage`
progresses through:

```
BUILDING            → building the Docker image (installing deps, pre-downloading the model)
RUNNING_APP_STARTING→ new container booting (lifespan warm-up: loading the index)
RUNNING             → new container live; old one retired
```

You may also see `RUNNING_BUILDING`, which means "the old version is still serving while the new one
builds" — this is the zero-downtime window, and it's why the *old* behavior is what you observe until
the swap completes. We polled the stage via the API and only declared success on `RUNNING` **and** a
200 from `/health`:

```python
stage = HfApi(token=TOKEN).get_space_runtime(repo_id="user/space").stage
# loop until stage == "RUNNING" and GET /health == 200
```

**Why poll `/health` and not just the stage?** Because `RUNNING` means the *container* is up, but the
FastAPI **lifespan** warm-up (loading the index) may still be finishing. A 200 from `/health` is the
true "ready" signal — this is the classic **liveness vs readiness** distinction.

---

## 7. Cold starts

On the free tier a Space can sleep after long inactivity. The first request then pays for:

1. container wake, 2. Python import, 3. lifespan warm-up (loading `embeddings.npy` from disk — fast
because it's baked in, not recomputed).

Because the model and index are in the image, this is well within the assignment's **2-minute `/health`
allowance**. Practical tip: **hit `/health` once before a grading window** so the container is warm when
real traffic arrives. `/health` is intentionally trivial (returns `{"status":"ok"}` with no heavy work)
so it can answer during warm-up.

---

## 8. Verifying a deployment

```bash
# readiness
curl https://<user>-<space>.hf.space/health
# → {"status":"ok"}

# a real turn (this is essentially what the grader does)
curl -X POST https://<user>-<space>.hf.space/chat \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Senior Java developer, Spring and SQL, 6 years"}]}'
# → {"reply":"...","recommendations":[{"name":...,"url":...,"test_type":"K"}],"end_of_conversation":false}
```

For humans, the Space also serves a chat UI at the root URL.

---

## 9. Redeploying (the routine after a code change)

1. Edit code (e.g. `app/agent.py`).
2. `python deploy_hf.py --space user/space --token hf_xxx` (secrets persist; only changed files upload).
3. Poll `stage` until `RUNNING`, then confirm `/health` → 200 and one `/chat` call.

Because embeddings rebuild from `catalog.json` at build time and the model is pre-downloaded, a redeploy
is self-contained and needs no manual data steps.

---

## 10. Render (the drop-in alternative)

The same image runs on Render with no code change:

1. New → **Web Service** → connect the repo → Runtime **Docker**.
2. Add `GEMINI_API_KEY` (and `GROQ_API_KEY`) as environment variables/secrets.
3. Deploy. Render injects `$PORT`; `${PORT:-7860}` binds it automatically.

Render's free tier sleeps after ~15 minutes idle and cold-starts in ~50 s — still inside the 2-minute
allowance, but more likely to be cold than HF, which is why HF was the primary target.

---

## 11. Security hygiene (post-deploy)

* **Rotate/revoke the HF write token** after deploying — it grants write access to your HF account and
  is only needed at deploy time, not at runtime. Revoking it does **not** affect the running Space.
* **Keys live only as Space secrets**, never in the repo or the image. If a key leaks, rotate it at the
  provider and re-set the secret; no redeploy of code is required.

---

## 12. One-paragraph summary

Build a self-contained Docker image (deps → app → data, with the model and index baked in), declare
`sdk: docker` + `app_port: 7860` in the README front-matter, bind `${PORT:-7860}` so any platform works,
push it with `huggingface_hub` (allowlisted files, secrets via the API, never git), then poll the Space
`stage` to `RUNNING` and confirm `/health` returns 200. The result is a free, public, cold-start-resilient
endpoint that the grader can hit for `/health` and `/chat`.
