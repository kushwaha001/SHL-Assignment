# Deployment

The service is deployment-agnostic: a single `Dockerfile` that bakes in the
catalog + embeddings and respects the platform's `$PORT`. Below are the two
recommended targets.

## Prereqs (do once before deploying)

Freeze a good catalog + embedding index into the repo so the image is
self-contained and cold starts are fast:

```bash
python -m scraper.build_catalog                                   # data/catalog.json
python -c "from app.retrieval import get_retriever; get_retriever().warmup()"  # data/embeddings.npy
```

Commit `data/catalog.json` and `data/embeddings.npy`.

You will need a `GEMINI_API_KEY` set as a **secret** on the platform (never commit `.env`).

---

## Option A — Hugging Face Spaces (recommended)

Free, no credit card, rarely sleeps, generous CPU/RAM (fits the embedding index).

1. Create a new **Space** → SDK: **Docker** → **Blank**.
2. Add the HF Space header to the top of `README.md` (or push a copy):

   ```yaml
   ---
   title: SHL Assessment Recommender
   emoji: 🧭
   colorFrom: indigo
   colorTo: green
   sdk: docker
   app_port: 8000
   ---
   ```

3. Push the repo to the Space (or connect the GitHub repo):

   ```bash
   git remote add space https://huggingface.co/spaces/<user>/<space-name>
   git push space main
   ```

4. In **Settings → Variables and secrets**, add secret `GEMINI_API_KEY`
   (and optionally `GEMINI_MODEL`, `GEMINI_FALLBACK_MODELS`).
5. The Space builds the Docker image and serves. Endpoints:
   - `https://<user>-<space-name>.hf.space/health`
   - `https://<user>-<space-name>.hf.space/chat`

> The first `/health` may take up to ~2 min on cold build — within the grader's
> 2-minute cold-start allowance.

---

## Option B — Render

1. New → **Web Service** → connect the repo → Runtime: **Docker**.
2. Add env var `GEMINI_API_KEY` (secret). Render injects `$PORT`; the container
   already honors it.
3. Deploy. Endpoints: `https://<service>.onrender.com/health` and `/chat`.

> Render free tier sleeps after ~15 min idle; the first request cold-starts in
> ~50s (within the 2-min allowance).

---

## Local Docker smoke test

```bash
docker build -t shl-recommender .
docker run -p 8000:8000 -e GEMINI_API_KEY=$GEMINI_API_KEY shl-recommender
curl localhost:8000/health
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hiring a senior Java developer"}]}'
```
