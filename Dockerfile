# Deployment-agnostic image: works on Hugging Face Spaces (Docker SDK), Render,
# Fly, Railway, or plain `docker run`. The catalog + embedding cache are baked
# into the image so cold starts don't hit the network or rebuild embeddings.

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# System deps kept minimal; wheels cover torch/lxml on slim.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code + prebuilt catalog/embeddings.
COPY app ./app
COPY data ./data

# Pre-download the embedding model at build time so first request is fast and
# runtime has no dependency on the HF hub being reachable.
RUN python -c "from sentence_transformers import SentenceTransformer; \
import os; SentenceTransformer(os.getenv('EMBEDDING_MODEL','sentence-transformers/all-MiniLM-L6-v2'))"

# Warm the embedding cache into the image (no-op if data/embeddings.npy exists).
RUN python -c "from app.retrieval import get_retriever; get_retriever().warmup()" || true

EXPOSE 7860

# Bind the platform port. HF Spaces expects 7860 (declared as app_port in the
# README header); Render/Fly inject $PORT. Default 7860 covers HF and local.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
