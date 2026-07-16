"""Hybrid retrieval: lexical (BM25) + dense (sentence-transformers), fused by RRF.

Why hybrid? The traces show two query styles that stress different retrievers:
  * exact skill/product names — "Docker", "Spring", "SQL", "OPQ32r" — where
    lexical BM25 is unbeatable, and
  * paraphrased intent — "safety-critical frontline reliability" -> DSI — where
    dense embeddings shine.
Reciprocal Rank Fusion combines both rankings without tuning score scales.

Dense embeddings are computed once and cached to disk (keyed by model + catalog
fingerprint) so process startup stays fast.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .catalog import Catalog, Product, get_catalog
from .config import settings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class RetrievalHit:
    product: Product
    score: float


class HybridRetriever:
    def __init__(self, catalog: Optional[Catalog] = None) -> None:
        self.catalog = catalog or get_catalog()
        self.products = self.catalog.products
        self._docs = [p.search_document() for p in self.products]
        self._bm25 = None
        self._embeddings: Optional[np.ndarray] = None
        self._model = None  # lazy sentence-transformers model

    # ---- lexical ----
    def _ensure_bm25(self) -> None:
        if self._bm25 is not None:
            return
        from rank_bm25 import BM25Okapi

        self._bm25 = BM25Okapi([_tokenize(d) for d in self._docs])

    # ---- dense ----
    def _fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(settings.embedding_model.encode())
        h.update(str(len(self.products)).encode())
        for d in self._docs:
            h.update(d.encode("utf-8"))
        return h.hexdigest()[:16]

    def _cache_paths(self) -> Tuple[Path, Path]:
        data_dir = settings.project_root / "data"
        return data_dir / "embeddings.npy", data_dir / "embeddings.meta.json"

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model %s", settings.embedding_model)
            self._model = SentenceTransformer(settings.embedding_model)
        return self._model

    def _ensure_embeddings(self) -> None:
        if self._embeddings is not None:
            return
        npy_path, meta_path = self._cache_paths()
        fp = self._fingerprint()
        if npy_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
                if meta.get("fingerprint") == fp:
                    self._embeddings = np.load(npy_path)
                    logger.info("Loaded cached embeddings (%d vectors)", len(self._embeddings))
                    return
            except Exception:  # noqa: BLE001
                logger.warning("Embedding cache unreadable; rebuilding.")
        # Build and cache.
        model = self._load_model()
        emb = model.encode(
            self._docs,
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        self._embeddings = emb
        npy_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(npy_path, emb)
        meta_path.write_text(json.dumps({"fingerprint": fp, "model": settings.embedding_model, "count": len(emb)}))
        logger.info("Built and cached embeddings (%d vectors)", len(emb))

    def _dense_scores(self, query: str) -> np.ndarray:
        self._ensure_embeddings()
        model = self._load_model()
        q = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0].astype(np.float32)
        return self._embeddings @ q  # cosine (vectors are normalized)

    def _bm25_scores(self, query: str) -> np.ndarray:
        self._ensure_bm25()
        return np.asarray(self._bm25.get_scores(_tokenize(query)), dtype=np.float32)

    def warmup(self) -> None:
        """Build both indexes eagerly (called at service startup)."""
        self._ensure_bm25()
        self._ensure_embeddings()

    def search(self, query: str, top_k: Optional[int] = None) -> List[RetrievalHit]:
        """Return top_k products fused across BM25 and dense via RRF."""
        top_k = top_k or settings.retrieval_top_k
        if not query.strip():
            return []
        bm25 = self._bm25_scores(query)
        dense = self._dense_scores(query)

        rrf_k = settings.rrf_k
        scores = np.zeros(len(self.products), dtype=np.float32)
        for arr in (bm25, dense):
            order = np.argsort(-arr)  # descending
            ranks = np.empty_like(order)
            ranks[order] = np.arange(len(order))
            scores += 1.0 / (rrf_k + ranks + 1)

        top_idx = np.argsort(-scores)[:top_k]
        return [RetrievalHit(self.products[i], float(scores[i])) for i in top_idx]


_retriever: Optional[HybridRetriever] = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever
