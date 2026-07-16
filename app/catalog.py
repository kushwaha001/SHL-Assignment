"""In-memory catalog: loading, lookup, and name-grounding.

This module is the guardrail that makes "every URL comes from the catalog" true
by construction. The agent never invents URLs; it names products, and we resolve
those names to real catalog records here (exact -> normalized -> fuzzy).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

from .config import settings


@dataclass(frozen=True)
class Product:
    slug: str
    name: str
    url: str
    test_type: str = ""
    keys: str = ""
    description: str = ""
    job_levels: str = ""
    languages: str = ""
    assessment_length: str = ""
    duration_minutes: Optional[int] = None
    remote_testing: Optional[bool] = None
    adaptive_irt: Optional[bool] = None

    def search_document(self) -> str:
        """Concatenated text used for retrieval indexing."""
        parts = [
            self.name,
            self.keys,
            self.description,
            self.job_levels,
        ]
        return "  ".join(p for p in parts if p)


def _normalize(name: str) -> str:
    """Lowercase, strip punctuation/markers like '(New)' for robust matching."""
    n = name.lower()
    n = re.sub(r"\(new\)|\(r\)|™|®", " ", n)
    n = re.sub(r"[^a-z0-9]+", " ", n)
    return re.sub(r"\s+", " ", n).strip()


class Catalog:
    def __init__(self, products: List[Product]) -> None:
        self.products: List[Product] = products
        self._by_slug: Dict[str, Product] = {p.slug: p for p in products}
        self._by_url: Dict[str, Product] = {p.url: p for p in products}
        self._by_norm: Dict[str, Product] = {}
        for p in products:
            self._by_norm.setdefault(_normalize(p.name), p)

    def __len__(self) -> int:
        return len(self.products)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "Catalog":
        path = path or settings.catalog_file
        if not path.exists():
            raise FileNotFoundError(
                f"Catalog not found at {path}. Run `python -m scraper.scrape_catalog` first."
            )
        raw = json.loads(path.read_text(encoding="utf-8"))
        products = [Product(**{k: v for k, v in item.items() if k in Product.__annotations__}) for item in raw]
        return cls(products)

    def get_by_slug(self, slug: str) -> Optional[Product]:
        return self._by_slug.get(slug)

    def get_by_url(self, url: str) -> Optional[Product]:
        return self._by_url.get(url)

    def resolve(self, name: str, min_ratio: float = 0.72) -> Optional[Product]:
        """Resolve a possibly-imperfect product name to a catalog record.

        Order: exact URL -> exact normalized name -> best fuzzy match above
        threshold. Returns None if nothing is close enough (so the caller can
        drop a hallucinated item rather than emit a bad URL).
        """
        if not name:
            return None
        name = name.strip()
        if name in self._by_url:
            return self._by_url[name]
        norm = _normalize(name)
        if norm in self._by_norm:
            return self._by_norm[norm]
        # Fuzzy fallback.
        best: Optional[Product] = None
        best_ratio = 0.0
        for cand_norm, prod in self._by_norm.items():
            ratio = SequenceMatcher(None, norm, cand_norm).ratio()
            # Reward substring containment (e.g. "OPQ32r" in the full name).
            if norm and (norm in cand_norm or cand_norm in norm):
                ratio = max(ratio, 0.9)
            if ratio > best_ratio:
                best_ratio, best = ratio, prod
        return best if best_ratio >= min_ratio else None


@lru_cache(maxsize=1)
def get_catalog() -> Catalog:
    """Process-wide singleton, loaded once at startup."""
    return Catalog.load()
