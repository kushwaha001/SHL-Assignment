"""Product family expansion (a lightweight catalog knowledge graph).

Observation from the traces: many relevant items are *reports/variants tied to a
core instrument* — OPQ32r → "OPQ Leadership Report", "OPQ UCF Report", "OPQ MQ
Sales Report"; "Global Skills Assessment" → "Global Skills Development Report".
Pure similarity retrieval surfaces the instrument but not its whole family, so
those reports fall out of the candidate pool and can never be recommended.

This module groups products into families by shared instrument acronym (OPQ, GSA,
DSI, MQ, SVAR…) or shared distinctive name-stem ("global skills", "sales
transformation"), and lets the agent expand a retrieved set with its siblings.
It is purely lexical over catalog names — no LLM, no extra latency.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List, Set

from .catalog import Catalog, Product

# Uppercase tokens that are not real instrument acronyms.
_ACRONYM_STOP = {
    "NEW", "USA", "US", "UK", "AU", "CA", "IT", "HR", "EU", "AI", "AND", "THE",
    "FOR", "OF", "II", "III", "IV",
}
# Generic words dropped when deriving a name-stem family key.
_STEM_STOP = {
    "new", "report", "reports", "solution", "solutions", "profile", "form", "plus",
    "the", "of", "and", "for", "a", "an", "to", "assessment", "test", "8", "7",
    "individual", "contributor", "short", "long", "level", "version", "2", "0", "1",
}
_WORD = re.compile(r"[A-Za-z0-9+]+")


def _acronyms(name: str) -> Set[str]:
    out: Set[str] = set()
    for tok in _WORD.findall(name):
        m = re.match(r"^([A-Z]{2,6})", tok)  # leading uppercase run, e.g. OPQ32r -> OPQ
        if m:
            ac = m.group(1)
            if ac not in _ACRONYM_STOP:
                out.add(ac)
    return out


def _stem_key(name: str) -> str:
    """First two significant (non-generic) lowercase words — a family stem."""
    words = [w.lower() for w in _WORD.findall(name)]
    sig = [w for w in words if w not in _STEM_STOP and not w.isdigit() and len(w) > 1]
    return " ".join(sig[:2]) if len(sig) >= 2 else ""


class FamilyIndex:
    def __init__(self, catalog: Catalog, min_family: int = 2, max_family: int = 30) -> None:
        key_to_slugs: Dict[str, Set[str]] = defaultdict(set)
        self._slug_keys: Dict[str, Set[str]] = defaultdict(set)
        for p in catalog.products:
            keys = set(_acronyms(p.name))
            stem = _stem_key(p.name)
            if stem:
                keys.add("stem:" + stem)
            for k in keys:
                key_to_slugs[k].add(p.slug)
                self._slug_keys[p.slug].add(k)
        # Keep only discriminative families (not singletons, not huge generic buckets).
        self._families: Dict[str, List[str]] = {
            k: sorted(s) for k, s in key_to_slugs.items() if min_family <= len(s) <= max_family
        }
        self._catalog = catalog

    def siblings(self, slug: str) -> List[str]:
        out: List[str] = []
        seen = {slug}
        for k in self._slug_keys.get(slug, ()):
            for sib in self._families.get(k, ()):
                if sib not in seen:
                    seen.add(sib)
                    out.append(sib)
        return out

    def expand(self, seeds: List[Product], limit: int = 15) -> List[Product]:
        """Return sibling products for the seed set (excluding seeds), capped."""
        seed_slugs = {p.slug for p in seeds}
        added: List[Product] = []
        seen = set(seed_slugs)
        for p in seeds:
            for sib in self.siblings(p.slug):
                if sib in seen:
                    continue
                prod = self._catalog.get_by_slug(sib)
                if prod:
                    seen.add(sib)
                    added.append(prod)
                    if len(added) >= limit:
                        return added
        return added
