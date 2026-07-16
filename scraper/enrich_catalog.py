"""Gentle, resumable enrichment crawler for product descriptions/metadata.

The base catalog is built offline by build_catalog.py. This crawler slowly fills
in the *rich* fields (description, test type, languages, job levels) for slugs
that are still name-only, fetching one archived page at a time with polite delays
and long backoff on the Internet Archive's IP-level throttling.

It is safe to stop/restart at any time: pages are cached under data/raw_html/, and
every N successful fetches it re-runs build_catalog so improvements land in
data/catalog.json incrementally.

Run (typically in the background):  python -m scraper.enrich_catalog
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scraper.scrape_catalog import RAW_DIR, WAYBACK_RAW, _get, parse_product  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SNAP = DATA_DIR / "slug_snapshots.json"
CATALOG = DATA_DIR / "catalog.json"

POLITE_DELAY = 2.5          # seconds between successful requests
BLOCK_BACKOFF = 90          # seconds to wait after a connection block
REBUILD_EVERY = 20          # rebuild catalog.json after this many new pages


def _needs_enrichment() -> list[str]:
    """Slugs that still lack a description (and aren't already cached)."""
    have_desc = set()
    if CATALOG.exists():
        for p in json.loads(CATALOG.read_text(encoding="utf-8")):
            if p.get("description"):
                have_desc.add(p["slug"])
    snapshots = json.loads(SNAP.read_text()) if SNAP.exists() else {}
    todo = []
    for slug in snapshots:
        cache = RAW_DIR / f"{slug}.html"
        if slug in have_desc:
            continue
        if cache.exists() and cache.stat().st_size > 2000:
            continue
        todo.append(slug)
    return todo


def _rebuild() -> None:
    from scraper.build_catalog import main as build_main

    build_main()


def main() -> None:
    snapshots = json.loads(SNAP.read_text()) if SNAP.exists() else {}
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    todo = _needs_enrichment()
    print(f"Enrichment: {len(todo)} slugs need fetching.", flush=True)

    fetched = 0
    for i, slug in enumerate(todo, 1):
        ts, orig = snapshots[slug]
        url = WAYBACK_RAW.format(ts=ts, url=orig)
        got = False
        for attempt in range(6):
            try:
                r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (research)"}, timeout=60)
                if r.status_code == 200 and len(r.text) > 2000:
                    (RAW_DIR / f"{slug}.html").write_text(r.text, encoding="utf-8", errors="ignore")
                    got = True
                    break
                if r.status_code in (429, 503):
                    time.sleep(BLOCK_BACKOFF)
                else:
                    break
            except requests.RequestException:
                time.sleep(BLOCK_BACKOFF)
        if got:
            fetched += 1
            if fetched % 10 == 0:
                print(f"  [{i}/{len(todo)}] fetched {fetched} new pages", flush=True)
            if fetched % REBUILD_EVERY == 0:
                _rebuild()
                print(f"  rebuilt catalog.json after {fetched} pages", flush=True)
            time.sleep(POLITE_DELAY)
        else:
            # Persistent block/failure — back off hard and continue.
            time.sleep(BLOCK_BACKOFF)

    _rebuild()
    print(f"Enrichment done. Newly fetched: {fetched}.", flush=True)


if __name__ == "__main__":
    main()
