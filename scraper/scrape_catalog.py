"""Reconstruct the SHL Individual Test Solutions catalog from the Wayback Machine.

Why Wayback? SHL retired the live product catalog in 2026 — every
`/product-catalog/view/<slug>/` URL now 301-redirects to a marketing SPA with no
structured product data. The Internet Archive still holds the fully-rendered
catalog pages (test type, duration, languages, job levels, description), which is
exactly the metadata the assignment's conversation traces are built on.

Pipeline:
  1. Enumerate every archived product `/view/<slug>/` URL via the CDX API
     (both the `/solutions/products/...` and `/products/...` URL schemes).
  2. For each slug pick the best snapshot (prefer the content-rich `/solutions/`
     scheme, newest timestamp) and fetch the raw HTML (`id_` = un-rewritten).
  3. Parse the standard product-catalogue markup into a normalized record.
  4. Write data/catalog.json. Canonical URLs use the public trace scheme
     `https://www.shl.com/products/product-catalog/view/<slug>/`.

Run:  python -m scraper.scrape_catalog
"""

from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.constants import canonical_url, keys_from_test_type  # noqa: E402

CDX = "http://web.archive.org/cdx/search/cdx"
WAYBACK_RAW = "http://web.archive.org/web/{ts}id_/{url}"
HEADERS = {"User-Agent": "Mozilla/5.0 (SHL-catalog-reconstruction; research)"}

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_PATH = DATA_DIR / "catalog.json"
RAW_DIR = DATA_DIR / "raw_html"

# Pages that archived the post-2026 redirect are ~340KB marketing SPAs with none
# of the product fields; used to reject bad snapshots.
_REDIRECT_MARKER = "Assess each candidate"


def _get(url: str, params: Optional[dict] = None, tries: int = 6, sleep: float = 4.0) -> Optional[requests.Response]:
    """GET with retry/backoff — Wayback returns transient 429/503 under load."""
    resp = None
    for attempt in range(tries):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=120)
            if resp.status_code == 200:
                return resp
        except requests.RequestException:
            pass
        time.sleep(sleep * (attempt + 1))
    return resp


def _slug_of(url: str) -> Optional[str]:
    m = re.search(r"/view/([^/?#]+)", url)
    return m.group(1) if m else None


def enumerate_snapshots() -> Dict[str, Tuple[str, str]]:
    """Return {slug: (timestamp, archive_original_url)} for the best snapshot."""
    best: Dict[str, Tuple[str, str, int]] = {}  # slug -> (ts, url, scheme_pref)
    for scheme in ("solutions/products", "products"):
        r = _get(
            CDX,
            {
                "url": f"shl.com/{scheme}/product-catalog/view/*",
                "output": "json",
                "fl": "original,timestamp,statuscode",
                "filter": "statuscode:200",
                "collapse": "digest",
                "limit": "50000",
            },
        )
        if not (r and r.status_code == 200 and r.text.strip().startswith("[")):
            print(f"  [warn] CDX enumeration failed for scheme {scheme!r}")
            continue
        rows = r.json()[1:]
        print(f"  scheme {scheme}: {len(rows)} snapshot rows")
        for orig, ts, _sc in rows:
            slug = _slug_of(orig)
            if not slug or len(slug) < 2:
                continue
            pref = 1 if "solutions/products" in orig else 0
            cur = best.get(slug)
            if cur is None or (pref, ts) > (cur[2], cur[0]):
                best[slug] = (ts, orig, pref)
    return {s: (v[0], v[1]) for s, v in best.items()}


def _text_after_label(soup: BeautifulSoup, label: str) -> str:
    """Value from a `<div ...__row><h4>label</h4><p>value</p></div>` block."""
    h4 = soup.find("h4", string=re.compile(rf"^\s*{re.escape(label)}\s*$", re.I))
    if not h4:
        return ""
    p = h4.find_next("p")
    return p.get_text(" ", strip=True) if p else ""


def _parse_minutes(assessment_length: str) -> Optional[int]:
    m = re.search(r"=\s*(\d+)", assessment_length)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)", assessment_length)
    return int(m.group(1)) if m else None


def _yes_no(soup: BeautifulSoup, label: str) -> Optional[bool]:
    """Remote Testing / Adaptive-IRT are rendered as a filled vs empty circle."""
    p = soup.find("p", string=re.compile(label, re.I))
    if not p:
        p = soup.find(lambda t: t.name == "p" and label.lower() in t.get_text().lower())
    if not p:
        return None
    span = p.find("span", class_=re.compile("circle"))
    if not span:
        return None
    cls = " ".join(span.get("class", []))
    if "-yes" in cls:
        return True
    if "-no" in cls:
        return False
    return None


def parse_product(html: str, slug: str) -> Optional[dict]:
    if _REDIRECT_MARKER in html and "product-catalogue-training-calendar" not in html:
        return None  # archived the redirect SPA, not the product page
    soup = BeautifulSoup(html, "lxml")
    h1 = soup.find("h1")
    name = h1.get_text(strip=True) if h1 else ""
    if not name:
        return None

    # Only the product's OWN test-type keys, which live inside the paragraph
    # labelled "Test Type:". Scoping here avoids picking up the page's key
    # legend/tooltip (which lists all 8 codes for every product).
    tt_label = soup.find(lambda t: t.name == "p" and "Test Type:" in t.get_text())
    key_spans = tt_label.find_all("span", class_="product-catalogue__key") if tt_label else []
    seen: List[str] = []
    for s in key_spans:
        code = s.get_text(strip=True)
        if code and code not in seen:
            seen.append(code)
    test_type = ",".join(seen)

    description = _text_after_label(soup, "Description")
    job_levels = _text_after_label(soup, "Job levels")
    languages = _text_after_label(soup, "Languages")
    assessment_length = _text_after_label(soup, "Assessment length")

    if not (description or test_type):
        return None  # not a real product page

    return {
        "slug": slug,
        "name": name,
        "url": canonical_url(slug),
        "test_type": test_type,
        "keys": keys_from_test_type(test_type),
        "description": description,
        "job_levels": job_levels,
        "languages": languages,
        "assessment_length": assessment_length,
        "duration_minutes": _parse_minutes(assessment_length),
        "remote_testing": _yes_no(soup, "Remote Testing"),
        "adaptive_irt": _yes_no(soup, "Adaptive"),
    }


def _fetch_html(slug: str, ts: str, orig: str) -> Optional[str]:
    """Fetch raw archived HTML, caching to disk so re-runs are resumable/cheap."""
    cache = RAW_DIR / f"{slug}.html"
    if cache.exists() and cache.stat().st_size > 2000:
        return cache.read_text(encoding="utf-8", errors="ignore")
    r = _get(WAYBACK_RAW.format(ts=ts, url=orig), tries=4, sleep=3.0)
    if not (r and r.status_code == 200):
        return None
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(r.text, encoding="utf-8", errors="ignore")
    return r.text


def fetch_and_parse(slug: str, ts: str, orig: str) -> Optional[dict]:
    html = _fetch_html(slug, ts, orig)
    if html is None:
        return None
    return parse_product(html, slug)


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    snap_cache = DATA_DIR / "slug_snapshots.json"
    if snap_cache.exists():
        snapshots = {k: tuple(v) for k, v in json.loads(snap_cache.read_text()).items()}
        print(f"Loaded {len(snapshots)} slugs from snapshot cache.")
    else:
        print("Enumerating archived product URLs via CDX ...")
        snapshots = enumerate_snapshots()
        snap_cache.write_text(json.dumps(snapshots))
        print(f"Found {len(snapshots)} unique product slugs.\n")

    products: Dict[str, dict] = {}
    failed: List[str] = []

    # Modest concurrency — Wayback tolerates a handful of parallel raw fetches.
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {
            pool.submit(fetch_and_parse, slug, ts, orig): slug
            for slug, (ts, orig) in snapshots.items()
        }
        done = 0
        for fut in as_completed(futures):
            slug = futures[fut]
            done += 1
            try:
                rec = fut.result()
            except Exception as exc:  # noqa: BLE001
                rec = None
                print(f"  [err] {slug}: {exc}")
            if rec:
                products[slug] = rec
            else:
                failed.append(slug)
            if done % 25 == 0 or done == len(futures):
                print(f"  parsed {done}/{len(futures)} (ok={len(products)}, failed={len(failed)})")

    catalog = sorted(products.values(), key=lambda p: p["name"].lower())
    OUT_PATH.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {len(catalog)} products to {OUT_PATH}")
    if failed:
        print(f"{len(failed)} slugs failed to parse (redirect-only snapshots or junk):")
        print("  " + ", ".join(sorted(failed)[:40]) + (" ..." if len(failed) > 40 else ""))


if __name__ == "__main__":
    main()
