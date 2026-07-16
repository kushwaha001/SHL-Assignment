"""Assemble data/catalog.json from all locally-available sources — no network.

The live SHL catalog is gone and the Internet Archive rate-limits hard, so we
build the catalog from what we can get cheaply and enrich opportunistically:

  1. Cached archived HTML (data/raw_html/*.html) — full metadata incl. description.
  2. The provided sample-conversation tables — name, test type, keys, duration,
     languages for every product they mention (~50).
  3. Slug list (data/slug_snapshots.json) — every product's canonical URL; the
     slug itself carries the product keywords, so name-derived entries still
     retrieve well lexically.

Precedence per slug: cached HTML  >  trace table  >  slug-derived.
Re-running after the enrichment crawler adds HTML pages upgrades those records.

Run:  python -m scraper.build_catalog
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.constants import canonical_url, keys_from_test_type  # noqa: E402
from scraper.scrape_catalog import parse_product  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw_html"
SNAP = DATA_DIR / "slug_snapshots.json"
TRACES_DIR = Path(__file__).resolve().parent.parent / "GenAI_SampleConversations"
OUT = DATA_DIR / "catalog.json"

_URL_RE = re.compile(r"<(https?://[^>]+/view/([^/>]+)/)>")


def _slug_to_name(slug: str) -> str:
    """Reconstruct a readable name from a slug (best-effort; retrieval-friendly)."""
    words = slug.replace("_", "-").split("-")
    small = {"and", "of", "the", "for", "in", "to", "a", "an"}
    out: List[str] = []
    for w in words:
        if not w:
            continue
        if w.lower() in {"new", "r"}:
            out.append(f"({w.capitalize()})")
        elif w.lower() in small and out:
            out.append(w.lower())
        elif w.isupper() or len(w) <= 3:
            out.append(w.upper() if w.isalpha() and len(w) <= 3 else w.capitalize())
        else:
            out.append(w.capitalize())
    return " ".join(out)


def parse_trace_rows() -> Dict[str, dict]:
    """Extract rich product rows from every table in the sample conversations."""
    out: Dict[str, dict] = {}
    for md in sorted(TRACES_DIR.glob("*.md")):
        for line in md.read_text(encoding="utf-8").splitlines():
            if "/view/" not in line or not line.strip().startswith("|"):
                continue
            m = _URL_RE.search(line)
            if not m:
                continue
            slug = m.group(2).lower()
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) < 7:
                continue
            name, test_type, keys, duration, languages = cells[1], cells[2], cells[3], cells[4], cells[5]
            test_type = re.sub(r"\s*,\s*", ",", test_type)
            rec = out.setdefault(slug, {})
            # First occurrence wins for name; fill blanks otherwise.
            rec.setdefault("name", name)
            rec.setdefault("test_type", test_type)
            rec.setdefault("keys", keys)
            if duration and duration not in {"—", "-", ""}:
                rec.setdefault("assessment_length", duration)
            if languages and languages not in {"—", "-", ""}:
                rec.setdefault("languages", languages)
    return out


def parse_cached_html() -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    if not RAW_DIR.exists():
        return out
    for f in RAW_DIR.glob("*.html"):
        slug = f.stem
        try:
            rec = parse_product(f.read_text(encoding="utf-8", errors="ignore"), slug)
        except Exception:  # noqa: BLE001
            rec = None
        if rec:
            out[slug] = rec
    return out


def _duration_minutes(text: str) -> Optional[int]:
    m = re.search(r"(\d+)", text or "")
    return int(m.group(1)) if m else None


def main() -> None:
    snapshots = json.loads(SNAP.read_text()) if SNAP.exists() else {}
    slugs = sorted(snapshots.keys()) or []

    html_recs = parse_cached_html()
    trace_recs = parse_trace_rows()
    # Include any slugs that appear only in traces (safety).
    all_slugs = sorted(set(slugs) | set(html_recs) | set(trace_recs))

    catalog: List[dict] = []
    n_html = n_trace = n_slug = 0
    for slug in all_slugs:
        if slug in html_recs:
            catalog.append(html_recs[slug])
            n_html += 1
            continue
        base = {
            "slug": slug,
            "url": canonical_url(slug),
            "description": "",
            "job_levels": "",
            "languages": "",
            "assessment_length": "",
            "duration_minutes": None,
            "remote_testing": None,
            "adaptive_irt": None,
        }
        if slug in trace_recs:
            t = trace_recs[slug]
            tt = t.get("test_type", "")
            base.update(
                name=t.get("name") or _slug_to_name(slug),
                test_type=tt,
                keys=t.get("keys") or keys_from_test_type(tt),
                languages=t.get("languages", ""),
                assessment_length=t.get("assessment_length", ""),
                duration_minutes=_duration_minutes(t.get("assessment_length", "")),
            )
            n_trace += 1
        else:
            base.update(name=_slug_to_name(slug), test_type="", keys="")
            n_slug += 1
        catalog.append(base)

    catalog.sort(key=lambda p: p["name"].lower())
    OUT.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(catalog)} products to {OUT}")
    print(f"  from cached HTML (rich): {n_html}")
    print(f"  from trace tables:       {n_trace}")
    print(f"  slug-derived (name only):{n_slug}")
    with_desc = sum(1 for p in catalog if p.get("description"))
    print(f"  with description:        {with_desc}")


if __name__ == "__main__":
    main()
