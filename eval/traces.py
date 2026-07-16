"""Parse the provided sample conversation traces (GenAI_SampleConversations/*.md).

Each trace is a persona conversation. We extract:
  * user_turns   — the ordered user messages (the persona's inputs), and
  * gold         — the expected final shortlist (the markdown table in the last
                   turn, i.e. the accepted recommendations), as (name, url) pairs.

These drive the local Recall@K evaluation. The real grader uses an LLM-simulated
user; scripted replay of the persona's turns is a faithful-enough dev proxy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

TRACES_DIR = Path(__file__).resolve().parent.parent / "GenAI_SampleConversations"

_URL_RE = re.compile(r"<(https?://[^>]+)>")
_TABLE_ROW_RE = re.compile(r"^\s*\|(.+)\|\s*$")


@dataclass
class Trace:
    id: str
    user_turns: List[str] = field(default_factory=list)
    gold: List[Tuple[str, str]] = field(default_factory=list)  # (name, url)

    @property
    def gold_urls(self) -> set:
        return {normalize_url(u) for _, u in self.gold}


def normalize_url(url: str) -> str:
    url = url.strip().strip("<>").split("?")[0]
    url = url.replace("http://", "https://")
    if not url.endswith("/"):
        url += "/"
    # Normalize both catalog URL schemes to a canonical slug key.
    m = re.search(r"/view/([^/]+)/", url)
    return f"view/{m.group(1).lower()}/" if m else url.lower()


def _parse_tables(lines: List[str]) -> List[List[Tuple[str, str]]]:
    """Return each markdown table as a list of (name, url) rows."""
    tables: List[List[Tuple[str, str]]] = []
    current: List[Tuple[str, str]] = []
    in_table = False
    for line in lines:
        m = _TABLE_ROW_RE.match(line)
        if m:
            cells = [c.strip() for c in m.group(1).split("|")]
            # Skip header row (contains "Name") and separator (---).
            if any(set(c) <= set("-: ") for c in cells) or "Name" in cells:
                in_table = True
                continue
            url_m = _URL_RE.search(line)
            if url_m and len(cells) >= 2:
                name = cells[1]
                current.append((name, url_m.group(1)))
            in_table = True
        else:
            if in_table and current:
                tables.append(current)
                current = []
            in_table = False
    if current:
        tables.append(current)
    return tables


def _parse_user_turns(text: str) -> List[str]:
    """Collect each '**User**' block's blockquote content, in order."""
    turns: List[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() == "**User**":
            # Gather following blockquote lines.
            j = i + 1
            quote: List[str] = []
            while j < len(lines):
                s = lines[j].strip()
                if s.startswith(">"):
                    content = s.lstrip(">").strip()
                    if content:
                        quote.append(content)
                elif s == "" and not quote:
                    pass  # blank between label and quote
                elif s == "":
                    if quote:
                        break
                else:
                    if quote:
                        break
                j += 1
            if quote:
                turns.append("\n".join(quote))
            i = j
        else:
            i += 1
    return turns


def parse_trace(path: Path) -> Trace:
    text = path.read_text(encoding="utf-8")
    user_turns = _parse_user_turns(text)
    tables = _parse_tables(text.splitlines())
    gold = tables[-1] if tables else []
    return Trace(id=path.stem, user_turns=user_turns, gold=gold)


def load_traces(traces_dir: Path = TRACES_DIR) -> List[Trace]:
    paths = sorted(traces_dir.glob("*.md"), key=lambda p: (len(p.stem), p.stem))
    return [parse_trace(p) for p in paths]


if __name__ == "__main__":
    for t in load_traces():
        print(f"{t.id}: {len(t.user_turns)} user turns, {len(t.gold)} gold items")
        for name, url in t.gold:
            print(f"    - {name}  ->  {normalize_url(url)}")
