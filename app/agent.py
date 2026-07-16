"""The conversational agent: one stateless turn = retrieve → single LLM call →
ground → render.

Grounding guarantee: the LLM picks assessments by candidate NUMBER; we map those
numbers to catalog records locally, so every returned URL/test_type comes from the
catalog no matter what the model writes. The reply table is rendered by us from
those records, which also lets a later turn reconstruct the shortlist from history
(the service is stateless).
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional, Tuple

from .catalog import Catalog, Product, get_catalog
from .config import settings
from .constants import DEFAULT_BATTERY_SLUGS
from .llm import LLMClient, llm
from .prompts import SYSTEM, build_prompt
from .relationships import FamilyIndex
from .retrieval import HybridRetriever, get_retriever
from .schemas import ChatMessage, ChatResponse, Recommendation

logger = logging.getLogger(__name__)

_VIEW_URL_RE = re.compile(r"/products/product-catalog/view/([a-z0-9\-]+)/", re.I)
_CONFIRM_RE = re.compile(
    r"\b(perfect|confirmed?|that works|locking it in|lock it in|sounds good|looks good|"
    r"that's it|thats it|good to go|we'?re good|final(ize|ise)?d?|keep (it|the shortlist))\b",
    re.I,
)

# Template field parsers.
_ACTION_RE = re.compile(r"^\s*ACTION:\s*([a-z]+)", re.I | re.M)
_END_RE = re.compile(r"^\s*END:\s*(true|false)", re.I | re.M)
_PICKS_RE = re.compile(r"^\s*PICKS:\s*([0-9,\s]*)", re.I | re.M)
_REPLY_RE = re.compile(r"REPLY:\s*(.*)", re.I | re.S)

_VALID_ACTIONS = {"clarify", "recommend", "refine", "compare", "refuse"}


class Agent:
    def __init__(
        self,
        catalog: Optional[Catalog] = None,
        retriever: Optional[HybridRetriever] = None,
        client: Optional[LLMClient] = None,
    ) -> None:
        self.catalog = catalog or get_catalog()
        self.retriever = retriever or get_retriever()
        self.llm = client or llm
        self.family = FamilyIndex(self.catalog)

    # ---------------- history helpers ----------------
    @staticmethod
    def _conversation_text(messages: List[ChatMessage]) -> str:
        out = []
        for m in messages:
            if m.role == "system":
                continue
            who = "User" if m.role == "user" else "Assistant"
            out.append(f"{who}: {m.content.strip()}")
        return "\n".join(out)

    @staticmethod
    def _user_texts(messages: List[ChatMessage]) -> List[str]:
        return [m.content.strip() for m in messages if m.role == "user" and m.content.strip()]

    def _prior_shortlist(self, messages: List[ChatMessage]) -> List[Product]:
        """Reconstruct the last shortlist from catalog URLs in the most recent
        assistant message that carried one (service is stateless)."""
        for m in reversed(messages):
            if m.role != "assistant":
                continue
            slugs = _VIEW_URL_RE.findall(m.content)
            if not slugs:
                continue
            products, seen = [], set()
            for slug in slugs:
                p = self.catalog.get_by_slug(slug.lower())
                if p and p.slug not in seen:
                    seen.add(p.slug)
                    products.append(p)
            if products:
                return products
        return []

    # ---------------- retrieval query ----------------
    def _retrieval_query(self, messages: List[ChatMessage]) -> str:
        """Accumulate constraints from all user turns, weighting the latest."""
        users = self._user_texts(messages)
        if not users:
            return ""
        return " ".join(users) + "  " + users[-1]  # latest repeated for recency emphasis

    # ---------------- rendering ----------------
    @staticmethod
    def render_table(products: List[Product]) -> str:
        if not products:
            return ""
        header = (
            "| # | Name | Test Type | Keys | Duration | URL |\n"
            "|---|------|-----------|------|----------|-----|"
        )
        rows = []
        for i, p in enumerate(products, 1):
            dur = p.assessment_length or (f"{p.duration_minutes} minutes" if p.duration_minutes else "—")
            rows.append(f"| {i} | {p.name} | {p.test_type or '—'} | {p.keys or '—'} | {dur} | <{p.url}> |")
        return header + "\n" + "\n".join(rows)

    def _to_recs(self, products: List[Product]) -> List[Recommendation]:
        return [Recommendation(name=p.name, url=p.url, test_type=p.test_type) for p in products]

    # ---------------- turn budget ----------------
    def _must_commit(self, messages: List[ChatMessage]) -> bool:
        return (len(messages) + 1) >= settings.max_turns

    # ---------------- deterministic vague-input gate ----------------
    # Filler words stripped when judging whether a first ask is a "bare role".
    _FILLER = {
        "i", "we", "am", "is", "are", "a", "an", "the", "for", "to", "of", "and", "in", "on",
        "hiring", "hire", "need", "needs", "needed", "looking", "want", "wanting", "seeking",
        "role", "roles", "position", "positions", "job", "jobs", "solution", "solutions",
        "assessment", "assessments", "test", "tests", "help", "please", "our", "us", "this",
        "that", "some", "recommend", "you", "me", "find", "build", "shortlist", "candidate",
        "candidates", "people", "team", "pool", "new", "good", "right",
    }

    def _is_bare_first_ask(self, messages: List[ChatMessage], prior: List[Product], must_commit: bool) -> bool:
        """High-precision detector for a vague opening turn (a bare role/title with
        no qualifiers). Firing this forces a clarify deterministically, so the
        'no recommend on turn 1 for a vague query' probe never depends on a weak
        model's judgement."""
        if prior or must_commit:
            return False
        users = self._user_texts(messages)
        if len(users) != 1:
            return False
        text = users[0].strip().lower()
        if any(ch.isdigit() for ch in text) or len(text) > 60:
            return False  # a JD, a length, or otherwise specific
        content = [w for w in re.findall(r"[a-z][a-z+.#]*", text) if w not in self._FILLER]
        return len(content) <= 3

    def _deterministic_clarify(self) -> ChatResponse:
        return ChatResponse(
            reply=(
                "Happy to help narrow this down. To recommend the right SHL assessments, could you tell me "
                "a bit more — the seniority level and the key skills or focus area of the role?"
            ),
            recommendations=[],
            end_of_conversation=False,
        )

    # ---------------- main ----------------
    def respond(self, messages: List[ChatMessage]) -> ChatResponse:
        if not self._user_texts(messages):
            return ChatResponse(
                reply="Hi! Tell me about the role you're hiring for and I'll recommend SHL assessments.",
                recommendations=[],
                end_of_conversation=False,
            )

        prior = self._prior_shortlist(messages)
        must_commit = self._must_commit(messages)

        # Deterministic guard: a bare opening role always clarifies, independent of
        # the model — makes the vague-turn-1 behavior probe robust and saves a call.
        if self._is_bare_first_ask(messages, prior, must_commit):
            return self._deterministic_clarify()

        if not settings.llm_enabled:
            return self._fallback(self._retrieval_query(messages), prior)

        # Build a unified, de-duplicated candidate pool: prior shortlist first
        # (so refine/compare can reference it), then fresh retrieval hits.
        query = self._retrieval_query(messages)
        retrieved = [h.product for h in self.retriever.search(query)]
        pool: List[Product] = list(prior)
        seen = {p.slug for p in prior}
        for p in retrieved:
            if p.slug not in seen:
                seen.add(p.slug)
                pool.append(p)
        # Ensure the default-battery anchors (OPQ32r, Verify G+) are always
        # selectable — the traces layer these onto most role-based shortlists.
        for slug in DEFAULT_BATTERY_SLUGS:
            if slug not in seen:
                anchor = self.catalog.get_by_slug(slug)
                if anchor:
                    seen.add(slug)
                    pool.append(anchor)
        # Knowledge-graph expansion: pull in report/variant siblings of the
        # retrieved instruments (e.g. OPQ32r -> its report family) so the model
        # can complete a battery it otherwise couldn't see.
        for p in self.family.expand(pool, limit=12):
            if p.slug not in seen:
                seen.add(p.slug)
                pool.append(p)
        pool = pool[:48]  # cap prompt size (token budget)

        turn_info = f"Turn {len(messages) + 1} of {settings.max_turns} max."
        if must_commit:
            turn_info += " This is the FINAL turn — you MUST commit to a shortlist (do not clarify)."

        prompt = build_prompt(
            self._conversation_text(messages),
            pool,
            {p.slug for p in prior},
            turn_info=turn_info,
        )

        try:
            raw = self.llm.complete(prompt, system=SYSTEM, temperature=0.1, max_tokens=900)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM unavailable (%s); using retrieval fallback.", exc)
            return self._fallback(query, prior)

        return self._assemble(raw, pool, prior, messages, must_commit)

    def _assemble(
        self,
        raw: str,
        pool: List[Product],
        prior: List[Product],
        messages: List[ChatMessage],
        must_commit: bool,
    ) -> ChatResponse:
        action = self._parse_action(raw)
        picks = self._parse_picks(raw, pool)
        reply = self._parse_reply(raw)
        end = self._parse_end(raw)
        latest_user = self._user_texts(messages)[-1]

        # Out of turns -> force a commit even if the model tried to clarify/refuse.
        if must_commit and action in {"clarify", "refuse"}:
            action = "refine" if prior else "recommend"
            if not picks:
                picks = prior or pool[:5]

        if action in {"clarify", "refuse"}:
            if not reply:
                reply = (
                    "Could you tell me a bit more about the role and level?"
                    if action == "clarify"
                    else "I can only help with selecting SHL assessments — happy to keep building your shortlist."
                )
            return ChatResponse(reply=reply, recommendations=[], end_of_conversation=False)

        # recommend / refine / compare
        if not picks:
            picks = prior or pool[:5]
        picks = picks[: settings.max_recommendations]

        if not reply:
            reply = "Here is a shortlist based on what you've described."
        if not end and _CONFIRM_RE.search(latest_user) and picks:
            end = True

        table = self.render_table(picks)
        full_reply = f"{reply}\n\n{table}" if table else reply
        return ChatResponse(
            reply=full_reply,
            recommendations=self._to_recs(picks),
            end_of_conversation=end,
        )

    # ---------------- template parsing ----------------
    @staticmethod
    def _parse_action(raw: str) -> str:
        m = _ACTION_RE.search(raw)
        act = (m.group(1).lower() if m else "recommend")
        return act if act in _VALID_ACTIONS else "recommend"

    @staticmethod
    def _parse_end(raw: str) -> bool:
        m = _END_RE.search(raw)
        return bool(m) and m.group(1).lower() == "true"

    def _parse_picks(self, raw: str, pool: List[Product]) -> List[Product]:
        m = _PICKS_RE.search(raw)
        if not m:
            return []
        out, seen = [], set()
        for tok in re.findall(r"\d+", m.group(1)):
            idx = int(tok)
            if 0 <= idx < len(pool) and idx not in seen:
                seen.add(idx)
                out.append(pool[idx])
        return out

    @staticmethod
    def _parse_reply(raw: str) -> str:
        m = _REPLY_RE.search(raw)
        if not m:
            return ""
        # Strip anything that leaked after the prose (defensive).
        text = m.group(1).strip()
        # Drop an accidental trailing table if the model added one.
        text = re.split(r"\n\s*\|", text)[0].strip()
        return text

    # ---------------- fallback (no LLM) ----------------
    def _fallback(self, query: str, prior: List[Product]) -> ChatResponse:
        if prior:
            products, prose = prior, "Here is your current shortlist."
        else:
            products = [h.product for h in self.retriever.search(query, top_k=5)][:5]
            prose = "Based on your request, here are the closest SHL assessments."
        table = self.render_table(products)
        return ChatResponse(
            reply=f"{prose}\n\n{table}" if table else prose,
            recommendations=self._to_recs(products),
            end_of_conversation=False,
        )


_agent: Optional[Agent] = None


def get_agent() -> Agent:
    global _agent
    if _agent is None:
        _agent = Agent()
    return _agent
