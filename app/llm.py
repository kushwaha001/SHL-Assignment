"""Multi-provider LLM wrapper with rotation and a wall-clock budget.

Why multi-provider: the Gemini free tier is capped per-model-per-day (~20), too
low for the grader's load. Groq's free tier is far larger (~14k/day) and its Llama
models follow our line-tagged template reliably. So we rotate Groq-first (bulk
free quota) and fall back to Gemini — all free, no billing.

Everything speaks the same simple contract: a text `complete()` that returns the
model's raw string (the caller parses the template). Provider specifics (Gemini
SDK vs Groq's OpenAI-compatible HTTP endpoint) live here and nowhere else.
"""

from __future__ import annotations

import logging
import time
from typing import List, Optional, Tuple

import requests

from .config import settings

logger = logging.getLogger(__name__)

_genai = None
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class _RateLimited(Exception):
    """Raised on a provider rate-limit that resets quickly (worth a short retry)."""

    def __init__(self, retry_after: float) -> None:
        self.retry_after = retry_after


def _ensure_gemini():
    global _genai
    if _genai is not None:
        return _genai
    import google.generativeai as genai  # type: ignore

    genai.configure(api_key=settings.gemini_api_key)
    _genai = genai
    return _genai


class LLMClient:
    def __init__(self, rotation: Optional[List[Tuple[str, str]]] = None) -> None:
        self.rotation = rotation or settings.provider_rotation
        self.timeout = settings.llm_timeout_seconds
        self.total_budget = settings.llm_total_budget_seconds

    # ---- providers ----
    def _call_gemini(self, model_name, prompt, system, temperature, max_tokens, timeout) -> str:
        genai = _ensure_gemini()
        model = genai.GenerativeModel(
            model_name=model_name,
            system_instruction=system,
            generation_config={"temperature": temperature, "max_output_tokens": max_tokens},
        )
        resp = model.generate_content(prompt, request_options={"timeout": timeout})
        return (resp.text or "").strip()

    def _call_groq(self, model_name, prompt, system, temperature, max_tokens, timeout) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        r = requests.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
            json={
                "model": model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=timeout,
        )
        if r.status_code == 429:
            # Groq's token-per-minute bucket refills quickly; a short wait usually
            # clears it, so signal a retry rather than abandoning the best model.
            raise _RateLimited(float(r.headers.get("retry-after", 2)))
        r.raise_for_status()
        return (r.json()["choices"][0]["message"]["content"] or "").strip()

    def _call(self, provider, model_name, prompt, system, temperature, max_tokens, timeout) -> str:
        if provider == "groq":
            return self._call_groq(model_name, prompt, system, temperature, max_tokens, timeout)
        return self._call_gemini(model_name, prompt, system, temperature, max_tokens, timeout)

    # ---- public ----
    def complete(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:
        """Return text, rotating (provider, model) on error within a time budget.

        Quota/5xx errors fail fast and rotate cheaply; a genuine hang can't stack
        across providers because we stop once the remaining budget is too small.
        """
        start = time.monotonic()
        last_err: Optional[Exception] = None
        for provider, model_name in self.rotation:
            # Up to two tries per model: one immediate, one after a short wait if
            # the failure was a fast-resetting rate limit.
            for attempt in range(2):
                remaining = self.total_budget - (time.monotonic() - start)
                if remaining < 3:
                    return self._giveup(last_err)
                try:
                    out = self._call(
                        provider, model_name, prompt, system, temperature, max_tokens,
                        min(self.timeout, remaining),
                    )
                    if out:
                        return out
                    break  # empty output -> rotate
                except _RateLimited as rl:
                    last_err = rl
                    remaining = self.total_budget - (time.monotonic() - start)
                    if attempt == 0 and remaining > rl.retry_after + 3:
                        time.sleep(min(rl.retry_after, 5))
                        continue  # retry same (best) model
                    break  # rotate
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    logger.warning("%s:%s failed (%s); rotating.", provider, model_name, type(exc).__name__)
                    break  # rotate
        return self._giveup(last_err)

    @staticmethod
    def _giveup(last_err: Optional[Exception]) -> str:
        raise RuntimeError(f"All providers failed within budget. Last error: {last_err}")


llm = LLMClient()
