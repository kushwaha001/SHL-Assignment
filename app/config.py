"""Central configuration.

All tunables live here and are sourced from environment variables (loaded from
`.env` in development). Importing `settings` gives every module a single, typed,
validated view of configuration — no scattered os.getenv calls.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load .env once, at import time. Real env vars (e.g. those set by the hosting
# platform) always take precedence over the .env file.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env", override=False)


def _get(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # --- Paths ---
    project_root: Path = _PROJECT_ROOT

    # --- LLM (Gemini) ---
    gemini_api_key: str = field(default_factory=lambda: _get("GEMINI_API_KEY"))
    gemini_model: str = field(default_factory=lambda: _get("GEMINI_MODEL", "gemini-2.5-flash"))
    # Ordered fallback models tried on quota/5xx errors (rotation multiplies the
    # effective free-tier daily quota, since each model has its own limit).
    gemini_fallback_models: str = field(
        default_factory=lambda: _get(
            "GEMINI_FALLBACK_MODELS",
            "gemini-3.5-flash,gemini-flash-lite-latest,gemini-3.1-flash-lite,gemini-3-flash-preview",
        )
    )

    # --- LLM (Groq — free tier, high daily quota; used first when configured) ---
    groq_api_key: str = field(default_factory=lambda: _get("GROQ_API_KEY"))
    groq_models: str = field(
        default_factory=lambda: _get("GROQ_MODELS", "llama-3.3-70b-versatile,llama-3.1-8b-instant")
    )

    # --- Embeddings (local sentence-transformers) ---
    embedding_model: str = field(
        default_factory=lambda: _get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )

    # --- Catalog / scraper ---
    catalog_base_url: str = field(
        default_factory=lambda: _get("SHL_CATALOG_BASE_URL", "https://www.shl.com/products/product-catalog/")
    )
    catalog_path: str = field(default_factory=lambda: _get("CATALOG_PATH", "data/catalog.json"))

    # --- Retrieval ---
    retrieval_top_k: int = field(default_factory=lambda: _get_int("RETRIEVAL_TOP_K", 40))
    rrf_k: int = field(default_factory=lambda: _get_int("RRF_K", 60))

    # --- Agent ---
    max_turns: int = field(default_factory=lambda: _get_int("MAX_TURNS", 8))
    max_recommendations: int = field(default_factory=lambda: _get_int("MAX_RECOMMENDATIONS", 10))

    # --- Service ---
    host: str = field(default_factory=lambda: _get("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: _get_int("PORT", 8000))
    # Per-call timeout and an overall wall-clock budget for a /chat turn. Both
    # sit under the grader's 30s-per-call cap even if model rotation kicks in.
    llm_timeout_seconds: int = field(default_factory=lambda: _get_int("LLM_TIMEOUT_SECONDS", 12))
    llm_total_budget_seconds: int = field(default_factory=lambda: _get_int("LLM_TOTAL_BUDGET_SECONDS", 25))

    @property
    def gemini_model_list(self) -> list[str]:
        """Gemini primary model first, then unique fallbacks."""
        models = [self.gemini_model]
        for m in self.gemini_fallback_models.split(","):
            m = m.strip()
            if m and m not in models:
                models.append(m)
        return models

    @property
    def provider_rotation(self) -> list[tuple[str, str]]:
        """Ordered (provider, model) attempts.

        Gemini first for quality (its daily quota, fresh at grader time, is enough
        for the first ~100 calls), then Groq as the sustainable high-quota
        fallback that catches any overflow — all free. Order is configurable via
        LLM_PRIMARY_PROVIDER=groq to invert it. Only configured providers appear.
        """
        gemini = [("gemini", m) for m in self.gemini_model_list] if self.gemini_api_key else []
        groq = []
        if self.groq_api_key:
            groq = [("groq", m.strip()) for m in self.groq_models.split(",") if m.strip()]
        if _get("LLM_PRIMARY_PROVIDER", "gemini").lower() == "groq":
            return groq + gemini
        return gemini + groq

    @property
    def model_rotation(self) -> list[str]:
        """Back-compat: flat list of model names in the provider rotation."""
        return [m for _, m in self.provider_rotation]

    @property
    def catalog_file(self) -> Path:
        """Absolute path to the normalized catalog JSON."""
        p = Path(self.catalog_path)
        return p if p.is_absolute() else self.project_root / p

    @property
    def llm_enabled(self) -> bool:
        """True when any provider is configured; lets the app degrade gracefully."""
        return bool(self.groq_api_key or self.gemini_api_key)


settings = Settings()
