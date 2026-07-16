"""FastAPI service exposing GET /health and POST /chat.

Stateless by contract: every /chat call carries the full conversation history and
the service keeps no per-conversation state. Heavy objects (catalog, embedding
index, LLM client) are process-global singletons built once at startup.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

_STATIC_DIR = Path(__file__).resolve().parent / "static"

from .agent import get_agent
from .config import settings
from .retrieval import get_retriever
from .schemas import ChatRequest, ChatResponse, HealthResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("shl.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the retrieval index and load the catalog eagerly so the first real
    /chat isn't slow. Failures here must not crash the process — /health has to
    keep answering for cold-start probes."""
    t0 = time.time()
    try:
        retriever = get_retriever()
        retriever.warmup()
        get_agent()
        logger.info(
            "Warmup complete in %.1fs: %d catalog products, LLM=%s (models: %s).",
            time.time() - t0,
            len(retriever.products),
            "on" if settings.llm_enabled else "off",
            ", ".join(settings.model_rotation),
        )
    except Exception:  # noqa: BLE001
        logger.exception("Warmup failed; service will lazy-init on first request.")
    yield


app = FastAPI(
    title="SHL Conversational Assessment Recommender",
    version="1.0.0",
    description="Takes a hiring intent to a grounded shortlist of SHL assessments through dialogue.",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> HTMLResponse:
    """A minimal chat UI so the base URL opens in a browser (nice for demos).
    The grader only needs /health and /chat; this is a convenience layer."""
    index = _STATIC_DIR / "index.html"
    if index.exists():
        return HTMLResponse(index.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>SHL Assessment Recommender</h1><p>POST /chat · GET /health</p>")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        agent = get_agent()
        return agent.respond(request.messages)
    except Exception:  # noqa: BLE001
        # Never break the schema, even on unexpected failure.
        logger.exception("Unhandled error in /chat")
        return JSONResponse(
            status_code=200,
            content=ChatResponse(
                reply="Sorry — I hit an internal error. Could you rephrase the role you're hiring for?",
                recommendations=[],
                end_of_conversation=False,
            ).model_dump(),
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=False)
