"""API request/response schemas.

The response schema is *non-negotiable* per the assignment: deviating breaks the
automated evaluator. These Pydantic models are the single source of truth and are
validated on the way out so we can never emit a malformed response.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class ChatMessage(BaseModel):
    """One turn in the stateless conversation history."""

    role: Literal["user", "assistant", "system"]
    content: str

    @field_validator("content")
    @classmethod
    def _content_not_none(cls, v: str) -> str:
        # Be lenient about whitespace but never allow None to slip through.
        return v if v is not None else ""


class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(default_factory=list)


class Recommendation(BaseModel):
    """A single recommended assessment.

    Exactly the three fields the evaluator reads. `test_type` is the SHL code
    string (e.g. "K", "P", "K,S"). Extra catalog metadata is deliberately kept
    out of the scored payload and surfaced only in the human-readable `reply`.
    """

    name: str
    url: str
    test_type: str = ""


class ChatResponse(BaseModel):
    reply: str
    recommendations: List[Recommendation] = Field(default_factory=list)
    end_of_conversation: bool = False

    @field_validator("recommendations")
    @classmethod
    def _cap_recommendations(cls, v: List[Recommendation]) -> List[Recommendation]:
        # Schema allows 1-10 items when committing; never emit more than 10.
        return v[:10]


class HealthResponse(BaseModel):
    status: str = "ok"
