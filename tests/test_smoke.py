"""Smoke tests: schema compliance, health, and catalog-grounding.

These run on the deterministic no-LLM fallback path (GEMINI_API_KEY cleared before
import) so they're fast, free, and hermetic — they validate the hard-eval
guarantees (valid schema, in-catalog URLs, <=10 items) independent of the model.
"""

import os

# Must be set before importing the app so settings sees an empty key.
os.environ["GEMINI_API_KEY"] = ""

import pytest
from fastapi.testclient import TestClient

from app.catalog import get_catalog
from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_chat_schema_keys():
    r = client.post("/chat", json={"messages": [{"role": "user", "content": "Hiring a Java developer"}]})
    assert r.status_code == 200
    body = r.json()
    assert set(body.keys()) == {"reply", "recommendations", "end_of_conversation"}
    assert isinstance(body["reply"], str)
    assert isinstance(body["recommendations"], list)
    assert isinstance(body["end_of_conversation"], bool)


def test_recommendations_are_in_catalog_and_capped():
    catalog_urls = {p.url for p in get_catalog().products}
    r = client.post("/chat", json={"messages": [{"role": "user", "content": "Docker and Kubernetes engineer"}]})
    body = r.json()
    assert len(body["recommendations"]) <= 10
    for rec in body["recommendations"]:
        assert set(rec.keys()) == {"name", "url", "test_type"}
        assert rec["url"] in catalog_urls  # never a hallucinated URL


def test_empty_messages_is_safe():
    r = client.post("/chat", json={"messages": []})
    assert r.status_code == 200
    assert r.json()["recommendations"] == []


def test_recommendation_urls_use_canonical_scheme():
    r = client.post("/chat", json={"messages": [{"role": "user", "content": "SQL database test"}]})
    for rec in r.json()["recommendations"]:
        assert rec["url"].startswith("https://www.shl.com/products/product-catalog/view/")
