"""Shared constants: SHL test-type taxonomy and canonical URL helpers."""

from __future__ import annotations

# SHL's single-letter "Test Type" codes -> human-readable category ("Keys").
# Sourced from the product-catalogue tooltip legend.
TEST_TYPE_MAP = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgment",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}

# Canonical public URL scheme (matches the sample conversation traces).
CANONICAL_VIEW_PREFIX = "https://www.shl.com/products/product-catalog/view/"

# "Default battery" anchors: SHL's flagship personality and cognitive instruments.
# The sample traces almost always layer these onto a role-based shortlist, so we
# make sure they're always available for the model to choose (it still decides
# whether to include them).
DEFAULT_BATTERY_SLUGS = (
    "occupational-personality-questionnaire-opq32r",  # personality (P)
    "shl-verify-interactive-g",                        # cognitive ability (A)
)


def canonical_url(slug: str) -> str:
    return f"{CANONICAL_VIEW_PREFIX}{slug.strip('/')}/"


def keys_from_test_type(test_type: str) -> str:
    """Render a comma test_type code string (e.g. 'K,S') into human categories."""
    codes = [c.strip().upper() for c in test_type.split(",") if c.strip()]
    seen: list[str] = []
    for c in codes:
        label = TEST_TYPE_MAP.get(c)
        if label and label not in seen:
            seen.append(label)
    return ", ".join(seen)
