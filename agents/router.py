"""
router.py
---------
Very small keyword-based router that decides which agent should handle a
question.  Comparison keywords are checked before register keywords so a
question like "compare the control register of A vs B" routes to compare.
"""

REGISTER_KEYWORDS = ["register", "bit", "field", "address", "reg", "bits"]
COMPARE_KEYWORDS = ["compare", "vs", "versus", "difference", "between"]


def route(question: str) -> str:
    """Return one of: "register", "compare", or "datasheet"."""
    q = question.lower()

    # Comparison intent takes priority.
    if any(kw in q for kw in COMPARE_KEYWORDS):
        return "compare"

    # Register-level intent (whole-word-ish check to avoid false hits).
    words = q.replace("?", " ").replace(",", " ").split()
    if any(kw in words for kw in REGISTER_KEYWORDS):
        return "register"

    # Default: general datasheet Q&A.
    return "datasheet"
