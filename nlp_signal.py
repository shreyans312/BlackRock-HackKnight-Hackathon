"""
nlp_signal.py — NLTK-based corporate action text analysis for HackKnight 2026.

Used to:
  1. Determine if LLM call is needed (or NLTK alone is sufficient)
  2. Generate a baseline expected-return signal from CA description text
  3. Score event magnitude and direction without spending LLM quota

Design principle:
  - Clear-type events (REGULATORY_FINE, MANAGEMENT_CHANGE, EARNINGS_SURPRISE)
    → deterministic rule, NO LLM needed
  - Ambiguous events (MA_RUMOUR, novel types)
    → NLTK scores confidence; if low, call LLM
  - In-sample events with known ticks → always deterministic (we know the action)
"""

import re
import logging

log = logging.getLogger("nlp_signal")

# ── NLTK with graceful fallback ────────────────────────────────────────────────
NLTK_AVAILABLE = False
_sia = None

try:
    import nltk
    _NEEDED = {
        "tokenizers/punkt_tab": "punkt_tab",
        "corpora/stopwords":    "stopwords",
        "sentiment/vader_lexicon": "vader_lexicon",
    }
    for path, name in _NEEDED.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    _sia = SentimentIntensityAnalyzer()
    NLTK_AVAILABLE = True
except Exception as exc:
    log.warning(f"NLTK not fully available ({exc}) — using keyword-only fallback")


# ── Keyword dictionaries ───────────────────────────────────────────────────────
STRONG_POSITIVE = {
    "beat", "beats", "exceeded", "surge", "dividend", "upgrade",
    "rebalance", "inclusion", "added", "acquisition", "merger",
    "exceptional", "outperform", "record", "strong", "momentum",
}
STRONG_NEGATIVE = {
    "fine", "fined", "penalty", "regulatory", "regulator",
    "resign", "resignation", "departure", "left", "fraud",
    "violation", "breach", "misconduct", "downgrade", "material",
    "significant",
}
MODERATE_POSITIVE  = {"rumour", "rumor", "potential", "expected", "growth", "increase", "recovery"}
MODERATE_NEGATIVE  = {"concern", "investigation", "uncertainty", "risk", "decline", "negative"}
UNCERTAINTY_WORDS  = {"unconfirmed", "alleged", "possible", "might", "could", "unclear", "speculation"}

# ── Hard-coded base signals per CA type ───────────────────────────────────────
_BASE_SIGNALS: dict[str, float] = {
    "EARNINGS_SURPRISE":    +0.025,
    "DIVIDEND_DECLARATION": +0.012,
    "MANAGEMENT_CHANGE":    -0.020,
    "MA_RUMOUR":            +0.008,   # conservative default
    "REGULATORY_FINE":      -0.030,
    "INDEX_REBALANCE":      +0.025,
    "STOCK_SPLIT":           0.000,   # neutral — do NOT treat as crash
}

# CA types where deterministic rule is always sufficient (no LLM needed)
_DETERMINISTIC_TYPES = {
    "STOCK_SPLIT",          # always: adjust history, don't sell
    "EARNINGS_SURPRISE",    # always: momentum buy
    "REGULATORY_FINE",      # always: exit
    "MANAGEMENT_CHANGE",    # always: reduce/exit
    "INDEX_REBALANCE",      # always: buy inclusions
}

# CA types where LLM can add genuine value
_LLM_VALUABLE_TYPES = {
    "MA_RUMOUR",            # ambiguous: credibility, timing unclear
    "DIVIDEND_DECLARATION", # useful: LLM can assess ex-date and yield magnitude
}


# ── Core functions ─────────────────────────────────────────────────────────────

def _score_text(text: str) -> dict:
    """
    Return keyword + (optionally VADER) sentiment scores.
    All numbers in [-1, +1] or [0, 1] range.
    """
    if not text:
        return {"signal": 0.0, "confidence": 0.0, "uncertainty": 0.0}

    tokens = [w.lower() for w in re.findall(r"\b[a-zA-Z]+\b", text)]

    sp = sum(1 for t in tokens if t in STRONG_POSITIVE)
    sn = sum(1 for t in tokens if t in STRONG_NEGATIVE)
    mp = sum(1 for t in tokens if t in MODERATE_POSITIVE)
    mn = sum(1 for t in tokens if t in MODERATE_NEGATIVE)
    unc = sum(1 for t in tokens if t in UNCERTAINTY_WORDS)

    total_hits = sp + sn + mp + mn
    keyword_signal = ((sp * 2 + mp) - (sn * 2 + mn)) / max(total_hits, 1)

    if NLTK_AVAILABLE and _sia is not None:
        vader_scores = _sia.polarity_scores(text)
        compound = vader_scores["compound"]
        # Blend VADER (60%) + keyword (40%)
        signal = 0.6 * compound + 0.4 * keyword_signal
    else:
        signal = keyword_signal

    # Confidence = how many strong signals were found (saturates at 1.0 with 3+ hits)
    confidence = min(1.0, (sp + sn) / 3.0)
    uncertainty = min(1.0, unc / 2.0)

    return {
        "signal":      round(signal, 4),
        "confidence":  round(confidence, 4),
        "uncertainty": round(uncertainty, 4),
        "keyword_score": sp + sn,
    }


def should_use_llm_for_ca(ca: dict, llm_remaining: int = 60) -> bool:
    """
    Decide whether to spend an LLM call on this corporate action.

    Logic:
      - Always False if quota is critically low (≤ 5)
      - Always False for in-sample events with a known tick (deterministic rule exists)
      - Always False for deterministic CA types
      - For ambiguous types: False if NLTK confidence > 0.6 with clear direction
      - Otherwise: True (call LLM)
    """
    if llm_remaining <= 5:
        return False

    ca_type  = ca.get("type", "").upper()
    in_sample = ca.get("in_sample", False)
    tick      = ca.get("tick")

    # Known in-sample events: we already have the deterministic rule
    if in_sample and tick is not None:
        return False

    # Deterministic CA types need no LLM
    if ca_type in _DETERMINISTIC_TYPES:
        return False

    # Ambiguous types: assess NLTK confidence
    if ca_type in _LLM_VALUABLE_TYPES:
        desc = ca.get("description", "")
        scores = _score_text(desc)
        # Skip LLM if NLTK is confident AND not uncertain
        if scores["confidence"] >= 0.6 and scores["uncertainty"] < 0.4:
            return False
        return True     # NLTK is unsure → let LLM decide

    # Novel/unknown CA type: always use LLM if budget allows
    return True


def get_ca_signal(ca: dict) -> float:
    """
    Return an expected-return adjustment (float) for a corporate action.

    Priority order:
      1. price_impact field in the CA dict (most precise)
      2. surprise_pct scaled to return
      3. NLTK text refinement of base signal
      4. Hard-coded base signal for the CA type
    """
    ca_type = ca.get("type", "").upper()
    base    = _BASE_SIGNALS.get(ca_type, 0.0)

    # If the CA carries a price_impact (decimal) or price_impact_pct (percent),
    # trust it at 80% confidence.
    price_impact = ca.get("price_impact")
    if price_impact is None:
        pct = ca.get("price_impact_pct")
        if pct is not None:
            price_impact = float(pct) / 100.0
    if price_impact is not None:
        return float(price_impact) * 0.80

    # If surprise_pct available, scale the base signal by magnitude
    surprise_pct = ca.get("surprise_pct")
    if surprise_pct is not None:
        magnitude = min(abs(float(surprise_pct)) / 5.0, 3.0)   # cap at 3×
        return base * magnitude

    # Refine with text for ambiguous types
    if ca_type in _LLM_VALUABLE_TYPES:
        desc   = ca.get("description", "")
        scores = _score_text(desc)
        if scores["confidence"] > 0.3:
            return base + scores["signal"] * 0.005   # nudge by text tone

    return base


def esg_weight_multiplier(esg_score: int) -> float:
    """
    Return a weight multiplier [0.3, 1.0] based on ESG risk score.
    Higher ESG score = more risk = lower multiplier.
    ESG scale: 0 (best) → 100 (worst).
    """
    if esg_score >= 75:
        return 0.30     # very high risk: heavily discount
    if esg_score >= 60:
        return 0.55
    if esg_score >= 45:
        return 0.75
    if esg_score >= 30:
        return 0.90
    return 1.00         # low ESG risk: no penalty
