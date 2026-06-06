"""PII redaction applied before a transcript leaves our control.

Indian sales calls routinely contain phone numbers, emails, Aadhaar/PAN ids and
payment details. We mask these BEFORE the text is sent to the LLM / embedding
APIs or persisted, to limit exposure of personal data to third parties and stay
aligned with the DPDP Act 2023.

This is a pragmatic regex pass (structured identifiers), not a full NER name
scrubber — but it removes the high-risk, machine-readable PII that regex catches
reliably. Order matters: longer/more-specific patterns run before shorter ones.
"""
import re

# (placeholder, compiled pattern) — applied in order.
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("[EMAIL]", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("[URL]", re.compile(r"https?://\S+")),
    ("[CARD]", re.compile(r"\b(?:\d[ -]?){13,16}\b")),                # payment card numbers
    ("[AADHAAR]", re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")),          # 12-digit Aadhaar
    ("[PAN]", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),                 # Indian PAN
    ("[PHONE]", re.compile(r"(?:\+?91[\s-]?)?\b\d{5}[\s-]?\d{5}\b")), # 10-digit, optional +91, contiguous or 5+5 grouped (spaces/hyphens).
]

def redact_pii(text: str) -> str:
    """Return ``text`` with structured PII (email, phone, Aadhaar, PAN, card,
    URL) replaced by ``[TYPE]`` placeholders. Safe on empty/None-ish input."""
    if not text:
        return text
    for placeholder, pattern in _PATTERNS:
        text = pattern.sub(placeholder, text)
    return text
