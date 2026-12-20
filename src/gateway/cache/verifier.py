"""Semantic candidate verifier preventing false hits on negation, antonyms, numbers,
dates, entities, and unmatched content words.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_NEGATION_RE = re.compile(
    r"(?i)\b("
    r"not|no|never|none|neither|nor|cannot|can't|won't|wouldn't|don't|doesn't|"
    r"didn't|isn't|aren't|wasn't|weren't|without|except|exclude|excluding"
    r")\b"
)

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")

_DATE_RE = re.compile(
    r"(?i)\b("
    r"\d{4}-\d{2}-\d{2}|"
    r"\d{1,2}/\d{1,2}/\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{1,2}(?:,\s*\d{4})?|"
    r"\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*(?:\s+\d{4})?"
    r")\b"
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?;\n]+")

# Antonym pairs: if query contains one side and candidate contains the other, reject.
_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("enable", "disable"),
    ("start", "stop"),
    ("allow", "deny"),
    ("include", "exclude"),
    ("increase", "decrease"),
    ("add", "remove"),
    ("lock", "unlock"),
    ("buy", "sell"),
    ("before", "after"),
    ("encrypt", "decrypt"),
    ("open", "close"),
    ("on", "off"),
    ("grant", "revoke"),
    ("true", "false"),
)

# Common sentence-initial words / adverbs ignored for entity extraction
_SENTENCE_INITIAL_STOPWORDS = frozenset(
    {
        "briefly", "quickly", "please", "can", "could", "how", "what", "which",
        "why", "when", "where", "who", "explain", "tell", "describe", "give",
        "show", "list", "should", "would", "will", "do", "does", "did", "is",
        "are", "was", "were", "define", "summarize", "compare", "write", "help",
        "the", "a", "an", "in", "on", "at", "for", "to", "from", "if", "say",
        "turn", "make", "set", "get", "check", "find", "use", "create", "build",
        "send", "convert", "calculate", "name",
    }
)

# Function words, question words, and light filler ignored by content-word agreement rule
_CONTENT_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "of", "in", "on", "at", "to", "for", "with", "by", "from", "as", "into",
        "that", "this", "these", "those", "it", "its", "or", "and", "but",
        "i", "me", "my", "you", "your", "we", "our", "they", "their",
        "do", "does", "did", "can", "could", "should", "would", "will", "may",
        "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
        "city", "please", "tell", "give", "show", "about", "there", "work", "works",
        "list", "describe", "way", "ways", "thing", "things", "just", "very", "also",
        "some", "any",
        "has", "have", "had", "much", "many", "more", "most", "up", "out",
    }
)


@dataclass(slots=True)
class VerificationResult:
    accepted: bool
    reason: str


def _simple_lemma(word: str) -> str:
    w = word.lower().strip("'")
    if w.endswith("'s"):
        w = w[:-2]
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 4 and w.endswith("es"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _extract_entities(text: str) -> set[str]:
    """Extract proper-noun entities while ignoring sentence-initial capitalization."""
    entities: set[str] = set()
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        tokens = _TOKEN_RE.findall(sentence)
        for idx, tok in enumerate(tokens):
            clean = tok[:-2] if tok.endswith("'s") else tok
            if not clean or len(clean) < 2:
                continue
            if not clean[0].isupper():
                continue
            low = clean.lower()
            if idx == 0:
                # Ignore sentence-initial capitalization unless all-caps acronym (e.g., HTTPS, 2FA)
                if clean.isupper() and len(clean) >= 2 and low not in _SENTENCE_INITIAL_STOPWORDS:
                    entities.add(clean)
                continue
            if low in _SENTENCE_INITIAL_STOPWORDS:
                continue
            entities.add(clean)
    return entities


def _extract_content_words(text: str) -> set[str]:
    words: set[str] = set()
    for tok in _TOKEN_RE.findall(text):
        low = tok.lower()
        if low.endswith("'s"):
            low = low[:-2]
        if not low or low in _CONTENT_STOPWORDS:
            continue
        lemma = _simple_lemma(low)
        if lemma and lemma not in _CONTENT_STOPWORDS:
            words.add(lemma)
    return words


def _has_antonym_conflict(query_text: str, candidate_text: str) -> str | None:
    q_words = {_simple_lemma(t) for t in _TOKEN_RE.findall(query_text)}
    c_words = {_simple_lemma(t) for t in _TOKEN_RE.findall(candidate_text)}
    q_raw = {t.lower() for t in _TOKEN_RE.findall(query_text)}
    c_raw = {t.lower() for t in _TOKEN_RE.findall(candidate_text)}
    q_all = q_words | q_raw
    c_all = c_words | c_raw
    for a, b in _ANTONYM_PAIRS:
        if (a in q_all and b in c_all and a not in c_all) or (
            b in q_all and a in c_all and b not in c_all
        ):
            return f"antonym_conflict:{a}/{b}"
    return None


def verify_semantic_candidate(
    query_text: str,
    candidate_text: str,
    *,
    similarity: float | None = None,
    strict_similarity: float = 0.95,
) -> VerificationResult:
    """Reject semantically close candidates that differ in critical facts or polarity."""
    q_neg = sorted(m.group(0).lower() for m in _NEGATION_RE.finditer(query_text))
    c_neg = sorted(m.group(0).lower() for m in _NEGATION_RE.finditer(candidate_text))
    if q_neg != c_neg:
        return VerificationResult(False, "negation_mismatch")

    antonym = _has_antonym_conflict(query_text, candidate_text)
    if antonym is not None:
        return VerificationResult(False, antonym)

    q_dates = sorted(m.group(0).lower() for m in _DATE_RE.finditer(query_text))
    c_dates = sorted(m.group(0).lower() for m in _DATE_RE.finditer(candidate_text))
    if q_dates != c_dates:
        return VerificationResult(False, "date_mismatch")

    q_nums = sorted(_NUMBER_RE.findall(query_text))
    c_nums = sorted(_NUMBER_RE.findall(candidate_text))
    if q_nums != c_nums:
        return VerificationResult(False, "number_mismatch")

    q_entities = _extract_entities(query_text)
    c_entities = _extract_entities(candidate_text)
    if q_entities != c_entities:
        return VerificationResult(False, "entity_mismatch")

    # Content-word agreement rule: unmatched content word rejected below strict_similarity
    q_content = _extract_content_words(query_text)
    c_content = _extract_content_words(candidate_text)
    if q_content != c_content:
        if similarity is None or similarity < strict_similarity:
            return VerificationResult(False, "unmatched_content_word")

    return VerificationResult(True, "verified")
