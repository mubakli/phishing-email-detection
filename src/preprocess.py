"""Shared text normalization used by data preparation, training and the demo app.

The six source corpora come in very different formats (e.g. Enron/Ling are lowercased and
pre-tokenized: "http : / / www . x . com", while Nazario/CEAS are raw text). If we fed them to a
model as-is, the model could learn the *format* of each corpus instead of phishing cues. So every
text is mapped to one canonical format:

    remove list tags "[ilug]", MIME encoded-words, reply quote marks ">" -> HTML to text -> lowercase
    -> unify contractions ("do n't", "enron ' s")  -> URLs -> "<url>", e-mail addresses -> "<email>"
    -> digits -> "0" -> tokens separated by single spaces -> repeated punctuation collapsed
    -> corpus-specific names (configs/data.yaml: mask_terms) -> "<name>"
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml

MAX_CHARS = 20_000  # very long e-mails are cut before cleaning (models only see ~400 tokens anyway)

_HTML_HINT = re.compile(r"<\s*(html|body|div|p|br|table|td|span|a\s|font|img|b|i|u|strong|em|center)\b", re.I)
_URL = re.compile(
    r"(?:(?:https?|ftp)\s*:\s*/\s*/\s*|www\s*\.\s*)"   # scheme or www., possibly space-separated
    r"[\w\-~%?=&#+]+(?:\s*[./]\s*[\w\-~%?=&#+]+)*",
    re.I,
)
_EMAIL = re.compile(r"[\w.\-+]+\s*@\s*[\w\-]+(?:\s*\.\s*[\w\-]+)*")
_DIGITS = re.compile(r"\d+")
_QUOTE_MARKS = re.compile(r"(^|\n)[ \t]*(?:>[ \t]*)+")           # reply quoting "> > text"
_LIST_TAG = re.compile(r"\[[^\]\n]{1,40}\]")                      # "[ILUG]", "[Perl #123]"
_MIME_WORD = re.compile(r"=\?[\w\-]+\?[bq]\?[^?\s]*\?=", re.I)        # "=?utf-8?B?...?="
_SPLIT_CONTRACTION = re.compile(r"\s+n't\b")                       # Ling style "do n't"
_SPACED_APOS = re.compile(r"\s*'\s*(s|t|re|ve|ll|d|m)\b")          # Enron style "enron ' s"
_TOKEN = re.compile(r"<url>|<email>|<name>|[a-z0]+(?:'[a-z]+)?|[^\sa-z0]")


@lru_cache(maxsize=1)
def _mask_terms() -> re.Pattern | None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "data.yaml"
    terms = yaml.safe_load(cfg_path.read_text()).get("mask_terms", []) if cfg_path.exists() else []
    if not terms:
        return None
    return re.compile(r"\b(?:" + "|".join(re.escape(t.lower()) for t in terms) + r")\b")


def html_to_text(text: str) -> str:
    """Static HTML -> text (never renders, never fetches anything)."""
    if not _HTML_HINT.search(text):
        return text
    from bs4 import BeautifulSoup
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BeautifulSoup(text, "html.parser").get_text(" ")


def clean_text(subject: str | None, body: str | None) -> str:
    """Return the canonical model input for one e-mail (subject + body)."""
    subject = "" if subject is None or subject != subject else str(subject)  # handles NaN
    body = "" if body is None or body != body else str(body)
    subject = _LIST_TAG.sub(" ", subject)
    text = f"{subject}\n{body}"[:MAX_CHARS]
    text = _MIME_WORD.sub(" ", text)
    text = html_to_text(text)
    text = _QUOTE_MARKS.sub(r"\1", text)
    text = text.replace("\u2019", "'").replace("\ufffd", " ").lower()
    text = _SPLIT_CONTRACTION.sub("n't", text)
    text = _SPACED_APOS.sub(r"'\1", text).replace("'s ", " ")  # drop possessive 's
    text = _URL.sub(" <url> ", text)
    text = _EMAIL.sub(" <email> ", text)
    text = _DIGITS.sub("0", text)
    mask = _mask_terms()
    if mask is not None:
        text = mask.sub(" <name> ", text)
    tokens = _TOKEN.findall(text)
    out: list[str] = []
    for tok in tokens:  # collapse runs like "- - - - -" or "<url> <url>"
        if out and tok == out[-1] and not tok[0].isalnum():
            continue
        out.append(tok)
    return " ".join(out)


def extract_urls(subject: str | None, body: str | None) -> list[str]:
    """URLs found in the raw text (for display only, defanged by the app; never fetched)."""
    text = f"{subject or ''}\n{body or ''}"
    return [re.sub(r"\s+", "", m.group(0)) for m in _URL.finditer(text)]
