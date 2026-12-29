"""Clause splitting, linguistic signal extraction and risk prediction."""

import re
from functools import lru_cache
from pathlib import Path

import joblib
import nltk
from nltk import RegexpParser, pos_tag
from nltk.tokenize import sent_tokenize, word_tokenize

MODEL_PATH = Path(__file__).resolve().parent / "clause_risk_model.pkl"
MIN_CLAUSE_LENGTH = 25

NLTK_RESOURCES = {
    "punkt_tab": "tokenizers/punkt_tab",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
}

LIST_MARKER = re.compile(
    r"^\s*(?:\(?(?:\d{1,2}(?:\.\d{1,2})*|[a-z]|[ivx]{1,5})[.)]|\d+(?:\.\d+)+|[-*\u2022])\s+"
)
ABBREVIATION = re.compile(r"\b(Rs|No|Mr|Ms|Mrs|Dr)\.(?=\s)")
DOT = "<DOT>"

AMOUNT = re.compile(
    r"(?:\bRs\.?|\bINR\b|\bUSD\b|\u20b9|\$)\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:lakhs?|crores?)\b)?(?:/-)?"
    r"|\b\d[\d,]*(?:\.\d+)?\s?(?:rupees|lakhs?|crores?|INR|USD)\b",
    re.IGNORECASE,
)
DURATION = re.compile(
    r"\b(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
    r"|fifteen|thirty|sixty|ninety)(?:\s*\(\d+\))?[\s-]*"
    r"(?:(?:calendar|working|business)\s+)?(?:hours?|days?|weeks?|months?|years?)\b",
    re.IGNORECASE,
)

# Covers modal phrases ("will not work") and "agrees to pay" constructions.
GRAMMAR = r"""
    OBLIGATION: {<MD><RB.*>*<VB.*><RB.*>*<VBN|JJ>?<TO|IN|RP>?}
                {<VBZ|VBP><TO><VB>}
"""
CHUNKER = RegexpParser(GRAMMAR)
ENTITY_CHUNKER = RegexpParser(r"ENTITY: {<NNP|NNPS>+}")


@lru_cache(maxsize=1)
def ensure_nltk_resources() -> None:
    for package, path in NLTK_RESOURCES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            if not nltk.download(package, quiet=True):
                raise RuntimeError(f"Could not download NLTK resource: {package}")


def _is_heading(line: str) -> bool:
    words = re.findall(r"[A-Za-z]+", line)
    if not words or len(words) > 8 or line.endswith((".", ";", ",")):
        return False
    return line.isupper() or all(w[0].isupper() for w in words if len(w) > 3)


def _to_blocks(raw_text: str) -> list[str]:
    """Rejoin hard-wrapped lines, breaking on blank lines, headings and list markers."""
    blocks, current = [], []

    def flush():
        if current:
            blocks.append(" ".join(current))
            current.clear()

    for line in raw_text.splitlines():
        marker = LIST_MARKER.match(line)
        text = " ".join(LIST_MARKER.sub("", line).split())
        if not text or _is_heading(text):
            flush()
            continue
        if marker:
            flush()
        current.append(text)

    flush()
    return blocks


def split_into_clauses(raw_text: str) -> list[str]:
    ensure_nltk_resources()
    clauses = []
    for block in _to_blocks(raw_text):
        protected = ABBREVIATION.sub(rf"\1{DOT}", block)
        for sentence in sent_tokenize(protected):
            for part in sentence.split(";"):
                clause = LIST_MARKER.sub("", part.replace(DOT, ".")).strip()
                if len(clause) >= MIN_CLAUSE_LENGTH:
                    clauses.append(clause)
    return clauses


def extract_clause_signals(clause: str) -> dict:
    ensure_nltk_resources()
    tagged = pos_tag(word_tokenize(clause))

    seen_entities = set()
    entities = []
    for subtree in ENTITY_CHUNKER.parse(tagged).subtrees(lambda t: t.label() == "ENTITY"):
        name = " ".join(word for word, _ in subtree.leaves())
        if name not in seen_entities:
            seen_entities.add(name)
            entities.append({"text": name, "label": "ENTITY"})

    obligations = [
        " ".join(word for word, _ in subtree.leaves())
        for subtree in CHUNKER.parse(tagged).subtrees(lambda t: t.label() == "OBLIGATION")
    ]

    return {
        "entities": entities,
        "amounts": [m.group().strip() for m in AMOUNT.finditer(clause)],
        "durations": [m.group() for m in DURATION.finditer(clause)],
        "obligation_phrases": obligations,
    }


@lru_cache(maxsize=1)
def load_model():
    # Only load model files you trained yourself: unpickling can execute code.
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Run: python ml/train.py")
    return joblib.load(MODEL_PATH)


def predict_clause_risk(clause_text: str) -> dict:
    if not clause_text.strip():
        raise ValueError("clause_text is empty")
    model = load_model()
    scores = model.predict_proba([clause_text])[0]
    probabilities = {str(label): round(float(p), 4) for label, p in zip(model.classes_, scores)}
    label = max(probabilities, key=probabilities.get)
    return {"label": label, "confidence": probabilities[label], "probabilities": probabilities}