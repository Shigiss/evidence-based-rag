"""Rank short policy passages and decide whether one is safe to quote."""

import json
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isclose, isfinite, log1p
from pathlib import Path


@dataclass(frozen=True)
class Passage:
    key: str
    text: str
    source: str


def load_policies(path: Path) -> tuple[Passage, ...]:
    records = []
    seen = set()
    for line, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        source = f"{path.name}#L{line}"
        try:
            row = json.loads(raw)
            key, text = row["id"], row["text"]
            if not isinstance(key, str) or not re.fullmatch(r"[A-Z]+-\d+", key):
                raise ValueError("invalid policy ID")
            if key in seen or not isinstance(text, str) or not terms(text):
                raise ValueError("duplicate ID or empty passage")
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{source}: {error}") from error
        seen.add(key)
        records.append(Passage(key, text, source))
    if not records:
        raise ValueError("Empty policy collection")
    return tuple(records)


_STOP = frozenset("a an the do does is are we i can may for of in to our how long who".split())
_ALIASES = {
    "keeps": "keep", "retain": "keep", "retained": "keep", "kept": "keep",
    "photos": "photo", "images": "photo", "image": "photo",
    "invoices": "invoice", "bills": "invoice", "bill": "invoice",
    "quotations": "quote", "quotation": "quote", "quotes": "quote",
    "returns": "return", "authorise": "approve", "authorize": "approve",
}


def terms(text: str) -> list[str]:
    words = re.findall(r"\w+", text.casefold())
    return [_ALIASES.get(w, w) for w in words if w not in _STOP]


Ranker = Callable[[str], Sequence[float]]


def bm25(passages: Sequence[Passage]) -> Ranker:
    """Build a tiny in-memory BM25 index. Each score corresponds to one row."""
    counts = [Counter(terms(p.text)) for p in passages]
    sizes = [sum(row.values()) for row in counts]
    mean = sum(sizes) / len(sizes)
    df = Counter(term for row in counts for term in row)
    idf = {t: log1p((len(counts) - n + 0.5) / (n + 0.5)) for t, n in df.items()}
    k1, b = 1.2, 0.75

    def score(query: str) -> list[float]:
        keys = sorted(set(terms(query)) & idf.keys())
        scores = []
        for row, size in zip(counts, sizes):
            norm = k1 * (1 - b + b * size / mean)
            scores.append(sum(idf[t] * row[t] * (k1 + 1) / (row[t] + norm) for t in keys))
        return scores

    return score


def minilm(passages: Sequence[Passage], directory: Path) -> Ranker:
    """Use a trusted local sentence-transformers snapshot, with no network fallback."""
    if not directory.is_dir():
        raise ValueError("Expected a local model directory")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        str(directory.resolve()), device="cpu", local_files_only=True, trust_remote_code=False
    )
    vectors = model.encode(
        [p.text for p in passages], normalize_embeddings=True, show_progress_bar=False
    )

    def score(query: str) -> list[float]:
        q = model.encode(query, normalize_embeddings=True, show_progress_bar=False)
        return (vectors @ q).tolist()

    return score


@dataclass(frozen=True)
class Result:
    reason: str
    evidence: Passage | None
    ranking: tuple[tuple[str, float], ...] = ()

    def render(self) -> str:
        if self.evidence is None:
            return f"Review required ({self.reason})."
        p = self.evidence
        return f'[{p.key} | {p.source}] "{p.text}"'


class PolicySearch:
    def __init__(self, passages: Sequence[Passage], ranker: Ranker | None = None):
        self.passages = tuple(passages)
        self.keywords = [set(terms(p.text)) for p in self.passages]
        if not self.keywords or not all(self.keywords):
            raise ValueError("Provide at least one passage with searchable words in each")
        self.score = ranker if ranker is not None else bm25(self.passages)

    def ask(self, query: str) -> Result:
        required = set(terms(query))
        if len(required) < 2:
            return Result("too little detail", None)
        scores = self.score(query)
        if len(scores) != len(self.passages) or not all(map(isfinite, scores)):
            raise ValueError("Expected one finite score per passage")
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.passages[i].key))
        ranking = tuple((self.passages[i].key, scores[i]) for i in order)
        # Inspect the full corpus. A top-k cutoff could hide a second applicable policy.
        eligible = [i for i, words in enumerate(self.keywords) if required <= words]
        if not eligible:
            return Result("uncovered terms", None, ranking)
        if len(eligible) > 1:
            return Result("multiple policies match", None, ranking)
        best = order[0]
        tied = len(order) > 1 and isclose(scores[best], scores[order[1]], abs_tol=1e-8)
        if best != eligible[0] or tied or scores[best] <= 0:
            return Result("inconclusive ranking", None, ranking)
        passage = self.passages[best]
        if re.search(r"\bhow\s+long\b", query, re.I) and not re.search(
            r"\b\d+\s+(?:days?|years?)\b", passage.text, re.I
        ):
            return Result("missing duration", None, ranking)
        if re.search(r"\bwho\b", query, re.I) and not re.search(
            r"\b(?:supervisor|lead)\b", passage.text, re.I
        ):
            return Result("missing role", None, ranking)
        return Result("quoted", passage, ranking)
