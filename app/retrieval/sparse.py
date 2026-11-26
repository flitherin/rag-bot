from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

TOKEN_RE = re.compile(r"[a-zа-яё0-9_]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return [token.replace("ё", "е") for token in TOKEN_RE.findall(text.lower())]


@dataclass(frozen=True)
class LexicalDocument:
    id: str
    tokens: tuple[str, ...]


class BM25:
    """Small in-memory Okapi BM25 over the current SQLite chunk snapshot."""

    def __init__(self, documents: list[LexicalDocument], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.documents = documents
        self.term_frequencies = [Counter(document.tokens) for document in documents]
        self.lengths = [len(document.tokens) for document in documents]
        self.average_length = sum(self.lengths) / len(documents) if documents else 0.0
        document_frequency: Counter[str] = Counter()
        for frequencies in self.term_frequencies:
            document_frequency.update(frequencies.keys())
        self.idf = {
            term: math.log(1.0 + (len(documents) - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def search(self, query: str, limit: int) -> list[tuple[str, float]]:
        query_terms = tokenize(query)
        scores: list[tuple[str, float]] = []
        for document, frequencies, length in zip(self.documents, self.term_frequencies, self.lengths):
            score = 0.0
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                denominator = frequency + self.k1 * (1 - self.b + self.b * length / max(self.average_length, 1.0))
                score += self.idf.get(term, 0.0) * frequency * (self.k1 + 1) / denominator
            if score > 0:
                scores.append((document.id, score))
        return sorted(scores, key=lambda item: (-item[1], item[0]))[:limit]


def reciprocal_rank_fusion(
    rankings: list[list[tuple[str, float]]],
    *,
    k: int = 60,
    limit: int | None = None,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, (chunk_id, _) in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ordered[:limit] if limit is not None else ordered
