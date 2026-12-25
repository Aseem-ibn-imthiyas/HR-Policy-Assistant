import math
import re
import unicodedata

from collections import Counter
from typing import Any

# English stopwords
STOPWORDS = {
    "what",
    "should",
    "how",
    "many",
    "who",
    "where",
    "when",
    "why",
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "do",
    "does",
    "did",
    "can",
    "could",
    "would",
    "of",
    "to",
    "for",
    "in",
    "on",
    "at",
    "and",
    "or",
    "their",
    "they",
    "them",
    "this",
    "that",
    "these",
    "those",
    "employee",
    "employees",
    "me",
    "my",
}


# English HR policy query expansions
POLICY_QUERY_EXPANSIONS = {
    "safety": [
        "hazards",
        "unsafe conditions",
        "damaged equipment",
        "near misses",
        "incidents",
        "protective equipment",
        "safety training",
        "report hazards",
    ],
    "hazard": [
        "safety",
        "unsafe conditions",
        "damaged equipment",
        "near misses",
        "incidents",
        "protective equipment",
        "report hazards",
    ],
    "payslip": [
        "payroll",
        "salary",
        "wages",
        "payroll errors",
        "report errors",
        "review payslips",
        "investigation",
        "correction",
    ],
    "payslips": [
        "payroll",
        "salary",
        "wages",
        "payroll errors",
        "report errors",
        "review payslips",
        "investigation",
        "correction",
    ],
    "payroll": [
        "payslips",
        "salary",
        "wages",
        "payroll errors",
        "report errors",
        "review payslips",
        "investigation",
        "correction",
    ],
    "salary": [
        "payroll",
        "payslips",
        "wages",
        "payroll records",
        "payroll errors",
    ],
    "error": [
        "mistake",
        "incorrect",
        "inaccuracy",
        "investigation",
        "correction",
        "report promptly",
    ],
    "errors": [
        "mistakes",
        "incorrect",
        "inaccuracies",
        "investigation",
        "correction",
        "report promptly",
    ],
}


def normalise_text(text: str) -> str:
    """Normalize English text for keyword retrieval."""

    return unicodedata.normalize("NFKC", text).lower()


def tokenize(text: str) -> list[str]:
    """Tokenize English text for BM25 retrieval."""

    text = normalise_text(text)
    tokens = re.findall(r"[a-z0-9]+", text)

    return [token for token in tokens if len(token) > 1 and token not in STOPWORDS]


def expand_query(query: str) -> str:
    """Expand English queries with related HR policy terminology."""

    normalised_query = normalise_text(query)
    expansion_terms = []

    for trigger, related_terms in POLICY_QUERY_EXPANSIONS.items():
        if re.search(rf"\b{re.escape(trigger)}\b", normalised_query):
            expansion_terms.extend(related_terms)

    if not expansion_terms:
        return query.strip()

    unique_terms = list(dict.fromkeys(expansion_terms))

    return f"{query.strip()} {' '.join(unique_terms)}"


class BM25Index:
    """Reusable BM25 index with precomputed corpus statistics."""

    def __init__(
        self,
        documents: list[dict[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.documents = [dict(document) for document in documents]
        self.k1 = k1
        self.b = b

        self.tokenized_documents = [
            tokenize(document.get("text", "")) for document in self.documents
        ]

        self.document_count = len(self.documents)

        self.document_lengths = [len(tokens) for tokens in self.tokenized_documents]

        self.average_length = (
            sum(self.document_lengths) / self.document_count
            if self.document_count
            else 0.0
        )

        self.document_frequencies = Counter()

        for tokens in self.tokenized_documents:
            self.document_frequencies.update(set(tokens))

        self.term_frequencies = [Counter(tokens) for tokens in self.tokenized_documents]

        self.idf = {
            term: math.log(
                1 + (self.document_count - frequency + 0.5) / (frequency + 0.5)
            )
            for term, frequency in self.document_frequencies.items()
        }

    def search(self, query: str) -> list[dict[str, Any]]:
        """Score indexed documents against a query."""

        query_tokens = tokenize(query)

        if not query_tokens or not self.documents or self.average_length == 0:
            return []

        unique_query_tokens = set(query_tokens)
        results = []

        for index, document in enumerate(self.documents):
            frequencies = self.term_frequencies[index]
            document_length = self.document_lengths[index]

            score = 0.0

            for term in unique_query_tokens:
                frequency = frequencies.get(term, 0)

                if frequency == 0:
                    continue

                idf = self.idf[term]

                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * document_length / self.average_length
                )

                score += idf * (frequency * (self.k1 + 1) / denominator)

            if score > 0:
                results.append(
                    {
                        **document,
                        "bm25_score": score,
                    }
                )

        results.sort(
            key=lambda item: (
                -item["bm25_score"],
                item.get("page_number", 0),
                item.get("document_name", ""),
                item.get("text", ""),
            )
        )

        return results


def calculate_bm25(
    query: str,
    documents: list[dict[str, Any]],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict[str, Any]]:
    """
    Backwards-compatible BM25 calculation.

    Creates a temporary index for callers that do not maintain
    a reusable BM25Index instance.
    """

    index = BM25Index(
        documents=documents,
        k1=k1,
        b=b,
    )

    return index.search(query)
