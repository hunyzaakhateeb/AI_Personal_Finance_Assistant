"""Public-only vector index with a local lexical fallback."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
import logging
import os
from pathlib import Path
import re
from threading import Lock

import numpy as np

KNOWLEDGE = Path(__file__).resolve().parents[1] / "data" / "knowledge" / "finance.json"
STOP_WORDS = set("a an are as at be can do does for from help how i in is it make me my need of off on or pay should the to what when where which who why with you your".split())
SYNONYMS = {
    "emergency": ("rainy day", "cash cushion", "safety net", "laid off", "lost my job", "cash buffer"),
    "budget": ("make ends meet", "spending plan", "live within my means"),
    "debt": ("owe", "debts", "pay off", "borrow", "credit card balances"),
    "invest": ("investing", "investment", "investments", "diversify", "asset mix", "put money to work"),
    "savings": ("saving", "set aside", "nest egg", "put away"),
    "inflation": ("purchasing power", "rising prices", "cost of living", "money buys less"),
}


@dataclass(frozen=True)
class Chunk:
    key: str
    document: str
    topic: str
    title: str
    url: str
    keywords: str
    text: str


def chunk_documents(documents, max_words=100):
    for doc in documents:
        for section, paragraph in enumerate(doc["paragraphs"], 1):
            words = paragraph.split()
            for offset in range(0, len(words), max_words):
                key = f'{doc["id"]}-{section}-{offset // max_words + 1}'
                yield Chunk(key, doc["id"], doc["topic"], doc["title"], doc["url"],
                            doc["keywords"], " ".join(words[offset:offset + max_words]))


def tokens(text):
    text = text.casefold()
    words = set(re.findall(r"[a-z]+", text)) - STOP_WORDS
    for concept, phrases in SYNONYMS.items():
        if any(re.search(rf"\b{re.escape(phrase)}\b", text) for phrase in phrases):
            words.add(concept)
    return words


class KnowledgeIndex:
    def __init__(self, chunks, model_path=None):
        self.chunks = tuple(chunks)
        self.model = None
        texts = [f"{chunk.topic} {chunk.keywords} {chunk.text}" for chunk in self.chunks]
        token_sets = [tokens(text) for text in texts]
        frequencies = Counter(token for words in token_sets for token in words)
        self.vocabulary = {token: idx for idx, token in enumerate(sorted(frequencies))}
        self.weights = np.array([1 + np.log((len(texts) + 1) / (1 + frequencies[token]))
                                 for token in self.vocabulary], dtype=np.float32)
        self.vectors = np.stack([self.lexical_vector(words) for words in token_sets])
        # Truncated SVD captures vocabulary that tends to occur in the same sections.
        _, _, basis = np.linalg.svd(self.vectors, full_matrices=False)
        self.basis = basis[: max(1, len(self.chunks) // 2)].T
        self.topic_vectors = self.vectors @ self.basis
        norms = np.linalg.norm(self.topic_vectors, axis=1, keepdims=True)
        self.topic_vectors /= np.maximum(norms, np.finfo(np.float32).eps)
        if model_path:
            try:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(model_path, device="cpu", local_files_only=True,
                                            trust_remote_code=False)
                self.dense_vectors = model.encode(texts, normalize_embeddings=True)
                self.model = model
            except Exception:
                logging.getLogger("folio.retrieval").warning("Local embedding model unavailable. Using lexical retrieval.")

    def lexical_vector(self, words):
        vector = np.zeros(len(self.vocabulary), dtype=np.float32)
        indices = [self.vocabulary[word] for word in words if word in self.vocabulary]
        vector[indices] = self.weights[indices]
        for concept in words.intersection(SYNONYMS).intersection(self.vocabulary):
            vector[self.vocabulary[concept]] *= 2
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def search(self, query, limit=3):
        if limit <= 0:
            return []
        query_words = tokens(query)
        query_vector = self.lexical_vector(query_words)
        lexical = self.vectors @ query_vector
        projected = query_vector @ self.basis
        norm = np.linalg.norm(projected)
        scores = lexical if not norm else 0.8 * lexical + 0.2 * (self.topic_vectors @ (projected / norm))
        dense = np.zeros_like(lexical)
        if self.model is not None:
            try:
                dense = self.dense_vectors @ self.model.encode(query, normalize_embeddings=True)
                scores = 0.7 * dense + 0.3 * scores
            except Exception:
                logging.getLogger("folio.retrieval").warning("Query embedding unavailable. Using lexical retrieval.")
        if "budget" in query_words:
            scores = scores + np.array([0.10 if chunk.document == "budget" else 0 for chunk in self.chunks])
        ranked = np.argsort(-scores, kind="stable")
        selected = []
        used = set()
        for index in ranked:
            if lexical[index] < 0.14 and dense[index] < 0.40:
                continue
            chunk = self.chunks[index]
            if chunk.document in used:
                continue
            selected.append(chunk)
            used.add(chunk.document)
            if len(selected) >= limit:
                break
        return selected


_index_lock = Lock()


def knowledge_index():
    with _index_lock:
        return _load_knowledge_index()


@lru_cache(maxsize=1)
def _load_knowledge_index():
    documents = json.loads(KNOWLEDGE.read_text(encoding="utf-8"))
    return KnowledgeIndex(chunk_documents(documents), os.environ.get("FOLIO_EMBEDDING_MODEL"))
