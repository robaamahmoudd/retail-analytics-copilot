import os
from dataclasses import dataclass
from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


@dataclass
class DocChunk:
    id: str         # e.g. "marketing_calendar::chunk0"
    content: str
    source: str     # filename
    score: float


class DocRetriever:
    """
    Simple TF-IDF retriever over markdown docs in docs_dir.

    - Each paragraph (split on blank lines) becomes one chunk.
    - retrieve(query, k): returns top-k DocChunk objects.
    """

    def __init__(self, docs_dir: str) -> None:
        self.docs_dir = docs_dir
        self.chunks: List[DocChunk] = []
        self._vectorizer = TfidfVectorizer()
        self._tfidf_matrix = None
        self._build_index()

    def _build_index(self) -> None:
        texts: List[str] = []  # Explicitly typed as a list of strings
        ids: List[str] = []
        sources: List[str] = []

        for fname in os.listdir(self.docs_dir):
            if not fname.endswith(".md"):
                continue
            path = os.path.join(self.docs_dir, fname)
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()

            # split on double newlines into paragraphs
            raw_chunks = [c.strip() for c in content.split("\n\n") if c.strip()]
            for i, chunk in enumerate(raw_chunks):
                chunk_id = f"{os.path.splitext(fname)[0]}::chunk{i}"
                texts.append(chunk)
                ids.append(chunk_id)
                sources.append(fname)

        if not texts:
            # avoid fitting on empty corpus
            self._tfidf_matrix = None
            return

        self._tfidf_matrix = self._vectorizer.fit_transform(list(texts))  # Ensure texts is a list
        for i, (cid, src, text) in enumerate(zip(ids, sources, texts)):
            self.chunks.append(
                DocChunk(id=cid, content=text, source=src, score=0.0)
            )

    def retrieve(self, query: str, k: int = 3) -> List[DocChunk]:
        if self._tfidf_matrix is None or not self.chunks:
            return []

        q_vec = self._vectorizer.transform([str(query)])
        scores = (q_vec @ self._tfidf_matrix.T).toarray()[0]
        idxs = np.argsort(scores)[::-1][:k]

        results: List[DocChunk] = []
        for idx in idxs:
            base = self.chunks[int(idx)]
            results.append(
                DocChunk(
                    id=base.id,
                    content=base.content,
                    source=base.source,
                    score=float(scores[idx]),
                )
            )
        return results
