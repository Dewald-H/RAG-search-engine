import os

from .keyword_search import InvertedIndex
from .semantic_search import ChunkedSemanticSearch


def normalize(scores: list[float]) -> list[float]:
    if not scores:
        return []

    min_score = min(scores)
    max_score = max(scores)
    if min_score == max_score:
        return [1.0 for _ in scores]

    return [
        (score - min_score) / (max_score - min_score)
        for score in scores
    ]


def hybrid_score(
    bm25_score: float, semantic_score: float, alpha: float = 0.5
) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score


def rrf_score(rank: int, k: int = 60) -> float:
    return 1 / (k + rank)


class HybridSearch:
    def __init__(self, documents: list[dict]) -> None:
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, query: str, limit: int) -> list[dict]:
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(
        self, query: str, alpha: float, limit: int = 5
    ) -> list[dict]:
        search_limit = limit * 500

        bm25_results = self._bm25_search(query, search_limit)
        semantic_results = self.semantic_search.search_chunks(query, search_limit)

        bm25_scores = normalize([score for _, score in bm25_results])
        semantic_scores = normalize([result["score"] for result in semantic_results])

        combined: dict[int, dict] = {}

        for (document, _), score in zip(bm25_results, bm25_scores):
            combined.setdefault(document["id"], {
                "document": document,
                "bm25_score": 0.0,
                "semantic_score": 0.0,
            })["bm25_score"] = score

        for result, score in zip(semantic_results, semantic_scores):
            document_id = result["id"]
            combined.setdefault(document_id, {
                "document": {
                    "id": document_id,
                    "title": result["title"],
                    "description": result["document"],
                },
                "bm25_score": 0.0,
                "semantic_score": 0.0,
            })["semantic_score"] = score

        for entry in combined.values():
            entry["hybrid_score"] = hybrid_score(
                entry["bm25_score"], entry["semantic_score"], alpha
            )

        ranked = sorted(
            combined.values(),
            key=lambda entry: entry["hybrid_score"],
            reverse=True,
        )
        return ranked[:limit]

    def rrf_search(self, query: str, k: int, limit: int = 10) -> list[dict]:
        search_limit = limit * 500

        bm25_results = self._bm25_search(query, search_limit)
        semantic_results = self.semantic_search.search_chunks(query, search_limit)

        combined: dict[int, dict] = {}

        for rank, (document, _) in enumerate(bm25_results, start=1):
            entry = combined.setdefault(document["id"], {
                "document": document,
                "bm25_rank": None,
                "semantic_rank": None,
                "rrf_score": 0.0,
            })
            entry["bm25_rank"] = rank
            entry["rrf_score"] += rrf_score(rank, k)

        for rank, result in enumerate(semantic_results, start=1):
            document_id = result["id"]
            entry = combined.setdefault(document_id, {
                "document": {
                    "id": document_id,
                    "title": result["title"],
                    "description": result["document"],
                },
                "bm25_rank": None,
                "semantic_rank": None,
                "rrf_score": 0.0,
            })
            entry["semantic_rank"] = rank
            entry["rrf_score"] += rrf_score(rank, k)

        ranked = sorted(
            combined.values(),
            key=lambda entry: entry["rrf_score"],
            reverse=True,
        )
        return ranked[:limit]
