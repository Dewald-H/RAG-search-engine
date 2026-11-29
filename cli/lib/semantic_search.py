import json
import os
import re

import numpy as np
from sentence_transformers import SentenceTransformer

from .search_utils import (
    CACHE_DIR,
    CHUNK_EMBEDDINGS_PATH,
    CHUNK_METADATA_PATH,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_SEARCH_LIMIT,
    DEFAULT_SEMANTIC_CHUNK_SIZE,
    MOVIE_EMBEDDINGS_PATH,
    SEMANTIC_MODEL_NAME,
    load_movies,
)


class SemanticSearch:
    def __init__(self, model_name: str = SEMANTIC_MODEL_NAME) -> None:
        self.model = SentenceTransformer(model_name)
        self.embeddings: np.ndarray | None = None
        self.documents: list[dict] | None = None
        self.document_map: dict[int, dict] = {}

    def generate_embedding(self, text: str):
        if not text.strip():
            raise ValueError("Text must contain at least one non-whitespace character")
        embedding = self.model.encode([text])[0]
        return embedding

    def build_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {document["id"]: document for document in documents}
        document_texts = [
            f"{document['title']}: {document['description']}"
            for document in documents
        ]
        self.embeddings = self.model.encode(
            document_texts, show_progress_bar=True
        )
        os.makedirs(CACHE_DIR, exist_ok=True)
        np.save(MOVIE_EMBEDDINGS_PATH, self.embeddings)
        return self.embeddings

    def load_or_create_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {document["id"]: document for document in documents}
        if os.path.exists(MOVIE_EMBEDDINGS_PATH):
            self.embeddings = np.load(MOVIE_EMBEDDINGS_PATH)
            if len(self.embeddings) == len(documents):
                return self.embeddings
        return self.build_embeddings(documents)

    def search(self, query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
        if self.embeddings is None:
            raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")
        if limit <= 0:
            return []

        query_embedding = self.generate_embedding(query)
        scored_documents = [
            (
                cosine_similarity(query_embedding, document_embedding),
                self.documents[index],
            )
            for index, document_embedding in enumerate(self.embeddings)
        ]
        scored_documents.sort(key=lambda result: result[0], reverse=True)
        return [
            {
                "score": score,
                "title": document["title"],
                "description": document["description"],
            }
            for score, document in scored_documents[:limit]
        ]


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return float(dot_product / (norm1 * norm2))


def verify_model() -> None:
    semantic_search = SemanticSearch()
    print(f"Model loaded: {semantic_search.model}")
    print(f"Max sequence length: {semantic_search.model.max_seq_length}")


def embed_text(text: str) -> None:
    semantic_search = SemanticSearch()
    embedding = semantic_search.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")


def embed_query_text(query: str) -> None:
    semantic_search = SemanticSearch()
    embedding = semantic_search.generate_embedding(query.strip())
    print(f"Query: {query}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Shape: {embedding.shape}")


def verify_embeddings() -> None:
    semantic_search = SemanticSearch()
    documents = load_movies()
    embeddings = semantic_search.load_or_create_embeddings(documents)
    print(f"Number of docs:   {len(documents)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )


def semantic_search(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> None:
    semantic_searcher = SemanticSearch()
    documents = load_movies()
    semantic_searcher.load_or_create_embeddings(documents)
    results = semantic_searcher.search(query, limit)
    for rank, result in enumerate(results, start=1):
        print(f"{rank}. {result['title']} (score: {result['score']:.4f})")
        print(f"  {result['description']}\n")


def chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_CHUNK_OVERLAP,) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("Chunk size must be a positive integer")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be non-negative and smaller than chunk size")

    words = text.split()
    step = chunk_size - overlap
    return [
        " ".join(words[start : start + chunk_size])
        for start in range(0, len(words), step)
    ]

def semantic_chunk_text(text: str, max_chunk_size: int = DEFAULT_SEMANTIC_CHUNK_SIZE, overlap: int = 0,) -> list[str]:
    if max_chunk_size <= 0:
        raise ValueError("Maximum chunk size must be a positive integer")
    if overlap < 0 or overlap >= max_chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than maximum chunk size"
        )

    cleaned_text = text.strip()
    if not cleaned_text:
        return []

    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", cleaned_text)
        if sentence.strip()
    ]
    if len(sentences) == 1 and not sentences[0].endswith((".", "!", "?")):
        sentences = [cleaned_text]

    step = max_chunk_size - overlap
    chunks = []
    start = 0
    while start < len(sentences):
        chunk = " ".join(
            sentence.strip()
            for sentence in sentences[start : start + max_chunk_size]
            if sentence.strip()
        ).strip()
        if chunk:
            chunks.append(chunk)
        if start + max_chunk_size >= len(sentences):
            break
        start += step
    return chunks


class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name: str = SEMANTIC_MODEL_NAME) -> None:
        super().__init__(model_name)
        self.chunk_embeddings: np.ndarray | None = None
        self.chunk_metadata: list[dict] | None = None

    def build_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {document["id"]: document for document in documents}
        all_chunks: list[str] = []
        chunk_metadata: list[dict] = []

        for movie_idx, document in enumerate(self.documents):
            description = document["description"]
            if not description.strip():
                continue

            document_chunks = semantic_chunk_text(
                description,
                max_chunk_size=DEFAULT_SEMANTIC_CHUNK_SIZE,
                overlap=1,
            )
            total_chunks = len(document_chunks)
            for chunk_idx, chunk in enumerate(document_chunks):
                all_chunks.append(chunk)
                chunk_metadata.append(
                    {
                        "movie_idx": movie_idx,
                        "chunk_idx": chunk_idx,
                        "total_chunks": total_chunks,
                    }
                )

        self.chunk_embeddings = self.model.encode(
            all_chunks, show_progress_bar=True
        )
        self.chunk_metadata = chunk_metadata
        os.makedirs(CACHE_DIR, exist_ok=True)
        np.save(CHUNK_EMBEDDINGS_PATH, self.chunk_embeddings)
        with open(CHUNK_METADATA_PATH, "w", encoding="utf-8") as metadata_file:
            json.dump(
                {"chunks": chunk_metadata, "total_chunks": len(all_chunks)},
                metadata_file,
                indent=2,
            )
        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(
        self, documents: list[dict]
    ) -> np.ndarray:
        self.documents = documents
        self.document_map = {document["id"]: document for document in documents}
        expected_chunk_count = sum(
            len(
                semantic_chunk_text(
                    document["description"],
                    max_chunk_size=DEFAULT_SEMANTIC_CHUNK_SIZE,
                    overlap=1,
                )
            )
            for document in documents
            if document["description"].strip()
        )
        if os.path.exists(CHUNK_EMBEDDINGS_PATH) and os.path.exists(
            CHUNK_METADATA_PATH
        ):
            with open(CHUNK_METADATA_PATH, "r", encoding="utf-8") as metadata_file:
                metadata = json.load(metadata_file)
            if metadata.get("total_chunks") == expected_chunk_count:
                self.chunk_embeddings = np.load(CHUNK_EMBEDDINGS_PATH)
                if len(self.chunk_embeddings) == expected_chunk_count:
                    self.chunk_metadata = metadata["chunks"]
                    return self.chunk_embeddings
        return self.build_chunk_embeddings(documents)

    def search_chunks(self, query: str, limit: int = 10) -> list[dict]:
        if self.chunk_embeddings is None or self.chunk_metadata is None:
            raise ValueError(
                "No chunk embeddings loaded. Call `load_or_create_chunk_embeddings` first."
            )
        if self.documents is None:
            raise ValueError("No documents loaded for chunk search")
        if limit <= 0:
            return []

        query_embedding = self.generate_embedding(query)
        chunk_scores = []
        for chunk_idx, chunk_embedding in enumerate(self.chunk_embeddings):
            metadata = self.chunk_metadata[chunk_idx]
            chunk_scores.append(
                {
                    "chunk_idx": metadata["chunk_idx"],
                    "movie_idx": metadata["movie_idx"],
                    "score": cosine_similarity(query_embedding, chunk_embedding),
                }
            )

        movie_scores = {}
        for chunk_score in chunk_scores:
            movie_idx = chunk_score["movie_idx"]
            if (
                movie_idx not in movie_scores
                or chunk_score["score"] > movie_scores[movie_idx]
            ):
                movie_scores[movie_idx] = chunk_score["score"]

        ranked_movies = sorted(
            movie_scores.items(), key=lambda item: item[1], reverse=True
        )[:limit]
        results = []
        for movie_idx, score in ranked_movies:
            document = self.documents[movie_idx]
            results.append(
                {
                    "id": document["id"],
                    "title": document["title"],
                    "document": document["description"][:100],
                    "score": round(score, 3),
                }
            )
        return results