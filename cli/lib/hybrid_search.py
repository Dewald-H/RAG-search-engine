import json
import os
import re
import time

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from sentence_transformers import CrossEncoder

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

    def get_openrouter_client(self) -> OpenAI:
        load_dotenv()
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable not set")
        return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    def enhance_query(self, query: str, method: str) -> str:
        if method not in ("spell", "rewrite", "expand"):
            return query

        if method == "spell":
            prompt = (
                "Fix any spelling errors in the user-provided movie search query below.\n"
                "Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.\n"
                "Preserve punctuation and capitalization unless a change is required for a typo fix.\n"
                "If there are no spelling errors, or if you're unsure, output the original query unchanged.\n"
                "Output only the final query text, nothing else.\n"
                f'User query: "{query}"'
            )
        elif method == "rewrite":
            prompt = (
                "Rewrite the user-provided movie search query below to be more specific and searchable.\n\n"
                "Consider:\n"
                "- Common movie knowledge (famous actors, popular films)\n"
                "- Genre conventions (horror = scary, animation = cartoon)\n"
                "- Keep the rewritten query concise (under 10 words)\n"
                "- Use a Google-style search query specific enough to yield relevant results\n"
                "- Don't use boolean logic\n\n"
                "Examples:\n"
                '- "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"\n'
                '- "movie about bear in london with marmalade" -> "Paddington London marmalade"\n'
                '- "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"\n\n'
                "If you cannot improve the query, output the original unchanged.\n"
                "Output only the rewritten query text, nothing else.\n\n"
                f'User query: "{query}"'
            )
        else:
            prompt = (
                "Expand the user-provided movie search query below with related terms.\n\n"
                "Add synonyms and related concepts that might appear in movie descriptions.\n"
                "Keep expansions relevant and focused.\n"
                "Output only the additional terms; they will be appended to the original query.\n\n"
                "Examples:\n"
                '- "scary bear movie" -> "scary horror grizzly bear movie terrifying film"\n'
                '- "action movie with bear" -> "action thriller bear chase fight adventure"\n'
                '- "comedy with bear" -> "comedy funny bear humor lighthearted"\n\n'
                f'User query: "{query}"'
            )

        client = self.get_openrouter_client()
        messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": prompt}]
        response = client.chat.completions.create(model="openrouter/free", messages=messages)
        enhanced = (response.choices[0].message.content or "").strip()
        if method == "expand" and enhanced:
            return f"{query} {enhanced}".strip()
        return enhanced if enhanced else query

    def rerank_individual(
        self, query: str, results: list[dict], delay_seconds: float = 3
    ) -> list[dict]:
        client = self.get_openrouter_client()

        for index, result in enumerate(results):
            document = result["document"]
            prompt = (
                "Rate how well this movie matches the search query.\n\n"
                f'Query: "{query}"\n'
                f'Movie: {document.get("title", "")} - {document.get("description", "")}\n\n'
                "Consider:\n"
                "- Direct relevance to query\n"
                "- User intent (what they're looking for)\n"
                "- Content appropriateness\n\n"
                "Rate 0-10 (10 = perfect match).\n"
                "Output ONLY the number in your response, no other text or explanation.\n\n"
                "Score:"
            )
            messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": prompt}]
            response = client.chat.completions.create(model="openrouter/free", messages=messages)
            text = (response.choices[0].message.content or "").strip()
            match = re.search(r"(?:10(?:\.0*)?|(?:[0-9])(?:\.\d+)?)", text)
            score = float(match.group(0)) if match else 0.0
            result["rerank_score"] = min(max(score, 0.0), 10.0)

            if index < len(results) - 1:
                time.sleep(delay_seconds)

        return sorted(results, key=lambda result: result["rerank_score"], reverse=True)

    def rerank_batch(self, query: str, results: list[dict]) -> list[dict]:
        doc_list = "\n".join(
            f'{result["document"].get("id", "")}: '
            f'{result["document"].get("title", "")} - '
            f'{result["document"].get("description", "")}'
            for result in results
        )
        prompt = (
            "Rank the movies listed below by relevance to the following search query.\n\n"
            f'Query: "{query}"\n\n'
            "Movies:\n"
            f"{doc_list}\n\n"
            "Return the movie IDs in order of relevance, best match first.\n\n"
            "Your response must be a raw JSON array of integers.\n"
            "Do not wrap the JSON in Markdown. Do not use a ```json code block.\n"
            "Do not include any explanatory text.\n\n"
            "For example:\n"
            "[75, 12, 34, 2, 1]\n\n"
            "Ranking:"
        )

        client = self.get_openrouter_client()
        messages: list[ChatCompletionMessageParam] = [
            {"role": "user", "content": prompt}
        ]
        response = client.chat.completions.create(
            model="openrouter/free",
            messages=messages,
        )

        text = (response.choices[0].message.content or "").strip()
        try:
            ranked_ids = json.loads(text)
        except json.JSONDecodeError:
            return results

        if not isinstance(ranked_ids, list):
            return results

        rank_by_id = {
            movie_id: rank
            for rank, movie_id in enumerate(ranked_ids, start=1)
            if isinstance(movie_id, int)
        }

        fallback_rank = len(rank_by_id) + 1
        reranked_results = []
        for result in results:
            movie_id = result["document"].get("id")
            rerank_rank = rank_by_id.get(movie_id, fallback_rank)
            fallback_rank += 1
            result["rerank_rank"] = rerank_rank
            reranked_results.append(result)

        return sorted(reranked_results, key=lambda result: result["rerank_rank"])

    def rerank_cross_encoder(self, query: str, results: list[dict]) -> list[dict]:
        pairs = [
            [
                query,
                f'{result["document"].get("title", "")} - '
                f'{result["document"].get("description", "")}',
            ]
            for result in results
        ]

        cross_encoder = CrossEncoder(
            "cross-encoder/ms-marco-TinyBERT-L2-v2",
            device="cpu",
        )
        scores = cross_encoder.predict(pairs)

        for result, score in zip(results, scores):
            result["cross_encoder_score"] = float(score)

        return sorted(
            results,
            key=lambda result: result["cross_encoder_score"],
            reverse=True,
        )

    def evaluate_results(self, query: str, results: list[dict]) -> list[int]:
        formatted_results = "\n".join(
            f'{index}. {result["document"].get("title", "")} - '
            f'{result["document"].get("description", "")}'
            for index, result in enumerate(results, start=1)
        )
        prompt = (
            "Rate how relevant each result is to this query on a 0-3 scale:\n\n"
            f'Query: "{query}"\n\n'
            "Results:\n"
            f"{formatted_results}\n\n"
            "Scale:\n"
            "- 3: Highly relevant\n"
            "- 2: Relevant\n"
            "- 1: Marginally relevant\n"
            "- 0: Not relevant\n\n"
            "Do NOT give any numbers other than 0, 1, 2, or 3.\n\n"
            "Return ONLY the scores in the same order you were given the documents. "
            "Return a valid JSON list, nothing else. For example:\n\n"
            "[2, 0, 3, 2, 0, 1]"
        )

        client = self.get_openrouter_client()
        messages: list[ChatCompletionMessageParam] = [
            {"role": "user", "content": prompt}
        ]
        response = client.chat.completions.create(
            model="openrouter/free",
            messages=messages,
        )

        text = (response.choices[0].message.content or "").strip()
        try:
            scores = json.loads(text)
        except json.JSONDecodeError:
            return [0] * len(results)

        if not isinstance(scores, list):
            return [0] * len(results)

        normalized_scores = [
            score if isinstance(score, int) and 0 <= score <= 3 else 0
            for score in scores
        ]
        if len(normalized_scores) < len(results):
            normalized_scores.extend([0] * (len(results) - len(normalized_scores)))

        return normalized_scores[:len(results)]
