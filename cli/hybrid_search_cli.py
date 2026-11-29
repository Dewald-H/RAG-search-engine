import argparse
import os

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from lib.hybrid_search import HybridSearch, normalize
from lib.search_utils import DEFAULT_SEARCH_LIMIT, load_movies


def normalize_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []

    min_score = min(scores)
    max_score = max(scores)

    if min_score == max_score:
        return [1.0 for _ in scores]

    return [(score - min_score) / (max_score - min_score) for score in scores]


def build_enhancement_prompt(query: str, method: str) -> str:
    if method == "spell":
        return (
            "Fix any spelling errors in the user-provided movie search query below.\n"
            "Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.\n"
            "Preserve punctuation and capitalization unless a change is required for a typo fix.\n"
            "If there are no spelling errors, or if you're unsure, output the original query unchanged.\n"
            "Output only the final query text, nothing else.\n"
            f'User query: "{query}"'
        )

    if method == "rewrite":
        return (
            "Rewrite the user-provided movie search query below to be more specific and searchable.\n\n"
            "Consider:\n"
            "- Common movie knowledge (famous actors, popular films)\n"
            "- Genre conventions (horror = scary, animation = cartoon)\n"
            "- Keep the rewritten query concise (under 10 words)\n"
            "- Use a Google-style search query that is specific enough to yield relevant results\n"
            "- Don't use boolean logic\n\n"
            "Examples:\n"
            '- "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"\n'
            '- "movie about bear in london with marmalade" -> "Paddington London marmalade"\n'
            '- "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"\n\n'
            "If you cannot improve the query, output the original unchanged.\n"
            "Output only the rewritten query text, nothing else.\n\n"
            f'User query: "{query}"'
        )

    if method == "expand":
        return (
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

    return query


def enhance_query(query: str, method: str) -> str:
    if method not in ("spell", "rewrite", "expand"):
        return query

    load_dotenv()
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    prompt = build_enhancement_prompt(query, method)
    messages: list[ChatCompletionMessageParam] = [
        {"role": "user", "content": prompt}
    ]

    response = client.chat.completions.create(
        model="openrouter/free",
        messages=messages,
    )

    enhanced = response.choices[0].message.content
    enhanced = enhanced.strip() if enhanced else ""

    if method == "expand" and enhanced:
        return f"{query} {enhanced}".strip()

    return enhanced if enhanced else query


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser("normalize", help="Normalize scores")
    normalize_parser.add_argument("scores", nargs="*", type=float)

    weighted_parser = subparsers.add_parser(
        "weighted-search", help="Search movies using weighted hybrid search"
    )
    weighted_parser.add_argument("query", type=str, help="Search query")
    weighted_parser.add_argument(
        "--alpha", type=float, default=0.5, help="BM25 weight"
    )
    weighted_parser.add_argument(
        "--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Maximum results"
    )

    rrf_parser = subparsers.add_parser(
        "rrf-search", help="Search movies using reciprocal rank fusion"
    )
    rrf_parser.add_argument("query", type=str, help="Search query")
    rrf_parser.add_argument(
        "-k", type=int, default=60, help="RRF ranking constant"
    )
    rrf_parser.add_argument(
        "--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Maximum results"
    )
    rrf_parser.add_argument(
        "--enhance",
        type=str,
        choices=["spell", "rewrite", "expand"],
        help="Query enhancement method",
    )

    args = parser.parse_args()

    match args.command:
        case "normalize":
            for score in normalize_scores(args.scores):
                print(f"* {score:.4f}")
        case "weighted-search":
            documents = load_movies()
            hybrid_search = HybridSearch(documents)
            results = hybrid_search.weighted_search(
                args.query, args.alpha, args.limit
            )
            for rank, result in enumerate(results, start=1):
                document = result["document"]
                print(f"{rank}. {document['title']}")
                print(f"  Hybrid Score: {result['hybrid_score']:.3f}")
                print(
                    f"  BM25: {result['bm25_score']:.3f}, "
                    f"Semantic: {result['semantic_score']:.3f}"
                )
                print(f"  {document['description'][:100]}...")
        case "rrf-search":
            documents = load_movies()
            hybrid_search = HybridSearch(documents)
            query = args.query
            if args.enhance:
                enhanced_query = enhance_query(query, args.enhance)
                print(
                    f"Enhanced query ({args.enhance}): "
                    f"'{query}' -> '{enhanced_query}'\n"
                )
                query = enhanced_query
            results = hybrid_search.rrf_search(query, args.k, args.limit)
            for rank, result in enumerate(results, start=1):
                document = result["document"]
                bm25_rank = result["bm25_rank"]
                semantic_rank = result["semantic_rank"]
                print(f"{rank}. {document['title']}")
                print(f"  RRF Score: {result['rrf_score']:.3f}")
                print(
                    f"  BM25 Rank: {bm25_rank if bm25_rank is not None else '-'}, "
                    f"Semantic Rank: {semantic_rank if semantic_rank is not None else '-'}"
                )
                print(f"  {document['description'][:100]}...")
        case _:
            parser.print_help()


if __name__ == "__main__":
    load_dotenv()
    main()
