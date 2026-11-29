import argparse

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
            results = hybrid_search.rrf_search(args.query, args.k, args.limit)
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
    main()
