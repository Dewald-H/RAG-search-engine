import argparse

from lib.semantic_search import (
    embed_query_text,
    embed_text,
    semantic_search,
    verify_embeddings,
    verify_model,
)
from lib.search_utils import DEFAULT_SEARCH_LIMIT


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    subparsers.add_parser("verify", help="Load and verify the embedding model")
    embed_text_parser = subparsers.add_parser(
        "embed-text", help="Generate an embedding for text"
    )
    embed_text_parser.add_argument("text", type=str, help="Text to embed")
    embed_query_parser = subparsers.add_parser(
        "embed-query", help="Generate an embedding for a search query"
    )
    embed_query_parser.add_argument("query", type=str, help="Query to embed")
    subparsers.add_parser(
        "verify-embeddings", help="Build or load and verify movie embeddings"
    )
    search_parser = subparsers.add_parser(
        "search", help="Search movies by semantic similarity"
    )
    search_parser.add_argument("query", type=str, help="Natural language search query")
    search_parser.add_argument(
        "--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Maximum number of results"
    )
    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()
        case "embed-text":
            embed_text(args.text)
        case "embed-query":
            embed_query_text(args.query)
        case "verify-embeddings":
            verify_embeddings()
        case "search":
            semantic_search(args.query, args.limit)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
