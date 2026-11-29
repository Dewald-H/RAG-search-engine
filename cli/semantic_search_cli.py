import argparse

from lib.semantic_search import (
    ChunkedSemanticSearch,
    embed_query_text,
    embed_text,
    chunk_text,
    semantic_chunk_text,
    semantic_search,
    verify_embeddings,
    verify_model,
)
from lib.search_utils import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_SEMANTIC_CHUNK_SIZE,
    DEFAULT_SEARCH_LIMIT,
    load_movies,
)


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
    chunked_search_parser = subparsers.add_parser(
        "search-chunked", help="Search movies using chunk embeddings"
    )
    chunked_search_parser.add_argument(
        "query", type=str, help="Natural language search query"
    )
    chunked_search_parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_SEARCH_LIMIT,
        help="Maximum number of results",
    )
    chunk_parser = subparsers.add_parser(
        "chunk", help="Split text into fixed-size word chunks"
    )
    chunk_parser.add_argument("text", type=str, help="Text to split into chunks")
    chunk_parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Number of words per chunk",
    )
    chunk_parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help="Number of words shared between adjacent chunks",
    )
    semantic_chunk_parser = subparsers.add_parser(
        "semantic-chunk", help="Split text into sentence-based chunks"
    )
    semantic_chunk_parser.add_argument(
        "text", type=str, help="Text to split into semantic chunks"
    )
    semantic_chunk_parser.add_argument(
        "--max-chunk-size",
        type=int,
        default=DEFAULT_SEMANTIC_CHUNK_SIZE,
        help="Maximum number of sentences per chunk",
    )
    semantic_chunk_parser.add_argument(
        "--overlap",
        type=int,
        default=0,
        help="Number of sentences shared between adjacent chunks",
    )
    subparsers.add_parser(
        "embed-chunks", help="Generate and cache embeddings for movie chunks"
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
        case "search-chunked":
            documents = load_movies()
            semantic_searcher = ChunkedSemanticSearch()
            semantic_searcher.load_or_create_chunk_embeddings(documents)
            results = semantic_searcher.search_chunks(args.query, args.limit)
            for i, result in enumerate(results, start=1):
                print(f"\n{i}. {result['title']} (score: {result['score']:.4f})")
                print(f"   {result['document']}...")
        case "chunk":
            chunks = chunk_text(args.text, args.chunk_size, args.overlap)
            print(f"Chunking {len(args.text)} characters")
            for number, chunk in enumerate(chunks, start=1):
                print(f"{number}. {chunk}")
        case "semantic-chunk":
            chunks = semantic_chunk_text(
                args.text, args.max_chunk_size, args.overlap
            )
            print(f"Semantically chunking {len(args.text)} characters")
            for number, chunk in enumerate(chunks, start=1):
                print(f"{number}. {chunk}")
        case "embed-chunks":
            documents = load_movies()
            semantic_searcher = ChunkedSemanticSearch()
            embeddings = semantic_searcher.load_or_create_chunk_embeddings(documents)
            print(f"Generated {len(embeddings)} chunked embeddings")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
