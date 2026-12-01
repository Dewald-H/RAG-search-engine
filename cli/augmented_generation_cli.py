import argparse

from lib.aumented_generation import (
    answer_question,
    answer_with_citations,
    generate_answer,
    summarize_results,
)
from lib.hybrid_search import HybridSearch
from lib.search_utils import load_movies


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retrieval Augmented Generation CLI"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    summarize_parser = subparsers.add_parser(
        "summarize", help="Summarize multiple search results"
    )
    summarize_parser.add_argument("query", type=str, help="Search query to summarize")
    summarize_parser.add_argument(
        "--limit", type=int, default=5, help="Number of search results to retrieve"
    )

    citations_parser = subparsers.add_parser(
        "citations", help="Answer a query with citations to search results"
    )
    citations_parser.add_argument("query", type=str, help="Query to answer")
    citations_parser.add_argument(
        "--limit", type=int, default=5, help="Number of search results to retrieve"
    )

    question_parser = subparsers.add_parser(
        "question", help="Answer a conversational question using movie search"
    )
    question_parser.add_argument("question", type=str, help="Question to answer")
    question_parser.add_argument(
        "--limit", type=int, default=5, help="Number of search results to retrieve"
    )

    args = parser.parse_args()

    match args.command:
        case "rag":
            hybrid_search = HybridSearch(load_movies())
            results, answer = generate_answer(hybrid_search, args.query)
            print("Search Results:")
            for result in results:
                print(f"- {result['document'].get('title', '')}")
            print("\nRAG Response:")
            print(answer)
        case "summarize":
            hybrid_search = HybridSearch(load_movies())
            results, summary = summarize_results(
                hybrid_search, args.query, args.limit
            )
            print("Search Results:")
            for result in results:
                print(f"  - {result['document'].get('title', '')}")
            print("\nLLM Summary:")
            print(summary)
        case "citations":
            hybrid_search = HybridSearch(load_movies())
            results, answer = answer_with_citations(
                hybrid_search, args.query, args.limit
            )
            print("Search Results:")
            for result in results:
                print(f"  - {result['document'].get('title', '')}")
            print("\nLLM Answer:")
            print(answer)
        case "question":
            hybrid_search = HybridSearch(load_movies())
            results, answer = answer_question(
                hybrid_search, args.question, args.limit
            )
            print("Search Results:")
            for result in results:
                print(f"  - {result['document'].get('title', '')}")
            print("\nAnswer:")
            print(answer)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
