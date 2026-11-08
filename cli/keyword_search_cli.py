import argparse
import math
from lib.keyword_search import search_command, build_command
from lib.keyword_search import InvertedIndex, tokenize_term

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("build", help="Build the inverted index")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")

    tf_parser = subparsers.add_parser("tf", help="Get a term frequency")
    tf_parser.add_argument("doc_id", type=int, help="Document ID")
    tf_parser.add_argument("term", type=str, help="Single term to look up")

    idf_parser = subparsers.add_parser("idf", help="Get inverse document frequency")
    idf_parser.add_argument("term", type=str, help="Single term to look up")

    tfidf_parser = subparsers.add_parser("tfidf", help="Get a document's TF-IDF score")
    tfidf_parser.add_argument("doc_id", type=int, help="Document ID")
    tfidf_parser.add_argument("term", type=str, help="Single term to score")

    args = parser.parse_args()

    match args.command:
        case "build":
            print("Building inverted index...")
            build_command()
            print("Inverted index built successfully...")
        case "search":
            print(f"Searching for: {args.query}")
            results = search_command(args.query)
            for i, res in enumerate(results):
                print(f"{res['id']}: {res['title']}")
        case "tf":
            index = InvertedIndex()
            index.load()
            term = tokenize_term(args.term)
            print(index.get_tf(args.doc_id, term))
        case "idf":
            index = InvertedIndex()
            index.load()
            term = tokenize_term(args.term)
            total_doc_count = len(index.docmap)
            term_match_doc_count = len(index.get_documents(term))
            idf = math.log((total_doc_count + 1) / (term_match_doc_count + 1))
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")
        case "tfidf":
            index = InvertedIndex()
            index.load()
            term = tokenize_term(args.term)
            tf = index.get_tf(args.doc_id, term)
            total_doc_count = len(index.docmap)
            term_match_doc_count = len(index.get_documents(term))
            idf = math.log((total_doc_count + 1) / (term_match_doc_count + 1))
            tf_idf = tf * idf
            print(f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()