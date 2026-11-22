import argparse

from lib.semantic_search import embed_text, verify_embeddings, verify_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    subparsers.add_parser("verify", help="Load and verify the embedding model")
    embed_text_parser = subparsers.add_parser(
        "embed-text", help="Generate an embedding for text"
    )
    embed_text_parser.add_argument("text", type=str, help="Text to embed")
    subparsers.add_parser(
        "verify-embeddings", help="Build or load and verify movie embeddings"
    )
    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()
        case "embed-text":
            embed_text(args.text)
        case "verify-embeddings":
            verify_embeddings()
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
