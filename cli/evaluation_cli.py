import argparse
import json

from lib.hybrid_search import HybridSearch
from lib.search_utils import PROJECT_ROOT, load_movies


def main() -> None:
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of results to evaluate (k for precision@k, recall@k)",
    )

    args = parser.parse_args()
    limit = args.limit

    golden_dataset_path = f"{PROJECT_ROOT}/data/golden_dataset.json"
    with open(golden_dataset_path, "r", encoding="utf-8") as dataset_file:
        dataset = json.load(dataset_file)

    hybrid_search = HybridSearch(load_movies())

    print(f"k={limit}\n")

    for test_case in dataset["test_cases"]:
        query = test_case["query"]
        relevant_docs = test_case["relevant_docs"]
        relevant_set = set(relevant_docs)

        results = hybrid_search.rrf_search(query, k=60, limit=limit)
        retrieved_titles = [result["document"]["title"] for result in results]
        relevant_retrieved = sum(
            title in relevant_set for title in retrieved_titles
        )
        precision = relevant_retrieved / len(retrieved_titles) if retrieved_titles else 0.0
        recall = relevant_retrieved / len(relevant_docs) if relevant_docs else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        print(f"- Query: {query}")
        print(f"  - Precision@{limit}: {precision:.4f}")
        print(f"  - Recall@{limit}: {recall:.4f}")
        print(f"  - F1 Score: {f1:.4f}")
        print(f"  - Retrieved: {', '.join(retrieved_titles)}")
        print(f"  - Relevant: {', '.join(relevant_docs)}\n")


if __name__ == "__main__":
    main()
