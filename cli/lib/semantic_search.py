from sentence_transformers import SentenceTransformer

from .search_utils import SEMANTIC_MODEL_NAME


class SemanticSearch:
    def __init__(self) -> None:
        self.model = SentenceTransformer(SEMANTIC_MODEL_NAME)


def verify_model() -> None:
    semantic_search = SemanticSearch()
    print(f"Model loaded: {semantic_search.model}")
    print(f"Max sequence length: {semantic_search.model.max_seq_length}")