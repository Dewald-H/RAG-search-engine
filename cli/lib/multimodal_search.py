from PIL import Image
from sentence_transformers import SentenceTransformer

from .search_utils import load_movies
from .semantic_search import cosine_similarity


class MultimodalSearch:
    def __init__(
        self,
        documents: list[dict] | None = None,
        model_name: str = "clip-ViT-B-32",
    ) -> None:
        self.documents = documents or []
        self.model = SentenceTransformer(model_name)
        self.texts = [
            f"{document['title']}: {document['description']}"
            for document in self.documents
        ]
        self.text_embeddings = (
            self.model.encode(self.texts, show_progress_bar=True)
            if self.texts
            else None
        )

    def embed_image(self, image_path: str):
        with Image.open(image_path) as image:
            embedding = self.model.encode([image])[0]
        return embedding

    def search_with_image(self, image_path: str, limit: int = 5) -> list[dict]:
        if self.text_embeddings is None:
            return []

        image_embedding = self.embed_image(image_path)
        scored_results = []
        for document, text_embedding in zip(
            self.documents, self.text_embeddings
        ):
            scored_results.append(
                {
                    "id": document["id"],
                    "title": document["title"],
                    "description": document["description"],
                    "similarity": cosine_similarity(
                        image_embedding, text_embedding
                    ),
                }
            )

        scored_results.sort(
            key=lambda result: result["similarity"], reverse=True
        )
        return scored_results[:limit]


def verify_image_embedding(image_path: str) -> None:
    multimodal_search = MultimodalSearch()
    embedding = multimodal_search.embed_image(image_path)
    print(f"Embedding shape: {embedding.shape[0]} dimensions")


def image_search_command(image_path: str) -> list[dict]:
    multimodal_search = MultimodalSearch(load_movies())
    return multimodal_search.search_with_image(image_path, limit=5)
