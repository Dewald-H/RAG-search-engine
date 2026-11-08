import os
import math
import pickle
import string
from collections import defaultdict
from collections import Counter
from nltk.stem import PorterStemmer
from .search_utils import (
    CACHE_DIR,
    DEFAULT_SEARCH_LIMIT,
    STOPWORDS_PATH,
    load_movies,
    BM25_K1,
    BM25_B,
)

class InvertedIndex:
    def __init__(self) -> None:
        self.index = defaultdict(set)
        self.docmap: dict[int, dict] = {}
        self.term_frequencies: dict[int, Counter] = {}
        self.doc_lengths: dict[int, int] = {}
        self.index_path = os.path.join(CACHE_DIR, "index.pkl")
        self.docmap_path = os.path.join(CACHE_DIR, "docmap.pkl")
        self.term_frequencies_path = os.path.join(CACHE_DIR, "term_frequencies.pkl")
        self.doc_lengths_path = os.path.join(CACHE_DIR, "doc_lengths.pkl")

    def build(self) -> None:
        for movie in load_movies():
            doc_id = movie["id"]
            self.docmap[doc_id] = movie
            text = f"{movie['title']} {movie['description']}"
            self.__add_document(doc_id, text)

    def save(self) -> None:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(self.index_path, "wb") as index_file:
            pickle.dump(self.index, index_file)
        with open(self.docmap_path, "wb") as docmap_file:
            pickle.dump(self.docmap, docmap_file)
        with open(self.term_frequencies_path, "wb") as frequencies_file:
            pickle.dump(self.term_frequencies, frequencies_file)
        with open(self.doc_lengths_path, "wb") as lengths_file:
            pickle.dump(self.doc_lengths, lengths_file)

    def load(self) -> None:
        if not os.path.isfile(self.index_path):
            raise FileNotFoundError(f"Index file not found: {self.index_path}")
        if not os.path.isfile(self.docmap_path):
            raise FileNotFoundError(f"Document map file not found: {self.docmap_path}")
        with open(self.index_path, "rb") as index_file:
            self.index = pickle.load(index_file)
        with open(self.docmap_path, "rb") as docmap_file:
            self.docmap = pickle.load(docmap_file)
        if not os.path.isfile(self.term_frequencies_path):
            raise FileNotFoundError(
                f"Term frequencies file not found: {self.term_frequencies_path}"
            )
        with open(self.term_frequencies_path, "rb") as frequencies_file:
            self.term_frequencies = pickle.load(frequencies_file)
        if not os.path.isfile(self.doc_lengths_path):
            raise FileNotFoundError(f"Document lengths file not found: {self.doc_lengths_path}")
        with open(self.doc_lengths_path, "rb") as lengths_file:
            self.doc_lengths = pickle.load(lengths_file)

    def get_documents(self, term: str) -> list[int]:
        return sorted(self.index.get(term, set()))

    def get_tf(self, doc_id: int, term: str) -> int:
        return self.term_frequencies.get(doc_id, Counter()).get(term, 0)

    def get_bm25_idf(self, term: str) -> float:
        total_doc_count = len(self.docmap)
        document_frequency = len(self.get_documents(term))
        return math.log(
            (total_doc_count - document_frequency + 0.5)
            / (document_frequency + 0.5)
            + 1
        )

    def get_bm25_tf(
        self, doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B
    ) -> float:
        tf = self.get_tf(doc_id, term)
        avg_doc_length = self.__get_avg_doc_length()
        if avg_doc_length == 0:
            length_normalization = 1.0
        else:
            length_normalization = (1 - b) + b * (
                self.doc_lengths.get(doc_id, 0) / avg_doc_length
            )
        return (tf * (k1 + 1)) / (tf + k1 * length_normalization)

    def bm25(self, doc_id: int, term: str) -> float:
        return self.get_bm25_tf(doc_id, term) * self.get_bm25_idf(term)

    def bm25_search(
        self, query: str, limit: int = DEFAULT_SEARCH_LIMIT
    ) -> list[tuple[dict, float]]:
        query_tokens = tokenize_text(query)
        scores = {}
        for doc_id in self.docmap:
            total_score = sum(self.bm25(doc_id, token) for token in query_tokens)
            scores[doc_id] = total_score
        ranked_doc_ids = sorted(
            scores, key=lambda doc_id: scores[doc_id], reverse=True
        )[:limit]
        return [(self.docmap[doc_id], scores[doc_id]) for doc_id in ranked_doc_ids]

    def __get_avg_doc_length(self) -> float:
        if not self.doc_lengths:
            return 0.0
        return sum(self.doc_lengths.values()) / len(self.doc_lengths)

    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = tokenize_text(text)
        self.doc_lengths[doc_id] = len(tokens)
        for token in tokens:
            self.index[token].add(doc_id)
            self.term_frequencies.setdefault(doc_id, Counter())[token] += 1

def tokenize_term(term: str) -> str:
    tokens = tokenize_text(term)
    if len(tokens) != 1:
        raise ValueError("Expected input that tokenizes to exactly one token")
    return tokens[0]

def bm25_idf_command(term: str) -> float:
    index = InvertedIndex()
    index.load()
    token = tokenize_term(term)
    return index.get_bm25_idf(token)

def bm25_tf_command(
    doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B
) -> float:
    index = InvertedIndex()
    index.load()
    token = tokenize_term(term)
    return index.get_bm25_tf(doc_id, token, k1, b)

def build_command() -> None:
    index = InvertedIndex()
    index.build()
    index.save()

def search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    index = InvertedIndex()
    try:
        index.load()
    except FileNotFoundError as error:
        print(f"Error: {error}")
        raise SystemExit(1)

    if limit <= 0:
        return []
    results = []
    seen_doc_ids = set()
    for token in tokenize_text(query):
        for doc_id in index.get_documents(token):
            if doc_id in seen_doc_ids:
                continue
            seen_doc_ids.add(doc_id)
            results.append(index.docmap[doc_id])
            if len(results) >= min(limit, DEFAULT_SEARCH_LIMIT):
                return results
    return results

def has_matching_token(query_tokens: list[str], title_tokens: list[str]) -> bool:
    for query_token in query_tokens:
        for title_token in title_tokens:
            if query_token in title_token:
                return True
    return False

def preprocess_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

def load_stopwords() -> list[str]:
    with open(STOPWORDS_PATH, "r") as f:
        return [preprocess_text(word) for word in f.read().splitlines()]

STOPWORDS = load_stopwords()

def tokenize_text(text: str) -> list[str]:
    text = preprocess_text(text)
    tokens = text.split()
    valid_tokens = []
    for token in tokens:
        if token:
            valid_tokens.append(token)
    filtered_words = []
    for word in valid_tokens:
        if word not in STOPWORDS:
            filtered_words.append(word)
    stemmer = PorterStemmer()
    stemmed_words = []
    for word in filtered_words:
        stemmed_words.append(stemmer.stem(word))
    return stemmed_words