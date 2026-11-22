# RAG-search-engine

## Overview

This project covers the basic functionality of how RAG search engines work. `THIS DOCUMENT DOES NOT EXPLAIN THE CODE OF THIS PROJECT`. This document covers and explains the concepts used to build a RAG search engine. To fully grasp the concepts explained, it is best to research the dicussed topics further and attempt your own implementation of this project.s

Some of the topics that will be covered:

- Text Preprocessing
- TF-IDF
- Keyword Search
- Semantic Search
- Chunking
- Hybrid Search
- LLMs
- Reranking
- Evaluation
- Augmented Generation
- Agentic
- Multimodal

Good search is more than exact keyword matches. A good search engine is able to:

- Find relevant results even if the search terms don't match exactly.
- Match based on semantic meaning, not just keywords.
- Understand user intent and context.
- Provide succint results that go beyond raw data.

__RAG__ (Retrieval Augmented Generation) helps achieve this.

- **R: R**etrieve information via a search algorithm
- **A: A**ugment instructions with the search results
- **G: G**enerate better, and more accurate information using LLMs

This project's implementation uses collection of command line scripts that perform search operations on a local dataset of movies. These scripts can be found in the `cli/` directory.

Before getting to advanced RAG techniques, let's have a brief look at keyword search, because the majority of the project builds on top of it. Keyword search is exactly what it sounds like: we check whether the user's search terms exist in our dataset and return matching results. Many modern search systems, including RAG systems, use keyword search as a foundational component.

The more precise the terminology is in a given domain, the more powerful keyword search becomes. For example:

| Query | Keyword Search | Semantic-only Search |
|---|---|---|
| COVID-19 | Finds documents specifically about COVID-19 | Finds less-related content about "respiratory virusses" or "pandemic diseases" | 
| Alien movie | Only finds "Alien" | Finds similar movies like "Invaders from Mars" or "E.T." |

With medical search precision is the desired outcome and for that scenario keyword search will work better. With movie search generalization is the desired outcome and for that scenario another search method like semantic search will work better. Semantic search finds similarities...more on that later.

## Text Processing

**Exact** matching, isn't particularly useful. It's rare that a user searching for "The Alien" wants us to exclude results like:

- "the alien" (different case)
- "Alien" (missing "The")
- "Aliens" (plural form)

Keyword search doesn't need to be exact; in fact, it shouldn't be. To improve keyword search, we need to do some text processing.

Some of the text processing used in this project include:
```text
Case insensitivity: Convert all text to lowercase
    "The Matrix" becomes "the matrix"
    "HE IS HERE" becomes "he is here"

Remove punctuation: We don't care about periods, commas, etc.
    "Hello, world!" becomes "hello world"
    "sci-fi" becomes "scifi"

Tokenization: Break text into individual words
    "the matrix" becomes ["the", "matrix"]
    "hello world" becomes ["hello", "world"]

Stop words: Remove common stop words that don't add much meaning
    ["the", "matrix"] becomes ["matrix"]
    ["a", "puppy"] becomes ["puppy"]

Stemming: Keep only the stem of words
    ["running", "jumping"] becomes ["run", "jump"]
    ["watching", "windmills"] becomes ["watch", "windmill"]
```
### Tokenization
Tokenization means splitting text into smaller pieces, called tokens. Simple word-based tokenization looks like this:

- Input: "The Matrix is a great movie!"
- Output: ["the", "matrix", "is", "a", "great", "movie"]

Tokens in the context of LLMs don't map one-to-one with words.

### Stopwords
Why Remove Stop Words?

Our goal is to match words from the user's input to words in our dataset. If we don't remove stop words, we can get some pretty misleading results. Here's an example:

**User query:** "the bear"

**Results:**

- "Jungle Bear": matches "bear".
- "The Terminator": matches "the".

Both movies match, but "Jungle Bear" is clearly more relevant. "The Terminator" matches only on a low-value stop word.

### Stemming
When we have a list of tokens, we need to reduce related word forms to a shared base form. This helps match different variations of the same word.

For example:

- running, runs → run
- jumping, jumps, jumped → jump
- watching, watches, watched → watch

Why Stem Words?

Our goal is to match words from the user's input to words in our dataset. If we don't stem words, we can miss valid results. Here's an example:

**User query:** "running"

- A River Runs Through It: Not returned – no exact match for "running"
- Run Baby Run: Not returned – no exact match for "running"

Both contain the concept, but in different forms that don't quite match the query. Implementing stemming from scratch is a lot of work and for that reason the nltk.stem library is used to handle stemming.

## TF-IDF

### Inverted Index

An inverted index is what makes keyword search fast. It's like a SQL database index, but for text. Instead of scanning every document on every search, we build a lookup table ahead of time.

A "forward index" maps location → value. An "inverted index" maps value → location.

Here's an example mapping words to the document IDs where they appear:

- matrix → [1, 5, 10]
- hacker → [1, 8]
- reality → [1, 3, 7]

Using an inverted index is fast: each token lookup is O(1) on average. Building the index is slower because we still have to read and tokenize every document once.

### Term Frequency

Term frequency (TF) measures how often a word occurs in a document.

For example:
Freddy teaches __students__ programming while enjoying his __salmon__ for lunch. The __students__ gather round as they learn debugging techniques, and all __students__ leave with new coding skills.

Term frequencies:
- students appears 3 times
- salmon appears 1 time

This is a signal that students is probably more important than salmon in this document.

### Inverse Document Frequency (IDF)

Inverse document frequency is a way of handling common words that are specific to a given dataset, not just generic stop words.

Consider a search query for our movie dataset:
```text
"A movie about an actor who becomes a coding instructor"
```

__actor__ might be a great keyword in some datasets, but tons of movie descriptions mention actors! A match on actor isn't very helpful for distinguishing relevant documents from irrelevant ones.

In its basic form, document frequency (DF) measures how many documents in a dataset contain a term. The more documents a term appears in, the higher its DF. __actor__ would have a high DF in a dataset about movies.

Say we have 100 documents in total:
- A common term, bear, appears in 95 documents; IDF ≈ 0.05 ← Low score
- A rare term, cyborg, appears in 2 documents; IDF ≈ 3.52 ← High score
- A universal term, movie, appears in all 100 documents; IDF = 0 ← Zero score

If a search query mentions __movie__, a match on that term means effectively nothing. But if a query mentions __cyborg__, a matching document is far more likely to be relevant.

IDF is calculated as follows:
```text
math.log((total_doc_count + 1) / (term_match_doc_count + 1))
```

The +1 values prevent division by zero when a term doesn't appear in any documents.

### TF-IDF

TF-IDF combines term frequency and inverse document frequency into one relevance score.

1. TF (term frequency): How often a term appears in a document
2. IDF (inverse document frequency): How rare a term is across all documents

The formula is simple:
```text
TF-IDF = TF * IDF
```

- Frequent words get high TF scores.
- Rare words get high IDF scores.
- The best matches have both high TF and high IDF.

Suppose we search a movie dataset for cyborg bear and score the following documents.

Document 1: "The Terminator – A cyborg from the future"
- cyborg: TF = 1, IDF = 3.9 → TF-IDF = 1 × 3.9 = 3.9
- bear: TF = 0, IDF = 0.05 → TF-IDF = 0 × 0.05 = 0
Total score: 3.9

Document 2: "Ted – A talking bear who loves honey and bear friends"
- cyborg: TF = 0, IDF = 3.9 → TF-IDF = 0 × 3.9 = 0
- bear: TF = 2, IDF = 0.05 → TF-IDF = 2 × 0.05 = 0.1
Total score: 0.1

Document 3: "Cyborg Bear – A robotic bear saves the city"
- cyborg: TF = 1, IDF = 3.9 → TF-IDF = 1 × 3.9 = 3.9
- bear: TF = 2, IDF = 0.05 → TF-IDF = 2 × 0.05 = 0.1
Total score: 4.0

Final Rankings:
Document 3 ("Cyborg Bear") - 4.0 - has both terms.
Document 1 ("The Terminator") - 3.9 - has the rare cyborg term.
Document 2 ("Ted") - 0.1 - has only the common bear term.

The movie that's actually about a cyborg bear ranks highest, and cyborg matters more than bear in a dataset where bear is common.

## Keyword Search

### BM25

While TF-IDF is a good start, there's a keyword ranking algorithm called Okapi BM25 that performs even better. BM25 addresses three problems with basic TF-IDF:

1. Better IDF calculation: More stable scoring for rare and common terms
2. Term frequency saturation: Prevents terms from dominating by appearing too often
3. Document length normalization: Accounts for long and short documents

__The IDF Problem:__
In basic TF-IDF, IDF is calculated as log(N / df):
- N = total number of documents in the collection
- df = document frequency (how many documents contain this term)
- log = logarithm function (reduces the impact of very large numbers)

The problems with this formula are:
- Division by zero: When df = 0 (we "solved" this by adding 1 to both the numerator and denominator)
- Unstable rare terms: Very rare terms get extremely high scores
- Zero scores: Terms that appear in every document can bottom out at 0

__BM25 IDF Solution:__
BM25 uses a more stable IDF formula:
```text
IDF = log((N - df + 0.5) / (df + 0.5) + 1)
```
Let's break down the reasoning behind each piece, starting with the core ratio:
```text
(N - df + 0.5) / (df + 0.5)
```

This compares the documents that ___don't contain__ the term against documents that __do contain__ it.
- Numerator (N - df + 0.5): Documents without the term, plus smoothing
- Denominator (df + 0.5): Documents with the term, plus smoothing

The smoothing part of this formula is where we add 0.5 to the numerator and denominator, then add 1 to the division result. This avoids division by 0 and ensures IDF is always positive.

### Term Frequency Saturation

Term frequency saturation prevents a single term from dominating search results just because it appears many times.

In basic TF-IDF, a word that appears 100 times gets 10x more weight than a word that appears 10 times. That can create bad rankings:
Query: "bear hunting"
- Document A: "bear bear bear bear" → 4 matches
- Document B: "bear hunting guide for beginners" → 2 matches

With basic TF, Document A gets a much higher score despite probably being less useful!

BM25 uses diminishing returns – after a certain point, additional occurrences matter less. The formula for this is as follows:
```text
tf_component = (tf * (k1 + 1)) / (tf + k1)
```

k1 is a tunable parameter that controls the diminishing return; a common value is 1.5. Here's how different TF values get saturated:
| Occurrences | Basic TF | BM25 TF (k1 = 1.5) |
| ----------- | -------- | ------------------ |
| 1           | 1        | 1.0                |
| 2           | 2        | 1.4                |
| 5           | 5        | 1.9                |
| 10          | 10       | 2.2                |
| 20          | 20       | 2.3                |

Notice how BM25 grows much slower: the first few occurrences matter the most.

### Document Length Normalization

Document length normalization prevents longer documents from getting an unfair advantage over shorter, more focused ones. Longer documents contain more words, which can artificially boost their scores:
Query: "bear"
- Document A: "Boots is a silly wizard bear"
- Document B: "Ted is a wonderful, amazing, fantastic human who has a stuffed bear that loves honey, salmon, picnics, and hanging out with other bears in the woods. Ted's bear is so nice to hang out with Ted all day long."

Document B has higher term frequencies just because it's longer, not because it's more relevant!

BM25 adjusts term frequency based on document length:
```text
# Length normalization factor
length_norm = 1 - b + b * (doc_length / avg_doc_length)

# Apply to term frequency
tf_component = (tf * (k1 + 1)) / (tf + k1 * length_norm)
```

Core Ratio: doc_length / avg_doc_length
This ratio tells us how this document's length compares to the average document length in the dataset:
| Ratio | Meaning              | Effect    |
| ----- | -------------------- | --------- |
| = 1.0 | Average length       | No change |
| > 1.0 | Longer than average  | Penalized |
| < 1.0 | Shorter than average | Boosted   |

b is a tunable parameter that controls how much document length affects the score.
- If b = 0, length normalization is always 1.
- If b = 1, full normalization is applied.

The key idea:
- Long documents get higher length_norm and are penalized (lower scores).
- Short documents get lower length_norm and are boosted (higher scores).

## Semantic Search

Keyword and metadata search are useful, but they have some serious limits. Have you ever searched "baggins" on Netflix and gotten "The Hobbit"? Keyword search can't do that unless the word "baggins" appears in the title, description, cast, or other searchable metadata.

Semantic search can find results where words have similar meaning, not just similar spelling. It can find relevant documents even when they don't contain your exact search terms.

For Example:

Query: "exciting adventure"
Keyword Search
- Searches for: "exciting" AND "adventure"
- Misses: Movies described as a "thrilling journey"
Semantic Search
- Understands: You want action-packed films
- Finds: Movies with "gripping," "suspenseful," "journey"

When is semantic search better?
- Synonym matching: "Happy movies" → finds "joyful" or "uplifting" films
- Conceptual queries: "Movies about friendship" → finds films exploring character bonds
- Natural language: "What bear movies are good for kids?" → understands family-friendly content

When is keyword search better?
- Exact terms: Medical codes or phrases like "COVID-19"
- Proper nouns: Specific titles like "The Matrix"
- Technical jargon: Programming terms like "dependency injection"

### Embeddings

The tool that powers semantic search is embeddings: numerical representations of text that capture meaning.

Specifically, our embeddings are vectors: a fancy word for a __list of numbers__. You can think of a vector as a point in space, or as a direction and a magnitude from the origin point `(0, 0)`.

Embedding happens when we take a piece of text and convert it into a vector.

The idea is that the __distance__ between vectors represents how similar the meanings of the words are. King and queen are very similar, so their vectors are close together. Human is less similar, so its vector is further away.

`Vector values are often normalized to a smaller floating-point range, such as -1.0 to 1.0, so they're easier to compare.`

### Embedding Models

Training a model to convert text into vectors takes a lot of data and computation. The model takes up a massive amount of text and learns patterns about how words and phrases relate to each other.

For this project's purposes, there isn't much to gain by training our own model from scratch. We use a pre-trained embedding model called `all-MiniLM-L6-v2` because it:
- Runs fast on any computer
- Has a small size (~80 MB, not including standard dependencies)
- Provides good quality for most use cases
- Allows local execution – no internet required after download

