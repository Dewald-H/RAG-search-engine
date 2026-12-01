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

Choosing the right embedding model matters for semantic search performance. Different models excel in different scenarios, and the choice affects speed, quality, and resource requirements.

If you want to do further reading you can go and differentiate between:
- General Purpose Models (Broad semantic understanding across domains)
- Domain-Specific Models (Specialized knowledge like medical, legal, scientific)
- Multilingual Models (Data in multiple languages in the same search system)

### Vector Operations & Vector Math

Vectors are lists of numbers that represent points in space. The interesting part is that semantically similar words have vectors that are close together. That means we need vector math to measure how close two vectors are.

#### Vector Addition

Vector addition is useful for combining concepts. For example: "I want a result that's like this and like that."

With vector addition, we just add the corresponding elements of two vectors together.
```text
[0.5, -0.2,  0.8]
+
[0.1,  0.9, -0.3]
=
[0.6,  0.7,  0.5]
```

"The Great Bear" embeds to [0.5, -0.2, 0.8] (Animation, Adventure, Family). "Back Country" embeds to [0.1, 0.9, -0.3] (Horror, Thriller, Survival). Add them together and we get [0.6, 0.7, 0.5], a mix of those genres: Family, Adventure, and Horror.

#### Vector Subtraction

Vector subtraction is useful for removing concepts. For example: "I want a result that's like this but not that."

```text
[0.5, -0.2,  0.8]
-
[0.1,  0.9, -0.3]
=
[0.4, -1.1,  1.1]
```

"The Great Bear" embeds to [0.5, -0.2, 0.8] (Animation, Adventure, Family). If we subtract "The Revenant," which embeds to [0.1, 0.9, -0.3] (Horror, Thriller, Survival), we get [0.4, -1.1, 1.1], representing Family Adventure but not Horror or Survival.

#### Dimensions

Vectors are lists of numbers that represent coordinates in space... cool. 2D space is easy: "3 units right, 2 units up" is [3, 2]. 3D is also pretty easy; we just add a z coordinate: "3 units right, 2 units up, 1 unit forward" is [3, 2, 1].

The problem is that two or three dimensions isn't nearly enough to represent much semantic meaning. Semantic embeddings often have 300+ dimensions.

```text
Yes, I know there aren't 300 dimensions (that we know of?!) in the physical universe, but in the mathematical world of vectors, we can have as many dimensions as we want. It's still just a list of numbers.
```

Example:
```text
"The Great Bear" → [0.2, -0.8, 0.1, 0.7, -0.3, ...]
"Ted"            → [0.1, -0.9, 0.2, 0.6, -0.2, ...]
"Backcountry"    → [0.8, 0.1, -0.5, 0.2, 0.9, ...]
```

These vectors might have 300+ dimensions, but the key idea is the same: distance in this space represents semantic similarity.

```text
Visualizing 300 dimensions is basically impossible. Geoffrey Hinton, often considered the "Godfather of AI," suggested that the way to visualize 14-dimensional vectors is to visualize a 3D space and say "Fourteen!" to yourself very loudly... and we're dealing with way more than 14 dimensions here.
```

#### Dot Product Similarity

One method for measuring similarity between embeddings is the dot product.

The dot product measures how much two vectors point in the same direction. It's calculated by multiplying corresponding elements and summing the results. Say we want the dot product of these two vectors:
```text
[.8, .5, .5]
[.5, .4, .6]
```

First we multiply each pair of corresponding elements:
```text
.8 × .5 = 0.4
.5 × .4 = 0.2
.5 × .6 = 0.3
```

Then we sum those products:
```text
0.4 + 0.2 + 0.3 = 0.9
```

The final result is 0.9. The more similar the vectors are, the higher the dot product will be. If they point in opposite directions, the dot product will be negative.

#### Cosine Similarity

Dot product has a problem: it's affected by vector magnitude. Vectors have both direction and magnitude (size). Direction is the important part for semantic similarity, but length can affect vector operations. For example,  two vectors in a 2D space ([1,1], [2,2]) can have identical direction but different magnitudes.

In semantic search, we usually don't care about vector magnitude, just direction. Magnitude can represent "confidence" or "strength." For example, say we search for "positive Paddington reviews." We probably want both of these in the results set:
- "Paddington is good" (lower magnitude)
- "Paddington is SO AMAZING" (higher magnitude)

__Cosine similarity__ solves this by measuring the angle between vectors, ignoring their length. For example, the dot product of these two vectors:
```text
[0.6, 0.8] (magnitude = 1.0)
[3.0, 4.0] (magnitude = 5.0)
```
is `5.0`

The vectors point in exactly the same direction (same type of movie), but the dot product is heavily influenced by magnitude. For our purposes, we want to ignore magnitude and focus on direction.

Cosine similarity measures the cosine of the angle between two vectors, meaning it only cares about their direction. This value conventionally ranges from -1.0 to 1.0:
- 1.0: Vectors point in exactly the same direction (perfectly similar)
- 0.0: Vectors are perpendicular (no similarity)
- -1.0: Vectors point in opposite directions (perfectly dissimilar)

The formula is as follows:
```text
cosine_similarity = dot_product(A, B) / (magnitude(A) * magnitude(B))
```

And it works in two steps:
1. __Calculate similarity:__ The dot product measures how much vectors align.
2. __Remove length bias:__ Dividing by magnitudes removes the effect of vector size.

Why Cosine Similarity? Why not some other similarity metric? The answer is that we want to use __the same metric that our embedding model was trained on.__

Embedding models learn to create vectors during training. The training process determines which similarity metric usually works best.

Because our model we use was trained using cosine similarity, we should also use cosine similarity for search in this project.

### Query Embeddings

We need to convert user queries into vectors. That way we can compare the query to the documents. For example, say we have these vectors in our document vector store:
```text
[1,2,3]
[4,5,6]
[7,8,9]
```

Which one is closest to the query "bear"?
... It's impossible to say without first converting "bear" into the same kind of vector. So, "bear" –> [2, 3, 4] (for example).
Now, what's closest to [2, 3, 4]? We can use vector math to find out!

Remember that embedding models handle many preprocessing tasks automatically:
- Case-insensitive: "FUNNY" and "funny" get similar embeddings.
- Punctuation-robust: "movies!" and "movies" are nearly identical.
- Whitespace-tolerant: Extra spaces are handled gracefully.

This means we can use minimal preprocessing for queries – just basic cleaning like stripping whitespace.

__You must use the same embedding model for both documents and queries.__ Different models create incompatible vector spaces. Everything in Magical Vector Land is relative. The word "king" might embed to [0.5, 0.2, 0.1] in one model and [0.6, 0.3, 0.2] in another.

### Locality-Sensitive Hashing

Checking every single vector in our dataset for every query is really slow. Locality Sensitive Hashing (LSH) offers a clever solution: pre-group similar vectors into "buckets" using a special hash function. Then, when we search for similar vectors, we check only those in the same bucket.

LSH is a tradeoff: it speeds up searches but can miss some similar vectors. In ML terms, you get lower __recall__. Use LSH when speed matters more than perfect accuracy.

### Vector Databases

We've implemented semantic search by storing embeddings in Python lists and calculating similarities one by one. This works for small datasets, but what happens when you have millions or billions of documents? Then you use vector databases.

Unlike a relational database like MySQL, which stores structured data in tables, a vector database is designed specifically for storing and searching high-dimensional vectors efficiently. Vector databases offer:
- Fast similarity search: Sub-linear time complexity using indexing
- Persistent storage: Embeddings saved to disk
- Distributed architecture: Handle more data than a single machine can store in RAM
- Concurrent access: Multiple users can search simultaneously

Vector databases also use specialized indexing techniques to speed up similarity searches, such as:
- HNSW: Hierarchical navigable small world
- IVF: Inverted File Flat Vector
- LSH: Locality-sensitive hashing

## Chunking

We've embedded entire movie descriptions as single units. But what happens when the documents we want to search are much longer? This is where chunking becomes essential for effective semantic search.

Short descriptions work just fine:
```text
Ted: John Bennett's childhood wish brings his teddy bear to life.
```

Things get complicated when we have long documents, like a full review:
```text
Ted is a 2012 comedy film that follows John Bennett, played by Mark Wahlberg,
whose childhood wish magically brings his teddy bear Ted to life. The film
explores themes of friendship, growing up, and responsibility as John struggles
to balance his relationship with Ted and his girlfriend Lori.

The movie opens with young John making a wish on a shooting star, and through
some unexplained magic, Ted comes to life. Fast forward 27 years, and John
is now an adult who still lives with his talking teddy bear. The film's humor
comes largely from the contrast between Ted's cute appearance and his crude,
adult behavior.

Seth MacFarlane, creator of Family Guy, both voices Ted and directs the film.
The movie was a commercial success, grossing over $549 million worldwide
against a $50 million budget. A sequel, Ted 2, was released in 2015.
The film's special effects, particularly the CGI used to bring Ted to life,
were praised by critics...
```

If we keep this entire document in a single "chunk," we run into several problems:
- __Semantic dilution:__ The embedding tries to capture every topic at once
- __Token limits:__ Models have a limit to what they can fit in one embedding effectively
- __Poor precision:__ Specific concepts get "averaged out"
- __Irrelevant matches:__ Parts of the document may match queries poorly

Chunking solves these problems by splitting long documents into smaller pieces. For example, maybe we could break up the review document paragraph by paragraph.

Then a question about "Ted movie money" might only match the last paragraph, where the review actually talks about box office performance.

### Fixed-Size Chunking

The simplest chunking approach splits text into fixed-size pieces based on character count, word count, or token count. The advantages of this naïve approach are:
1. __Predictable size:__ All chunks are roughly the same length
2. __Simple implementation:__ Easy to understand and implement
3. __Fast runtime performance:__ Fast chunking with minimal computation
4. __Token control:__ Can ensure chunks fit model limits

### Chunk Overlap

Fixed-size chunking is simple, sure, but it runs the risk of breaking up important context. For example, this document:
```text
In the climactic scene, the bear attack was terrifying. The stunning and innovative special effects led to record-breaking sales.
```

could be chunked like this:
- In the climactic scene, the bear attack was
- terrifying. The stunning and innovative special effects led (What was terrifying? What did special effects lead to?)
- to record-breaking sales. (What had record-breaking sales?)

Chunk overlap solves this by creating chunks that share words to preserve context across boundaries. For example, we could chunk like this instead:
- In the climactic scene, the bear attack was
- bear attack was terrifying. The stunning and innovative special effects (The bear attack was terrifying.)
- special effects led to record-breaking sales (The special effects led to record-breaking sales.)

So how do you know how aggressive your overlap should be? There's no one-size-fits-all answer, so make it configurable and test it on your data! But a good rule of thumb for many use cases is about 20% overlap.

### Semantic Chunking

Word-based chunking with overlap helps preserve context, but it still splits text at arbitrary word boundaries. For example:
- "Ted explores themes of friendship"
- "of friendship and growing up"
- "growing up while John must"
- "John must choose between his"

Notice how "Ted explores themes" gets separated from "of friendship and growing up"? The chunks don't follow the author's intended meaning

__Semantic chunking__ respects natural language structure like sentences and paragraphs. Each chunk contains __complete thoughts__ as the author organized them. Instead of splitting at random words, we split at natural breaks like sentences or paragraphs.

- "Ted is a 2012 comedy film directed by Seth MacFarlane."
- "The story follows John Bennett and his magical teddy bear."
- "The film explores themes of friendship and growing up."

```text
You can still use overlap with semantic chunking. This preserves both meaning and context continuity.
```

### Chunked Semantic Embeddings

Creating Embeddings for the chunks. This is the foundation for a more useful search system: it can find relevant sections inside longer documents.

Creating embeddings for chunks instead of full documents lets us find specific relevant sections within longer texts. That's crucial for RAG systems when documents are too large, too broad, or too noisy to embed as one unit.

```text
This is very similar to the embeddings we created for full documents, but it's a little trickier because we need to map chunks back to their original documents.
```

### Chunked Edge Cases

Chunking seems straightforward until you, implement it on real data. Human writing has seemingly infinite edge cases. The way to get reliable chunks is to create them and manually inspect the results. That's a lot.

Real documents are messy, for example
- __Tables:__ Text gets jumbled when extracted from spreadsheets or PDFs.
- __Multi-page paragraphs:__ A paragraph chunk-splitter can still create massive chunks.
- __Headers/footers:__ The same boilerplate text appears in every chunk.
- __Images:__ Alt text or captions get mixed into unrelated content.

With PDFs, you might run into problems like these:
- __Column layouts:__ Text from different columns gets merged incorrectly.
- __Weird spacing:__ "The  movie    Ted    is    great"
- __Missing line breaks:__ Sentences run together without spaces.
- __Font artifacts:__ Special characters appear as random symbols.

With rich text formats like Markdown and HTML, you might see:
- __Code blocks:__ Programming examples break semantic boundaries.
- __Lists:__ Bullet points that are split across chunks lose context.
- __Quotes:__ Long quotations get separated from their attribution.
- __References:__ Citations appear without the content they reference.

Say we have this movie review:
```text
Movie Review: Ted                    Page 1 of 3

Ted is a 2012 comedy film that follows John Bennett's relationship with his talking teddy bear.

Plot Summary                         Special Effects
The film explores themes of          The CGI work that brought
friendship and responsibility.       Ted to life was groundbreaking.

Rating: 4/5 stars                   © 2023 Movie Reviews Inc.
```

A poor chunking algorithm might produce chunks like these:
- Chunk 1: `"Movie Review: Ted Page 1 of 3 Ted is a"`
- Chunk 2: `"2012 comedy film that follows John Bennett's Plot Summary"`
- Chunk 3: `"The film explores themes of The CGI work that"`

The chunks are completely broken due to PDF layout issues. The best approach to identifying the issues with your data is:
- Manually review chunks from different document types
- Manually review more chunks from different document types
- ...

### ColBERT

Semantic chunking with overlap works well for most situations. But researchers have developed more sophisticated approaches that can be even more effective, although they're much more complex to implement from scratch.

In __ColBERT__, a document is represented by many contextual token embeddings instead of one embedding for the whole document.

Regular chunking creates one embedding for an entire chunk:
- "Ted is a 2012 comedy about John Bennett and his talking teddy bear who must choose between childhood and adult responsibilities"

Whereas ColBERT creates many embeddings per document, with each token contextualized:
- "Ted" (the main character)
- "comedy" (the genre)
- "John" (the human character)
- "responsibilities" (related to growing up)

ColBERT is an example of multi-vector retrieval (MVR), where a document or chunk is represented by multiple vectors, such as one per token, rather than a single vector per chunk.

The tradeoff: ColBERT requires more storage and compute because each document stores many vectors.

### Late Chunking

Late chunking is another advanced chunking technique. Instead of chunking first and embedding each chunk in isolation, it runs the embedding model over the full document (or as much as the model can handle), then creates chunk embeddings based on token embeddings that already saw the broader context.

Each chunk can carry more meaningful context because the model has seen how its words fit into the larger document. "Bear" in a Ted review means a different kind of bear than "bear" in a nature documentary.

Regular chunking handles most real-world applications effectively.

Advanced methods (like ColBERT or late chunking) are worth considering when:
- You need extremely precise search results.
- You have significant compute and storage resources at your disposal ([7 trillion dollars? please?](https://news.ycombinator.com/item?id=39310563)).
- Standard approaches aren't meeting your accuracy requirements.
- You're working with complex, nuanced text where context is critical.

## Hybrid Search

We've built two search systems:
1. Keyword Search
2. Semantic Search

But which is better? Well, it depends on the type of query:
| Query Type  | Example Query     | Keyword Search          | Semantic Search                  | Winner       |
| ----------- | ----------------- | ----------------------- | -------------------------------- | ------------ |
| Exact title | "The Revenant"    | ✓ Perfect match         | ✗ May rank others higher         | **Keyword**  |
| Year        | "2015"            | ✓ Finds all 2015 movies | ✗ Misses without "2015" in text  | **Keyword**  |
| Concept     | "family friendly" | ✗ Needs exact words     | ✓ Finds Paddington, Brother Bear | **Semantic** |
| Theme       | "survival movies" | ✗ Needs "survival" word | ✓ Understands concept            | **Semantic** |

Keyword search results for "bear attack" might be:
1. Backcountry (has "bear" + "attack")
2. (no other results – too specific!)

Semantic search results for "bear attack" might be:
1. The Revenant (understands "mauled by grizzly")
2. Backcountry (bear attack)
3. Grizzly Man (dangerous bear interactions)

Each System Has Blind Spots

Keyword search can't handle:
- Synonyms: "film" vs. "movie"
- Concepts: "uplifting" vs. "feel-good"
- Context: "bank" (river vs. financial)

Semantic search can't handle:
- Exact strings: Model numbers, IDs
- Rare terms: New slang, names
- Precision: "Toy Story 3" vs. "Toy Story"

So if keyword search is better in some cases and semantic search is better in others... which should we use?

The answer is both! It's called Hybrid Search – we run both search methods and then combine their results intelligently.

We expect different search methods to perform better on different types of queries. Here are some of the common ones:
1. Known-Item Searches: The user knows the exact title or name they want. Keyword search is usually best.
    - "The Revenant"
    - "Paddington 2"
    - "Leonardo DiCaprio movies"

2. Topical Searches: The user describes a concept or theme they are interested in. Semantic search is usually best.
    - "survival in wilderness"
    - "family friendly comedies"
    - "psychological thrillers"

3. Exploratory Searches: The user is browsing broadly without a specific item in mind. Either method can be best, depending on specificity.
    - "good movies to watch"
    - "recent releases"
    - "award winners"

### Score Normalization

What if we could choose to use BM25 and semantic search by combining them? That'd be really powerful.

The problem is that we can't directly compare BM25 and semantic scores because they're on different scales:
- BM25: 0–100+
- Cosine: 0–1

To fix this we normalize the scores.

#### Min-Max Normalization

The simplest approach is to scale all scores to the range 0–1 using __min-max normalization__. This rescales the scores based on the minimum and maximum values in the set, with the minimum score becoming 0 and the maximum score becoming 1.

1. Start with the list of scores.
2. Find the minimum and maximum scores.
3. For each score, calculate its normalized value: (score - min_score) / (max_score - min_score)

For example, say we have these scores:
```text
[15.2, 8.7, 6.3, 2.1]
```
- min_score = 2.1
- max_score = 15.2

The formula is then applied as follows:
```text
(15.2 - 2.1) / (15.2 - 2.1) = 1.00
(8.7  - 2.1) / (15.2 - 2.1) = 0.50
(6.3  - 2.1) / (15.2 - 2.1) = 0.32
(2.1  - 2.1) / (15.2 - 2.1) = 0.00
```

And this is the resulting normalized list:
```text
[1.00, 0.50, 0.32, 0.00]
```

If we normalize our BM25 and semantic scores to the same 0–1 range using min-max normalization, we can then combine them effectively.

### Weighted Combination

When The normalized scores are ready, we can combine them using the following formula to create a new weighted hybrid score based on the BM25 (keyword) and semantic scores:
```python
def hybrid_score(bm25_score: float, semantic_score: float, alpha: float = 0.5) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score
```

alpha (or "α") is just a constant that we can use to dynamically control the weighting between the two scores:
```text
α = 1.0: [████████████████████] 100% Keyword
α = 0.7: [██████████████------] 70% Keyword, 30% Semantic
α = 0.5: [██████████----------] 50/50 Split
α = 0.2: [████----------------] 20% Keyword, 80% Semantic
α = 0.0: [--------------------] 100% Semantic
```

We want to choose an alpha that seems to work well for the query type. For example:
| Query Type  | Example         | Chosen Alpha | Reason                      |
| ----------- | --------------- | ------------ | --------------------------- |
| Exact match | "The Revenant"  | 0.8          | Title search needs keywords |
| Conceptual  | "family movies" | 0.2          | Meaning matters more        |
| Mixed       | "2015 comedies" | 0.5          | Both year AND concept       |

This is why it's so important to tune your search system's constants based on the types of data and queries you're working with in your application! It's not a one-size-fits-all solution, but building configurability into your system allows you to adjust it as needed.

### Reciprocal Rank Fusion

Score normalization can be messy. Min-max normalization doesn't work well with major outliers, or if the data you're combining has different kinds of distributions.

__Reciprocal Rank Fusion (RRF)__ skips scores entirely.
```python
def rrf_score(rank: int, k: int = 60) -> float:
    return 1 / (k + rank)
```

It uses rankings instead of scores. A ranking is just a position in a list, so instead of:
- Document A = 15.2
- Document B = 8.7
- Document C = 6.3

We use numbered ranks:
- Document A = 1st
- Document B = 2nd
- Document C = 3rd

Example Result Set:

Say we run a query through keyword and semantic search, and get these score-based results:
BM25:
- Brother Bear (15.2)
- Jungle Book (8.7)
- Paddington (6.3)
Semantic:
- Paddington (0.8)
- Brother Bear (0.7)
- We Bare Bears (0.6)

We can use the rrf_score function to convert these into rrf rankings:
BM25:
- Brother Bear – 1 / (60 + 1) = 0.0164
- Jungle Book – 1 / (60 + 2) = 0.0161
- Paddington – 1 / (60 + 3) = 0.0159
Semantic:
- Paddington – 1 / (60 + 1) = 0.0164
- Brother Bear – 1 / (60 + 2) = 0.0161
- We Bare Bears – 1 / (60 + 3) = 0.0159

To create a hybrid ranking, we can just sum the RRF scores for each document across both result sets:
- Brother Bear: 0.0164 + 0.0161 = 0.0325
- Paddington: 0.0164 + 0.0159 = 0.0323
- Jungle Book: 0.0161
- We Bare Bears: 0.0159

The k parameter (a constant) controls how much more weight we give to higher-ranked results vs. lower-ranked ones.
- Lower __k__ values like __20__: Gives more weight to top-ranked results, creating a steep drop-off in scores.
- Higher __k__ values like __100__: Creates a more gradual decline, giving lower-ranked results more influence.

```text
A good "default" value for k is around 60; this tends to work well across many datasets and queries.
```

## LLMs

Search has a problem and that is that users aren't expert query-crafters.
- "funny british bear" → Paddington
- "that bear movie with the guy from titanic" → The Revenant

Large Language Models (LLMs) can help bridge this gap. LLMs are super useful in search – they can be used before or after the actual search takes place. We focus on using LLMs before the search to help improve the query itself.

1. User enters a query.
2. LLM processes the query:
    - Fixes typos
    - Expands meaning
    - Breaks apart complex queries
    - Adds missing context
3. Search is performed with the improved query.
4. Results are returned.

### OpenRouter API

For our purposes, we don't need to be super specific about which LLM we use. Any decent, modern model should work. What we want is:
- An API that we can easily call from Python code
- A model of sufficient quality for search query enhancement, with a generous enough free tier

We use OpenRouter, a single gateway that exposes hundreds of models behind an __OpenAI-compatible API__. That means we can use the official openai Python SDK to talk to it, a skill that transfers to nearly every other provider.

### Spell Correction

Typos can kill search results. "Padington" ranks extremely low in keyword search, even though the user clearly wanted "Paddington."

We fix the user's spelling for them with AI before we run the search.

"Old-school" spell-checkers are often based on dictionaries and simple if/then rules. They can catch common typos, but they have a big limitation: they lack context awareness. For example, the word "read" is a typo in this sentence:
```text
That's a bright read carpet.
```
But it's correct in this one:
```text
I love to read books.
```
Luckily, a decent LLM will catch these kinds of errors.

### Query Rewriting

Users often describe what they want in messy, informal ways. We transform their intent into better search queries. For example, users might type:
- "that bear movie where leo gets attacked"
- "movie about bear in london with marmalade"
- "scary movie with bear from few years ago"

But what search engines need to perform well are specific, concise queries. For example:
- "The Revenant Leonardo DiCaprio bear attack"
- "Paddington London marmalade"
- "bear horror movie 2015-2020"

LLMs have approximate knowledge of many things... so the better models are pretty good at transforming vague user input into more specific, searchable terms.

### Query Expansion

Sometimes users are too specific. They search for "grizzly" and miss other movies about other kinds of bears.

Query expansion adds related terms to the query to catch even more relevant results.

Types of Expansion:
1. Synonyms
    - "funny" → "comedy humorous amusing"
2. Broaden
    - "grizzly" → "grizzly bear animal"
3. Related
    - "family" → "family kids children animated"

## Re-Ranking

Our search might find 100 movies, but users only look at the __top 5__. We need those 5 to be really good.

Vector Search Isn't Enough:

Vector search is like using a book's summary to answer questions about it. A summary is sometimes good enough to answer basic questions, and admittedly, it's fast and easy to use. If the summary doesn't have the answer, sometimes it's at least good enough to let you know if the full book might have it. But summaries miss details, nuance, and context that only the full text can provide.

The solution is Two-Stage search:
1. __Stage 1:__ Fast BM25/cosine similarity search finds the top ~25 documents
2. __Stage 2:__ Slow re-ranking finds the best 5 from those ~25 candidates

Re-ranking works because it considers the __query and full documents together__ to determine relevance. Unlike vector search (which pre-computes document embeddings) and BM25 (keyword matching), re-ranking waits until it has both the user's query and the full documents to do its work.

It's accurate, but it's __much slower__ – we can't pre-cache anything. So, we eliminate the majority of documents quickly with vector/keyword search, then do expensive re-ranking only on the most promising candidates.

### LLMs For Re-Ranking

The massive training data a good LLM goes through will typically understand some nuance that traditional scoring misses:
- "family-friendly" → knows "Paddington" is more relevant than "The Revenant"
- "like Paddington" → understands tone and style
- "not too scary" → can judge content appropriateness

LLMs are slow and expensive to run on large data sets, but their built-in knowledge, reasoning, and short-term memory make them great for working with a small set of full documents.

### LLM Batch Re-Ranking

Using LLMs for re-ranking individual search results is fairly straightforward. LLM batch re-ranking scores all the candidate documents for a query in a single LLM call.

When you have many documents to process, calling the LLM individually for each one can be slow and expensive. We're re-processing the system prompt and query with each call, and adding latency for each individual request.

Even if we ignore speed and cost, the quality of the results can suffer when we re-rank documents individually because it's scoring each independently on an arbitrary scale. By giving it all the documents, we can ask it to simply rank them, which means they'll always be compared against each other in the same context.

### Cross-Encoder Re-Ranking

A second approach to re-ranking is to use a cross-encoder. Our semantic search embeddings were created with a bi-encoder, which embeds queries and documents separately so that we can use cosine similarity to get a relevance score.

A cross-encoder does the same thing, but embeds the query and document as a single input to produce a relevance score directly. The output is the score – no need to compute cosine similarity.

Cross-encoders see the full context of how the query and document interact, so they can catch subtle relationships that bi-encoders miss.

Re-Ranking Speed:

One big advantage of cross-encoders is that they are much faster and cheaper than LLMs, as they do not require the same level of computational resources. Instead of using a tool with all the capabilities of an LLM, this type of re-ranker can only do one thing: take in a query and document pair and output a relevance score.

In other words, it's a regression model.

Fine-Tuning Cross-Encoders:

The second major advantage of cross-encoders is that they can be fine-tuned on your specific domain relatively easily. You can train them on your own query-document pairs to learn the exact relevance patterns for your use case, and they are cheaper and faster than LLMs.

A fast way to get up and running with a re-ranker is to use the `Cohere API` or one of its competitors. Typically these APIs use cross-encoders.

## Evaluation

### Manual Evaluation

You can't improve a search system if you don't know how it's performing. Metrics are great, but:
- Evaluation criteria are always imperfect.
- LLMs often cause unexpected results.
- You need to develop intuition about the kinds of ways your search can fail.

So manually testing your search is actually really important as a first step. I run test queries and ask myself the following questions about the results:
- What's here that shouldn't be?
- What's not here that should be?
- Would I click on these results?

That's a great starting point, but go even deeper and really think critically about the results. There are many "technically correct" results that are still not ideal. The correct search results depends on what you're looking for – there is no universal truth. Here's some scenarios to consider:
- If a user searched for "Gods Among Men," would "Thor" or "Mortal Kombat" be more likely to appeal to the average user?
- If a user searched for "Dinosaur," and the top 10 results were "The Land Before Time" 1–10, with "Jurassic Park" at #11, would that be a good result (even though it makes sense technically)?

And consider some additional factors:
- Did the result give you enough information to know whether the movies are relevant?
- Would it be better to return fewer results because the last few usually aren't relevant?
- Would it be better to return more results because there are more highly relevant options that just missed the cutoff?

### Golden Dataset

It's important to have actual criteria for evaluating our search system – we want some kind of numerical score that we can work to improve over time.

And the foundation of any good evaluation is __curated test data__; we'll call it a "__golden dataset__." It should contain:
- __Queries:__ Real user questions
- __Relevant documents:__ Known correct answers

A single "golden dataset" is useful because it offers:
- Consistent evaluation across experiments
- Automated testing of search improvements
- Baseline comparison between different methods

You will probably need a domain expert!
- If you're building a movie database, you might need a movie critic or film studies expert.
- If you're building a legal case-study search engine, you need a lawyer or legal expert.
- If you're building a medical search engine, you need a doctor or medical professional.

The point is you need someone who knows the data well enough to curate a set of "correct" matches for a set of plausible queries.

### Precision Metrics

Okay, so your search system can return 100 movies about "bears," but how many are actually relevant?

That's what precision measures. It's a simple formula:
```text
precision = relevant_retrieved / total_retrieved
```

If you return 10 movies but only 7 are relevant, your precision is:
```text
7/10 = 0.7 = 70%
```

Higher precision = less junk in the results.

"Precision@K" or "P@K" is a common metric that measures precision for the top K results returned by a search system. Users only look at the top __K__ results, so we just focus on those.

### Recall Metrics

__Precision asks:__ "How much of what you found is relevant?"
__Recall asks:__ "How much of what's relevant did you find?"

Recall measures completeness. It tells you what percentage of all relevant documents you actually retrieved.
```text
recall = relevant_retrieved / total_relevant
```

Imagine searching for "family friendly bear movies":
- Your database contains 8 family-friendly bear movies in total
- Your search returns only 5 movies
- 4 of those 5 are actually family-friendly bear movies

Recall = 4 relevant retrieved / 8 total relevant = 50%

You found half of the relevant movies, but missed the other half!

Why Should We Care About Recall?
1. __Thoroughness:__ Users expect to find what exists. Missing relevant content creates poor user experience.
2. __Pipeline performance:__ In multi-stage systems, low recall in early stages is fatal. Your expensive re-ranker can't fix what was never retrieved.
3. __Critical applications:__ Medical research, legal discovery, and safety systems need high recall – missing important information has consequences.

The tradeoff:
Higher recall often means lower precision. Retrieving more documents increases the chance of including irrelevant ones.
The key is finding the right balance for your use case. This is as much of a product question as it is a technical one.

### F1 Score

Precision and recall often pull in opposite directions. So, how do you optimize for both simultaneously?

The answer is F1 score – a single metric that balances precision and recall when both are equally important.

F1 score is the harmonic mean of precision and recall. It gives you one number that represents the overall performance of your search system.
```text
f1 = 2 * (precision * recall) / (precision + recall)
```

The "harmonic" mean is often better than a "regular" mean (average) because it punishes extreme disparities more:
| Precision | Recall | Mean | F1 Score |
| --------- | ------ | ---- | -------- |
| 100%      | 100%   | 100% | 100%     |
| 50%       | 50%    | 50%  | 50%      |
| 90%       | 30%    | 60%  | 45%      |
| 75%       | 25%    | 50%  | 37.5%    |
| 100%      | 0%     | 50%  | 0%       |

F1 encourages you to improve both metrics! A system that's great at precision but terrible at recall gets a lower F1 score. F1 is perfect when:
- Precision and recall are equally important
- You want a single metric to optimize
- You're comparing different systems

However, if one metric matters more than the other, consider weighted F-scores or just focus on the more important metric directly.

### LLM Evaluation

Manual evaluation is slow. Automated metrics miss nuance.

Can an LLM "manually" judge search quality... automatically? For example, can we use a prompt like this?

```text
prompt = f"""Rate how relevant each result is to this query:

Query: "{query}"
Results: {format_results(results)}

Rate each 0-3 where:
- 3: Highly relevant
- 2: Relevant
- 1: Marginally relevant
- 0: Not relevant"""
```

It turns out, the LLM can produce reasonable scores, but what's even more helpful is that building this kind of system forces you to define what "good" means.

To create an LLM judge, you must:
- Define clear evaluation criteria
- Specify what makes a result relevant
- Articulate your quality standards

This clarity improves your entire evaluation system, even if you end up not using the LLM.

An LLM as a judge is not going to be as good as a human expert, so why use one?
- __Speed and scale:__ You can evaluate much larger datasets faster. This means for critical tasks, you can use an LLM as a judge in production to catch possible bad answers before they're provided to the user.
- __Cost:__ While human experts are better and necessary, they can't look at every single result. LLMs can be helpful in finding problematic areas so that the human experts know where to focus.
- __Development:__ It would be hard to develop a search system if you had to ask an expert if each change helped. In many domains, such as legal or medical, a carefully created LLM judge may be more accurate than a software engineer.

## Augmented Generation

Retrieval-Augmented Generation (RAG) combines search with LLM generation. Instead of asking an LLM to generate answers from its training data alone, we:
1. __Retrieve__ relevant documents using search
2. __Augment__ the LLM's context with those documents
3. __Generate__ responses based on the retrieved information

This gives us (in principle) the best of both worlds:
- __Accurate__ information from our search
- __Natural__ language responses from LLMs

The RAG Pipeline:

1. The user enters a query.
2. The search system retrieves relevant documents.
3. The LLM processes the query and retrieved documents.
    - Summarizes information
    - Answers questions
4. The generated response is returned to the user.

### LLM Summarization

Oftentimes agmented generation generates summaries of the results. (You've probably seen this with Google's "AI overview" at the top of search results!)

What makes a good summary depends on your users' needs. For example, a movie summary for a parent looking for family content should ideally emphasize themes and age-appropriateness, while a summary of the same movie for a film critic should focus on artistic merit and technical achievements. In other words who your target user is will influence what a good summary looks like.


A single document tells one version of a story. Multiple documents can give more points of view.

When users search, they get many results:
- Some documents have parts of the needed information.
- Some documents have wrong or conflicting information.
- Documents have different (sometimes biased) perspectives on the information.

LLMs usually do a good job of synthesizing all this into one coherent answer. For example:

Query: `"bear movies for kids"`

Search Results:
1. Paddington – Polite bear, marmalade, family-friendly
2. Brother Bear – Animated Disney, transformation story
3. The Jungle Book – Baloo the bear, musical numbers
4. We Bare Bears – TV series, modern setting

Summary:
```text
"For family-friendly bear movies, Paddington offers a polite British bear perfect for young children, while Disney's Brother Bear provides beautiful animation with meaningful life lessons. The Jungle Book features the lovable Baloo with catchy songs, and We Bare Bears brings bears into a modern cartoon series format. All are rated G or PG with positive messages."
```

### Conflict Resolution in Summaries

Documents often disagree – especially if the types of documents you're searching through are user-generated.

Think about movie reviews for example. Not all reviews of the same movie are going to agree on all points, and you want your LLM summary to give a balanced view of the resulting documents.

Factual conflicts:
- Doc 1: "Released in 2014"
- Doc 2: "Released in 2015"

Opinion conflicts:
- Doc 1: "Masterpiece of cinema"
- Doc 2: "Overrated and boring"

Emphasis conflicts:
- Doc 1: "Focuses on action scenes"
- Doc 2: "Focuses on emotional journey"

One way to get better performance surrounding conflicts is to build an entire LLM-step into your pipeline that simply identifies any conflicts in the results before attempting to summarize them.

This project does not do that a curated dataset of movies was used, not user-generated reviews; but it's still an important concept to understand.

### Adding Citations

A summary without sources is just __claims without evidence__. Lack of citations is one of the primary reasons users don't trust AI-generated content.

We add citations to our summary so users can verify and explore further. Citations matter for:
- __Trust:__ Users can verify claims
- __Exploration:__ Jump to full sources
- __Attribution:__ Credit original content
- __Legal:__ Avoid plagiarism issues

The simplest approach is to have the LLM keep track of all the sources during summarization, in other words, just asking the model to include sources in its output:
```text
Write a summary that answers the query.
Cite the sources I've given you using the format 1, 2, etc. when referencing them.
```

Expected LLM output is now:
```text
"The most intense bear attacks occur in The Revenant [1] where Hugh Glass is
mauled by a grizzly, and Backcountry [3] which depicts a true story of a camping
trip gone wrong."
```

### Question Answering

The most common use case for RAG is __question answering__, which is only slightly different from summarization.

Users ask questions, and we generate direct answers from the retrieved documents. Remember, traditional search returns __documents__. Users are then expected to poke through those documents to find answers on their own.

Question answering simplifies the whole process by just returning the answer.

User query: "What year was The Revenant released?"
-  Search: List of movie documents...
- RAG (question answering): "2015"

Different questions need different approaches:
- Factual: "When was The Revenant released?" → Direct answer
- Analytical: "Which bear movies are most intense?" → Comparison required
- Opinion: "What's the best bear movie?" → Subjective reasoning

As such, you should write your system prompt so that the LLM has a sense of how to answer each type of question and you could even include examples of good responses to the different types of questions.

## Agentic

### Recursive RAG

Think about how you search for your car keys. You check the kitchen – darn, not there.

You ask your someone if they've seen them, and they mention you drove yesterday. That gives you a clue! You use that information to check near the front door or in your jacket pocket.

This is an example of recursive search – using what you found (or didn't find) to guide your next search.

Imagine someone asks: "What's the budget of the highest-grossing bear movie?"

Your first search finds: "The Jungle Book made $966 million at the box office!"

Great! But wait... they asked for the budget, not the revenue.

A simple one-shot prompt might give up here. Recursive RAG says: "Hmm, I found the movie but not the budget. Now let me search specifically for 'Jungle Book production budget.'"

Which is exactly how a human would approach the task!

### Agentic Search

An "agent" is just tool calls in a for loop.

Recursive RAG is like a simple AI agent, and we can make it more "agentic" by giving it more tools to use in its loop. We could even break up our step-by-step RAG pipeline into a set of tools, and allow the LLM to "run" the pipeline in the order it thinks is best for a given query.

```python
while not done:
    # Choose tool based on what we learned
    tool = pick_next_tool(previous_results)
    # Search with that tool
    results = tool.search(query)
    # Update our knowledge
    previous_results.append(results)
```

The magic is in pick_next_tool() – it looks at what we found and decides what to do next. Imagine we had these tools:
- __Keyword search:__ Finds movies by keywords
- __Semantic search:__ Finds movies by meaning, even when the words don't match
- __Regex search:__ Finds movies by matching text patterns like "bear attack" or "wilderness survival"
- __Genre search:__ Filters movies by specific genres like horror, adventure, or drama
- __Actor search:__ Finds movies starring specific actors like Leonardo DiCaprio or Hugh Jackman

For example, say we ask our RAG agent:
```text
"Find scary bear movies that were in a forest"
```
1. It picks the genre search tool first to narrow down to horror/thriller movies.
2. Then it uses regex search to find bear-related titles.
3. It uses another regex search to find movies that also mention "forest."
4. It uses semantic search to find movies about related terms like "wilderness" or "survival."
5. Finally, it uses all the results to generate a summary with citations.

Each tool choice is influenced by the previous results, and is chosen for the specific query and results, rather than having the order preprogrammed in advance. That's how a human using a search engine would do it, after all!

One final note: adding a real-time LLM to search does make it a lot slower, and agentic loops? Even more so. Only use this approach when you really need that extra bit of intelligence and flexibility

This project, however, does not implement agentic RAG.

## Multimodal

### Multimodal Search

Search has a problem: users don't always ask with text. Instead of typing, "What should I do if my leg is turning purple?" they want to ask, "What should I do?" and upload a photo of their purple leg.

Some LLMs are multimodal: they can understand both text and images, which opens up new search possibilities. One way to handle non-text input in RAG is __multimodal query rewriting__. It's as easy as it sounds: we ask the LLM to do the rewrite.

```text
Analyze this image and rewrite the text query for better search results.

Image: Uploaded image

Text Query: "{text_query}"

Instructions:
- Describe what you see in the image
- Combine visual and textual information
- Generate searchable keywords
- Focus on movie-specific details (actors, scenes, style)
```

### Multimodal Embeddings

Ok, so query rewriting works, but it's not really multimodal search. We're summarizing an image into text, and as they say, "a picture is worth a thousand words"... so it's lossy compression.

If we want true multimodal semantic search, we need to map both modalities into the __same vector space__. Images and text are fundamentally different:
- Images: Pixels, colors, shapes, spatial relationships
- Text: Words, syntax, semantics, sequential patterns

But we want them to represent semantic meaning in the same space.

Multimodal models learn this mapping through __contrastive learning__:
1. __Paired data:__ Images with their descriptions
    - A photo of a bear → "A brown bear in the forest"
    - Movie poster → "The Revenant movie poster"
2. __Training objective:__ Make matching pairs close, and non-matching pairs far apart
    - Bear image + "bear" text = high similarity
    - Bear image + "car" text = low similarity
3. __Shared space:__ Both images and text get encoded into the same vector dimensions

In this process, images and text are encoded separately and turned into embeddings by different encoder models: one that takes tokenized text as input, and one that takes pixel values.

The encoders are trained together so matching image/text pairs have embeddings that are as similar as possible, and non-matching pairs are as dissimilar as possible. If the encoders weren't trained together, their embeddings wouldn't line up in the same useful space.

That's what contrastive learning does: it trains models by comparing outputs against each other, rather than by predicting labels directly.

The Result:
After training, both modalities live in the same space:
- Image of a bear → `[0.8, -0.2, 0.5, ...]`
- Text "bear" → `[0.7, -0.1, 0.6, ...]`
- Text "car" → `[-0.3, 0.9, -0.4, ...]`

The bear image and "bear" text are __semantically similar__ despite being different data types.

This project does not train a model from scratch, but it's important to understand how this stuff works under the hood as you build search systems that use it!

### Image Embeddings

#### CLIP

One family of models that's well suited to connecting images and text is CLIP (Contrastive Language-Image Pretraining). OpenAI trained CLIP on a huge dataset of image-caption pairs collected from the internet.

The result is a model that can retrieve images from text queries, or retrieve text from image queries. Embeddings for both data types are created in the same vector space.

There are also versions of the model that can be run locally, offering privacy, convenience, and other advantages.

#### Local Model Limitations

Local models are a great way to experiment, learn, and develop, but they come with size and capability constraints.

For reference, large frontier LLMs can require hundreds of GB of memory to run. Most laptops can't handle something that large, but public APIs for the major LLMs are widely accessible. We use OpenRouter's free model router for hosted LLM calls.

Multimodal embedding models have the same tradeoff between local deployment and model capabilities – except public APIs are less widespread.

## Conclusion

This project brought together keyword, semantic, hybrid, and multimodal search with LLM-powered generation and evaluation. Thanks to [Boot.dev](https://www.boot.dev/) for the course and the hands-on journey through building a RAG search engine.