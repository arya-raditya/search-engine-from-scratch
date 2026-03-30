# Search Engine from Scratch

*A search engine built from the ground up in pure Python — no search engine libraries. This project is part of my Information Retrieval (Temu Balik Informasi) course at Universitas Indonesia.*

## Overview

The goal of this project is to implement the core components of a search engine from scratch: document indexing, postings compression, text preprocessing, ranked retrieval, and evaluation. The system is built on top of an inverted index with support for multiple indexing strategies, ranking models, and compression schemes.

## Installation

```bash
pip install tqdm nltk
python -c "import nltk; nltk.download('stopwords')"
```

## How to Run

**Step 1 — Build the index** (required before anything else):
```bash
python bsbi.py
```

Or alternatively using SPIMI:
```bash
python spimi.py
```

**Step 2 — Try some queries:**
```bash
python search.py
```

**Step 3 — Evaluate retrieval quality:**
```bash
python evaluation.py
```

**Optional — test compression codecs:**
```bash
python compression.py
```

## Features

### Indexing
Two indexing strategies are available, both producing an identical on-disk index format:

- **BSBI (Blocked Sort-Based Indexing)** — processes the collection in fixed blocks, sorts (termID, docID) pairs globally per block, then merges all blocks into a single inverted index.
- **SPIMI (Single-Pass In-Memory Indexing)** — builds the posting dictionary in-memory directly without global sorting. Flushes to disk when a configurable memory limit is reached, then merges all partial indices.

### Text Preprocessing
Before indexing and at query time, all tokens go through:
1. **Lowercasing**
2. **Stopword removal** — using NLTK's English stopword list
3. **Stemming** — using the Porter Stemmer

Applying preprocessing improved retrieval quality noticeably (MAP BM25: 0.513 → 0.586).

### Compression
The inverted index supports two compression schemes, both using gap encoding on doc IDs:

- **Variable-Byte Encoding (VBE)** — byte-level compression. Each integer is encoded using 7 bits per byte, with the most significant bit used as a continuation flag.
- **Elias-Gamma Encoding** — bit-level compression. Each positive integer `n` is encoded as `⌊log₂(n)⌋` zero bits, a `1` separator, then the binary suffix of `n`. More space-efficient than VBE for small integers.

### Retrieval
- **TF-IDF** — `score(t, D) = log(N/df(t)) × (1 + log tf(t,D))`
- **BM25** — `score(t, D) = IDF(t) × tf(t,D)×(k1+1) / (tf(t,D) + k1×(1−b + b×|D|/avgdl))` with `k1=1.2`, `b=0.75`. Average document length is precomputed at indexing time.
- **WAND Top-K** — efficient BM25 Top-K retrieval using per-term upper bounds to skip non-competitive documents, avoiding full scoring of the entire collection.

### Evaluation
The evaluation pipeline runs 30 queries against ground-truth relevance judgments and compares TF-IDF vs BM25:

```
=======================================================
Metric                        TF-IDF            BM25
=======================================================
RBP (p=0.8)                   0.6457          0.6582
NDCG@10                       0.6774          0.6783
NDCG@1000                     0.8319          0.8437
MAP                           0.5633          0.5859
=======================================================
```

Supported metrics: **RBP**, **DCG**, **NDCG**, **AP/MAP**.
