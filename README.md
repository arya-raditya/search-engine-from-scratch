# Search Engine from Scratch

*A search engine built from the ground up in pure Python, no search engine libraries. This project is part of my Information Retrieval (Temu Balik Informasi) course at Universitas Indonesia.*

## Overview

The goal of this project is to implement the core components of a search engine from scratch: document indexing, postings compression, ranked retrieval, and evaluation. The system is built on top of an inverted index with support for multiple ranking models and compression schemes.

## Installation

```bash
pip install tqdm
```

## How to Run

**Step 1 — Build the index** (required before anything else):
```bash
python bsbi.py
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
Documents are indexed using **BSBI (Blocked Sort-Based Indexing)**. The index stores both postings lists and per-term frequencies, enabling TF-based ranking.

### Compression
The inverted index supports two compression schemes, both using gap encoding on doc IDs:

- **Variable-Byte Encoding (VBE)** — byte-level compression. Each integer is encoded using 7 bits per byte, with the most significant bit used as a continuation flag.
- **Elias-Gamma Encoding** — bit-level compression. Each positive integer `n` is encoded as `⌊log₂(n)⌋` zero bits, a `1` separator, then the binary suffix of `n`. More space-efficient than VBE for small integers.

### Retrieval
- **TF-IDF** — `score(t, D) = log(N/df(t)) × (1 + log tf(t,D))`
- **BM25** — `score(t, D) = IDF(t) × tf(t,D)×(k1+1) / (tf(t,D) + k1×(1−b + b×|D|/avgdl))` with `k1=1.2`, `b=0.75`. Average document length is precomputed at indexing time.

### WAND Top-K Retrieval
BM25 retrieval is also available with **WAND (Weak AND)**: an algorithm that skips non-competitive documents using per-term upper bounds, avoiding full scoring of the entire collection.

### Evaluation
The evaluation pipeline runs 30 queries against ground-truth relevance judgments and compares TF-IDF vs BM25:

```
=======================================================
Metric                        TF-IDF            BM25
=======================================================
RBP (p=0.8)                   0.5980          0.6285
NDCG@10                       0.6295          0.6546
NDCG@1000                     0.7925          0.8038
MAP                           0.4948          0.5130
=======================================================
```

Supported metrics: **RBP**, **DCG**, **NDCG**, **AP/MAP**.
