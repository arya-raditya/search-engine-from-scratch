import os
import pickle
import contextlib
import heapq
import math

from index import InvertedIndexReader, InvertedIndexWriter
from util import IdMap, sorted_merge_posts_and_tfs
from compression import VBEPostings
from tqdm import tqdm
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords


class SPIMIIndex:
    """
    Single-Pass In-Memory Indexing (SPIMI).

    Unlike BSBI, SPIMI does not sort (termID, docID) pairs globally.
    Instead, it processes tokens one at a time and builds an in-memory
    dictionary directly. When the dictionary exceeds a memory threshold,
    it is sorted and flushed to disk as a partial index. All partial
    indices are then merged into a single final index.

    The on-disk index format is identical to BSBIIndex, so all retrieval
    methods (TF-IDF, BM25, WAND) work without modification.

    Attributes
    ----------
    term_id_map : IdMap
    doc_id_map  : IdMap
    data_dir    : str
    output_dir  : str
    postings_encoding : class
    index_name  : str
    block_size_limit : int
        Maximum number of (term, doc) postings held in memory before a flush.
    """

    def __init__(self, data_dir, output_dir, postings_encoding,
                 index_name="main_index", block_size_limit=200_000):
        self.term_id_map  = IdMap()
        self.doc_id_map   = IdMap()
        self.data_dir     = data_dir
        self.output_dir   = output_dir
        self.index_name   = index_name
        self.postings_encoding = postings_encoding
        self.block_size_limit  = block_size_limit

        self.stemmer    = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))

        self.intermediate_indices = []

        os.makedirs(output_dir, exist_ok=True)

    def preprocess(self, token):
        """Lowercase, remove stopwords, stem. Returns None if token is discarded."""
        token = token.lower()
        if token in self.stop_words:
            return None
        return self.stemmer.stem(token)

    def save(self):
        """Persist term_id_map and doc_id_map to disk."""
        with open(os.path.join(self.output_dir, 'terms.dict'), 'wb') as f:
            pickle.dump(self.term_id_map, f)
        with open(os.path.join(self.output_dir, 'docs.dict'), 'wb') as f:
            pickle.dump(self.doc_id_map, f)

    def load(self):
        """Load term_id_map and doc_id_map from disk."""
        with open(os.path.join(self.output_dir, 'terms.dict'), 'rb') as f:
            self.term_id_map = pickle.load(f)
        with open(os.path.join(self.output_dir, 'docs.dict'), 'rb') as f:
            self.doc_id_map = pickle.load(f)

    def _flush(self, in_memory_dict, index_id):
        """
        Sort the in-memory dictionary by termID and write it to a partial index.

        Parameters
        ----------
        in_memory_dict : dict  {termID: {docID: tf}}
        index_id       : str   name for the partial index file
        """
        self.intermediate_indices.append(index_id)
        with InvertedIndexWriter(index_id, self.postings_encoding,
                                 directory=self.output_dir) as index:
            for term_id in sorted(in_memory_dict.keys()):
                doc_tf = in_memory_dict[term_id]
                sorted_docs = sorted(doc_tf.keys())
                tf_list = [doc_tf[d] for d in sorted_docs]
                index.append(term_id, sorted_docs, tf_list)

    def merge(self, indices, merged_index):
        """External merge sort over all partial indices (same as BSBIIndex)."""
        merged_iter = heapq.merge(*indices, key=lambda x: x[0])
        curr, postings, tf_list = next(merged_iter)
        for t, postings_, tf_list_ in merged_iter:
            if t == curr:
                zip_p_tf = sorted_merge_posts_and_tfs(
                    list(zip(postings, tf_list)),
                    list(zip(postings_, tf_list_)))
                postings = [d for (d, _) in zip_p_tf]
                tf_list  = [tf for (_, tf) in zip_p_tf]
            else:
                merged_index.append(curr, postings, tf_list)
                curr, postings, tf_list = t, postings_, tf_list_
        merged_index.append(curr, postings, tf_list)

    def index(self):
        """
        SPIMI indexing pipeline.

        Iterates over every document in the collection, builds an in-memory
        posting dictionary, and flushes it to disk whenever the number of
        postings exceeds block_size_limit. Finally merges all partial indices.
        """
        in_memory_dict = {}  # {termID: {docID: tf}}
        postings_count = 0
        flush_id = 0

        all_docs = []
        for block_dir in sorted(next(os.walk(self.data_dir))[1]):
            block_path = os.path.join('.', self.data_dir, block_dir)
            for filename in next(os.walk(block_path))[2]:
                all_docs.append(os.path.join(block_path, filename))

        for docname in tqdm(all_docs):
            doc_id = self.doc_id_map[docname]
            with open(docname, 'r', encoding='utf8', errors='surrogateescape') as f:
                for token in f.read().split():
                    processed = self.preprocess(token)
                    if processed is None:
                        continue
                    term_id = self.term_id_map[processed]

                    if term_id not in in_memory_dict:
                        in_memory_dict[term_id] = {}
                    if doc_id not in in_memory_dict[term_id]:
                        in_memory_dict[term_id][doc_id] = 0
                    in_memory_dict[term_id][doc_id] += 1
                    postings_count += 1

                    # Flush when memory limit is reached
                    if postings_count >= self.block_size_limit:
                        self._flush(in_memory_dict, f'spimi_partial_{flush_id}')
                        in_memory_dict = {}
                        postings_count = 0
                        flush_id += 1

        # Flush any remaining postings
        if in_memory_dict:
            self._flush(in_memory_dict, f'spimi_partial_{flush_id}')

        self.save()

        # Merge all partial indices into one final index
        with InvertedIndexWriter(self.index_name, self.postings_encoding,
                                 directory=self.output_dir) as merged_index:
            with contextlib.ExitStack() as stack:
                indices = [
                    stack.enter_context(
                        InvertedIndexReader(idx_id, self.postings_encoding,
                                           directory=self.output_dir))
                    for idx_id in self.intermediate_indices
                ]
                self.merge(indices, merged_index)

            # Precompute avgdl and per-term WAND upper bounds
            N = len(merged_index.doc_length)
            if N > 0:
                merged_index.avg_doc_length = sum(merged_index.doc_length.values()) / N

            k1_default = 1.2
            for term_id, entry in merged_index.postings_dict.items():
                df  = entry[1]
                idf = math.log(N / df) if df > 0 else 0.0
                ub  = idf * (k1_default + 1)
                merged_index.postings_dict[term_id] = (entry[0], entry[1], entry[2], entry[3], ub)

    # ------------------------------------------------------------------
    # Retrieval — identical logic to BSBIIndex
    # ------------------------------------------------------------------

    def retrieve_tfidf(self, query, k=10):
        """TF-IDF ranked retrieval (TaaT)."""
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        terms = [self.term_id_map[self.stemmer.stem(w.lower())]
                 for w in query.split()
                 if w.lower() not in self.stop_words]

        with InvertedIndexReader(self.index_name, self.postings_encoding,
                                 directory=self.output_dir) as idx:
            N = len(idx.doc_length)
            scores = {}
            for term in terms:
                if term not in idx.postings_dict:
                    continue
                df = idx.postings_dict[term][1]
                postings, tf_list = idx.get_postings_list(term)
                for doc_id, tf in zip(postings, tf_list):
                    if tf > 0:
                        scores[doc_id] = scores.get(doc_id, 0.0) + \
                            math.log(N / df) * (1 + math.log(tf))

            docs = [(score, self.doc_id_map[doc_id]) for doc_id, score in scores.items()]
            return sorted(docs, key=lambda x: x[0], reverse=True)[:k]

    def retrieve_bm25(self, query, k=10, k1=1.2, b=0.75):
        """BM25 ranked retrieval (TaaT)."""
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        terms = [self.term_id_map[self.stemmer.stem(w.lower())]
                 for w in query.split()
                 if w.lower() not in self.stop_words]

        with InvertedIndexReader(self.index_name, self.postings_encoding,
                                 directory=self.output_dir) as idx:
            N = len(idx.doc_length)
            avgdl = idx.avg_doc_length if idx.avg_doc_length > 0 \
                    else (sum(idx.doc_length.values()) / N if N > 0 else 1.0)

            scores = {}
            for term in terms:
                if term not in idx.postings_dict:
                    continue
                df  = idx.postings_dict[term][1]
                idf = math.log(N / df)
                postings, tf_list = idx.get_postings_list(term)
                for doc_id, tf in zip(postings, tf_list):
                    dl = idx.doc_length.get(doc_id, avgdl)
                    num = tf * (k1 + 1)
                    den = tf + k1 * (1 - b + b * dl / avgdl)
                    scores[doc_id] = scores.get(doc_id, 0.0) + idf * (num / den)

            docs = [(score, self.doc_id_map[doc_id]) for doc_id, score in scores.items()]
            return sorted(docs, key=lambda x: x[0], reverse=True)[:k]


if __name__ == '__main__':
    spimi = SPIMIIndex(data_dir='collection',
                       postings_encoding=VBEPostings,
                       output_dir='index_spimi')
    spimi.index()
    print("SPIMI indexing done.")
    print("\nSample BM25 results:")
    for score, doc in spimi.retrieve_bm25('alkylated with radioactive iodoacetate', k=5):
        print(f"  {doc:45} {score:.3f}")
