import os
import pickle
import contextlib
import heapq
import time
import math

from index import InvertedIndexReader, InvertedIndexWriter
from util import IdMap, sorted_merge_posts_and_tfs
from compression import StandardPostings, VBEPostings
from tqdm import tqdm
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords

class BSBIIndex:
    """
    Attributes
    ----------
    term_id_map(IdMap): Untuk mapping terms ke termIDs
    doc_id_map(IdMap): Untuk mapping relative paths dari dokumen (misal,
                    /collection/0/gamma.txt) to docIDs
    data_dir(str): Path ke data
    output_dir(str): Path ke output index files
    postings_encoding: Lihat di compression.py, kandidatnya adalah StandardPostings,
                    VBEPostings, dsb.
    index_name(str): Nama dari file yang berisi inverted index
    """
    def __init__(self, data_dir, output_dir, postings_encoding, index_name = "main_index"):
        self.term_id_map = IdMap()
        self.doc_id_map = IdMap()
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.index_name = index_name
        self.postings_encoding = postings_encoding

        self.stemmer   = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))

        # Untuk menyimpan nama-nama file dari semua intermediate inverted index
        self.intermediate_indices = []

    def preprocess(self, token):
        """
        Preprocess a single token: lowercase, remove stopwords, apply stemming.
        Returns the stemmed token, or None if the token should be discarded.
        """
        token = token.lower()
        if token in self.stop_words:
            return None
        return self.stemmer.stem(token)

    def save(self):
        """Menyimpan doc_id_map and term_id_map ke output directory via pickle"""

        with open(os.path.join(self.output_dir, 'terms.dict'), 'wb') as f:
            pickle.dump(self.term_id_map, f)
        with open(os.path.join(self.output_dir, 'docs.dict'), 'wb') as f:
            pickle.dump(self.doc_id_map, f)

    def load(self):
        """Memuat doc_id_map and term_id_map dari output directory"""

        with open(os.path.join(self.output_dir, 'terms.dict'), 'rb') as f:
            self.term_id_map = pickle.load(f)
        with open(os.path.join(self.output_dir, 'docs.dict'), 'rb') as f:
            self.doc_id_map = pickle.load(f)

    def parse_block(self, block_dir_relative):
        """
        Lakukan parsing terhadap text file sehingga menjadi sequence of
        <termID, docID> pairs.

        Gunakan tools available untuk Stemming Bahasa Inggris

        JANGAN LUPA BUANG STOPWORDS!

        Untuk "sentence segmentation" dan "tokenization", bisa menggunakan
        regex atau boleh juga menggunakan tools lain yang berbasis machine
        learning.

        Parameters
        ----------
        block_dir_relative : str
            Relative Path ke directory yang mengandung text files untuk sebuah block.

            CATAT bahwa satu folder di collection dianggap merepresentasikan satu block.
            Konsep block di soal tugas ini berbeda dengan konsep block yang terkait
            dengan operating systems.

        Returns
        -------
        List[Tuple[Int, Int]]
            Returns all the td_pairs extracted from the block
            Mengembalikan semua pasangan <termID, docID> dari sebuah block (dalam hal
            ini sebuah sub-direktori di dalam folder collection)

        Harus menggunakan self.term_id_map dan self.doc_id_map untuk mendapatkan
        termIDs dan docIDs. Dua variable ini harus 'persist' untuk semua pemanggilan
        parse_block(...).
        """
        dir = "./" + self.data_dir + "/" + block_dir_relative
        td_pairs = []
        for filename in next(os.walk(dir))[2]:
            docname = dir + "/" + filename
            with open(docname, "r", encoding = "utf8", errors = "surrogateescape") as f:
                for token in f.read().split():
                    processed = self.preprocess(token)
                    if processed is not None:
                        td_pairs.append((self.term_id_map[processed], self.doc_id_map[docname]))

        return td_pairs

    def invert_write(self, td_pairs, index):
        """
        Melakukan inversion td_pairs (list of <termID, docID> pairs) dan
        menyimpan mereka ke index. Disini diterapkan konsep BSBI dimana 
        hanya di-mantain satu dictionary besar untuk keseluruhan block.
        Namun dalam teknik penyimpanannya digunakan srategi dari SPIMI
        yaitu penggunaan struktur data hashtable (dalam Python bisa
        berupa Dictionary)

        ASUMSI: td_pairs CUKUP di memori

        Di Tugas Pemrograman 1, kita hanya menambahkan term dan
        juga list of sorted Doc IDs. Sekarang di Tugas Pemrograman 2,
        kita juga perlu tambahkan list of TF.

        Parameters
        ----------
        td_pairs: List[Tuple[Int, Int]]
            List of termID-docID pairs
        index: InvertedIndexWriter
            Inverted index pada disk (file) yang terkait dengan suatu "block"
        """
        term_dict = {}
        term_tf = {}
        for term_id, doc_id in td_pairs:
            if term_id not in term_dict:
                term_dict[term_id] = set()
                term_tf[term_id] = {}
            term_dict[term_id].add(doc_id)
            if doc_id not in term_tf[term_id]:
                term_tf[term_id][doc_id] = 0
            term_tf[term_id][doc_id] += 1
        for term_id in sorted(term_dict.keys()):
            sorted_doc_id = sorted(list(term_dict[term_id]))
            assoc_tf = [term_tf[term_id][doc_id] for doc_id in sorted_doc_id]
            index.append(term_id, sorted_doc_id, assoc_tf)

    def merge(self, indices, merged_index):
        """
        Lakukan merging ke semua intermediate inverted indices menjadi
        sebuah single index.

        Ini adalah bagian yang melakukan EXTERNAL MERGE SORT

        Gunakan fungsi orted_merge_posts_and_tfs(..) di modul util

        Parameters
        ----------
        indices: List[InvertedIndexReader]
            A list of intermediate InvertedIndexReader objects, masing-masing
            merepresentasikan sebuah intermediate inveted index yang iterable
            di sebuah block.

        merged_index: InvertedIndexWriter
            Instance InvertedIndexWriter object yang merupakan hasil merging dari
            semua intermediate InvertedIndexWriter objects.
        """
        # kode berikut mengasumsikan minimal ada 1 term
        merged_iter = heapq.merge(*indices, key = lambda x: x[0])
        curr, postings, tf_list = next(merged_iter) # first item
        for t, postings_, tf_list_ in merged_iter: # from the second item
            if t == curr:
                zip_p_tf = sorted_merge_posts_and_tfs(list(zip(postings, tf_list)), \
                                                      list(zip(postings_, tf_list_)))
                postings = [doc_id for (doc_id, _) in zip_p_tf]
                tf_list = [tf for (_, tf) in zip_p_tf]
            else:
                merged_index.append(curr, postings, tf_list)
                curr, postings, tf_list = t, postings_, tf_list_
        merged_index.append(curr, postings, tf_list)

    def retrieve_tfidf(self, query, k = 10):
        """
        Melakukan Ranked Retrieval dengan skema TaaT (Term-at-a-Time).
        Method akan mengembalikan top-K retrieval results.

        w(t, D) = (1 + log tf(t, D))       jika tf(t, D) > 0
                = 0                        jika sebaliknya

        w(t, Q) = IDF = log (N / df(t))

        Score = untuk setiap term di query, akumulasikan w(t, Q) * w(t, D).
                (tidak perlu dinormalisasi dengan panjang dokumen)

        catatan: 
            1. informasi DF(t) ada di dictionary postings_dict pada merged index
            2. informasi TF(t, D) ada di tf_li
            3. informasi N bisa didapat dari doc_length pada merged index, len(doc_length)

        Parameters
        ----------
        query: str
            Query tokens yang dipisahkan oleh spasi

            contoh: Query "universitas indonesia depok" artinya ada
            tiga terms: universitas, indonesia, dan depok

        Result
        ------
        List[(int, str)]
            List of tuple: elemen pertama adalah score similarity, dan yang
            kedua adalah nama dokumen.
            Daftar Top-K dokumen terurut mengecil BERDASARKAN SKOR.

        JANGAN LEMPAR ERROR/EXCEPTION untuk terms yang TIDAK ADA di collection.

        """
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        terms = [self.term_id_map[self.stemmer.stem(w.lower())]
                 for w in query.split()
                 if w.lower() not in self.stop_words]
        with InvertedIndexReader(self.index_name, self.postings_encoding, directory=self.output_dir) as merged_index:

            scores = {}
            for term in terms:
                if term in merged_index.postings_dict:
                    df = merged_index.postings_dict[term][1]
                    N = len(merged_index.doc_length)
                    postings, tf_list = merged_index.get_postings_list(term)
                    for i in range(len(postings)):
                        doc_id, tf = postings[i], tf_list[i]
                        if doc_id not in scores:
                            scores[doc_id] = 0
                        if tf > 0:
                            scores[doc_id] += math.log(N / df) * (1 + math.log(tf))

            # Top-K
            docs = [(score, self.doc_id_map[doc_id]) for (doc_id, score) in scores.items()]
            return sorted(docs, key = lambda x: x[0], reverse = True)[:k]

    def retrieve_bm25(self, query, k=10, k1=1.2, b=0.75):
        """
        Ranked retrieval using BM25 scoring (TaaT scheme).
        Returns top-K results sorted by score descending.

        Score(t, D) = IDF(t) * (tf(t,D) * (k1 + 1)) / (tf(t,D) + k1 * (1 - b + b * |D| / avgdl))
        IDF(t)      = log(N / df(t))

        Parameters
        ----------
        query: str
        k    : int   number of top results to return
        k1   : float term saturation parameter (default 1.2)
        b    : float length normalization parameter (default 0.75)

        Returns
        -------
        List[(float, str)]
            Top-K (score, doc_path) tuples sorted descending by BM25 score.
        """
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        terms = [self.term_id_map[self.stemmer.stem(w.lower())]
                 for w in query.split()
                 if w.lower() not in self.stop_words]
        with InvertedIndexReader(self.index_name, self.postings_encoding, directory=self.output_dir) as merged_index:
            N = len(merged_index.doc_length)
            avgdl = merged_index.avg_doc_length if merged_index.avg_doc_length > 0 \
                    else (sum(merged_index.doc_length.values()) / N if N > 0 else 1.0)

            scores = {}
            for term in terms:
                if term not in merged_index.postings_dict:
                    continue
                df = merged_index.postings_dict[term][1]
                idf = math.log(N / df)
                postings, tf_list = merged_index.get_postings_list(term)
                for doc_id, tf in zip(postings, tf_list):
                    dl = merged_index.doc_length.get(doc_id, avgdl)
                    numerator = tf * (k1 + 1)
                    denominator = tf + k1 * (1 - b + b * dl / avgdl)
                    scores[doc_id] = scores.get(doc_id, 0.0) + idf * (numerator / denominator)

            docs = [(score, self.doc_id_map[doc_id]) for doc_id, score in scores.items()]
            return sorted(docs, key=lambda x: x[0], reverse=True)[:k]

    def retrieve_bm25_wand(self, query, k=10, k1=1.2, b=0.75):
        """
        WAND (Weak AND) Top-K BM25 retrieval.

        Uses per-term upper bounds stored in postings_dict to skip documents
        that cannot make it into the top-K heap, reducing the number of full
        BM25 score evaluations needed.

        Algorithm:
        1. Load posting lists for all query terms into memory.
        2. Maintain a finger (pointer) per term and a min-heap of size k.
        3. Each iteration:
           a. Sort terms by their current finger doc-ID (ascending).
           b. Find the pivot: first term index where cumulative UB >= threshold.
           c. If no pivot found, we are done (no remaining doc can enter top-K).
           d. If all terms up to the pivot share the same current doc-ID,
              fully score that doc and advance all fingers past it.
           e. Otherwise, binary-search advance all fingers before the pivot
              to the pivot's doc-ID.
        4. threshold = score of the k-th best doc found so far (0 while heap < k).

        Parameters
        ----------
        query: str
        k    : int
        k1   : float BM25 term saturation parameter (default 1.2)
        b    : float BM25 length normalization parameter (default 0.75)

        Returns
        -------
        List[(float, str)]
            Top-K (score, doc_path) tuples sorted descending by BM25 score.
        """
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        with InvertedIndexReader(self.index_name, self.postings_encoding, directory=self.output_dir) as merged_index:
            N = len(merged_index.doc_length)
            avgdl = merged_index.avg_doc_length if merged_index.avg_doc_length > 0 \
                    else (sum(merged_index.doc_length.values()) / N if N > 0 else 1.0)

            # Build term_data: [ub, idf, postings, tf_list, finger_idx]
            term_data = []
            for word in query.split():
                if word.lower() in self.stop_words:
                    continue
                term_id = self.term_id_map[self.stemmer.stem(word.lower())]
                if term_id not in merged_index.postings_dict:
                    continue
                entry = merged_index.postings_dict[term_id]
                df  = entry[1]
                idf = math.log(N / df)
                ub  = entry[4] if len(entry) > 4 else idf * (k1 + 1)
                postings, tf_list = merged_index.get_postings_list(term_id)
                term_data.append([ub, idf, postings, tf_list, 0])

            if not term_data:
                return []

            top_k_heap = []  # min-heap: (score, doc_id)
            threshold  = 0.0

            def full_score(doc_id):
                """Compute full BM25 score for doc_id across all query terms."""
                dl = merged_index.doc_length.get(doc_id, avgdl)
                score = 0.0
                for td in term_data:
                    ub, idf, postings, tf_list, fi = td
                    # Binary search for doc_id in postings[fi:]
                    lo, hi = fi, len(postings)
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if postings[mid] < doc_id:
                            lo = mid + 1
                        else:
                            hi = mid
                    if lo < len(postings) and postings[lo] == doc_id:
                        tf = tf_list[lo]
                        score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
                return score

            while True:
                # Drop exhausted terms
                term_data = [td for td in term_data if td[4] < len(td[2])]
                if not term_data:
                    break

                # Sort by current finger's doc-ID
                term_data.sort(key=lambda td: td[2][td[4]])

                # Find pivot: first index where cumulative UB >= threshold
                cum_ub     = 0.0
                pivot_idx  = len(term_data)
                for i, td in enumerate(term_data):
                    cum_ub += td[0]
                    if cum_ub >= threshold:
                        pivot_idx = i
                        break

                if pivot_idx == len(term_data):
                    break  # no remaining doc can reach threshold

                pivot_doc = term_data[pivot_idx][2][term_data[pivot_idx][4]]

                # Check whether all terms up to pivot already point at pivot_doc
                if all(td[2][td[4]] == pivot_doc for td in term_data[:pivot_idx + 1]):
                    score = full_score(pivot_doc)
                    if len(top_k_heap) < k:
                        heapq.heappush(top_k_heap, (score, pivot_doc))
                        if len(top_k_heap) == k:
                            threshold = top_k_heap[0][0]
                    elif score > top_k_heap[0][0]:
                        heapq.heapreplace(top_k_heap, (score, pivot_doc))
                        threshold = top_k_heap[0][0]
                    # Advance all fingers past pivot_doc
                    for td in term_data:
                        while td[4] < len(td[2]) and td[2][td[4]] <= pivot_doc:
                            td[4] += 1
                else:
                    # Advance fingers before pivot to pivot_doc via binary search
                    for td in term_data[:pivot_idx]:
                        lo, hi = td[4], len(td[2])
                        while lo < hi:
                            mid = (lo + hi) // 2
                            if td[2][mid] < pivot_doc:
                                lo = mid + 1
                            else:
                                hi = mid
                        td[4] = lo

        result = [(score, self.doc_id_map[doc_id])
                  for score, doc_id in sorted(top_k_heap, reverse=True)]
        return result

    def index(self):
        """
        Base indexing code
        BAGIAN UTAMA untuk melakukan Indexing dengan skema BSBI (blocked-sort
        based indexing)

        Method ini scan terhadap semua data di collection, memanggil parse_block
        untuk parsing dokumen dan memanggil invert_write yang melakukan inversion
        di setiap block dan menyimpannya ke index yang baru.
        """
        # loop untuk setiap sub-directory di dalam folder collection (setiap block)
        for block_dir_relative in tqdm(sorted(next(os.walk(self.data_dir))[1])):
            td_pairs = self.parse_block(block_dir_relative)
            index_id = 'intermediate_index_'+block_dir_relative
            self.intermediate_indices.append(index_id)
            with InvertedIndexWriter(index_id, self.postings_encoding, directory = self.output_dir) as index:
                self.invert_write(td_pairs, index)
                td_pairs = None
    
        self.save()

        with InvertedIndexWriter(self.index_name, self.postings_encoding, directory = self.output_dir) as merged_index:
            with contextlib.ExitStack() as stack:
                indices = [stack.enter_context(InvertedIndexReader(index_id, self.postings_encoding, directory=self.output_dir))
                               for index_id in self.intermediate_indices]
                self.merge(indices, merged_index)

            # Precompute average document length for BM25
            N = len(merged_index.doc_length)
            if N > 0:
                merged_index.avg_doc_length = sum(merged_index.doc_length.values()) / N

            # Precompute per-term BM25 upper bounds for WAND retrieval.
            # UB(t) = IDF(t) * (k1 + 1) is a safe upper bound because the
            # BM25 TF component tf*(k1+1)/(tf+k1*...) is always < (k1+1).
            k1_default = 1.2
            for term_id, entry in merged_index.postings_dict.items():
                df  = entry[1]
                idf = math.log(N / df) if df > 0 else 0.0
                ub  = idf * (k1_default + 1)
                merged_index.postings_dict[term_id] = (entry[0], entry[1], entry[2], entry[3], ub)


if __name__ == "__main__":

    BSBI_instance = BSBIIndex(data_dir = 'collection', \
                              postings_encoding = VBEPostings, \
                              output_dir = 'index')
    BSBI_instance.index() # memulai indexing!
