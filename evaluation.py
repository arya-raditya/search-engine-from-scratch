import re
import math
from bsbi import BSBIIndex
from compression import VBEPostings

######## >>>>> sebuah IR metric: RBP p = 0.8

def rbp(ranking, p = 0.8):
  """ menghitung search effectiveness metric score dengan 
      Rank Biased Precision (RBP)

      Parameters
      ----------
      ranking: List[int]
         vektor biner seperti [1, 0, 1, 1, 1, 0]
         gold standard relevansi dari dokumen di rank 1, 2, 3, dst.
         Contoh: [1, 0, 1, 1, 1, 0] berarti dokumen di rank-1 relevan,
                 di rank-2 tidak relevan, di rank-3,4,5 relevan, dan
                 di rank-6 tidak relevan
        
      Returns
      -------
      Float
        score RBP
  """
  score = 0.
  for i in range(1, len(ranking)):
    pos = i - 1
    score += ranking[pos] * (p ** (i - 1))
  return (1 - p) * score


######## >>>>> additional IR metrics: DCG, NDCG, AP

def dcg(ranking, p=None):
  """
  Compute Discounted Cumulative Gain (DCG) at rank p.
  Uses gain = rel_i and discount = 1 / log2(i + 1) for rank i >= 1.

  Parameters
  ----------
  ranking: List[int]
      Binary relevance vector (1 = relevant, 0 = not relevant)
  p: int or None
      Rank cutoff. If None, use the full ranking.

  Returns
  -------
  float
      DCG score
  """
  if p is not None:
    ranking = ranking[:p]
  return sum(rel / math.log2(i + 1) for i, rel in enumerate(ranking, 2) if rel > 0)


def ndcg(ranking, p=None):
  """
  Compute Normalized Discounted Cumulative Gain (NDCG) at rank p.
  Normalizes DCG by the ideal DCG (IDCG), i.e., the best possible ranking.

  Parameters
  ----------
  ranking: List[int]
  p: int or None

  Returns
  -------
  float
      NDCG score (0.0 if no relevant documents in ranking)
  """
  ideal_score = dcg(sorted(ranking, reverse=True), p)
  if ideal_score == 0.0:
    return 0.0
  return dcg(ranking, p) / ideal_score


def average_precision(ranking):
  """
  Compute Average Precision (AP).
  AP = (1 / R) * sum_{k: ranking[k-1]==1} Precision@k
  where R is the total number of relevant documents in the ranking.

  Parameters
  ----------
  ranking: List[int]

  Returns
  -------
  float
      AP score (0.0 if no relevant documents)
  """
  R = sum(ranking)
  if R == 0:
    return 0.0
  score = 0.0
  hits = 0
  for k, rel in enumerate(ranking, 1):
    if rel == 1:
      hits += 1
      score += hits / k
  return score / R


######## >>>>> memuat qrels

def load_qrels(qrel_file = "qrels.txt", max_q_id = 30, max_doc_id = 1033):
  """ memuat query relevance judgment (qrels) 
      dalam format dictionary of dictionary
      qrels[query id][document id]

      dimana, misal, qrels["Q3"][12] = 1 artinya Doc 12
      relevan dengan Q3; dan qrels["Q3"][10] = 0 artinya
      Doc 10 tidak relevan dengan Q3.

  """
  qrels = {"Q" + str(i) : {i:0 for i in range(1, max_doc_id + 1)} \
                 for i in range(1, max_q_id + 1)}
  with open(qrel_file) as file:
    for line in file:
      parts = line.strip().split()
      qid = parts[0]
      did = int(parts[1])
      qrels[qid][did] = 1
  return qrels

######## >>>>> EVALUASI !

def eval(qrels, query_file = "queries.txt", k = 1000):
  """
    loop ke semua 30 query, hitung score di setiap query,
    lalu hitung MEAN SCORE over those 30 queries.
    untuk setiap query, kembalikan top-1000 documents
  """
  BSBI_instance = BSBIIndex(data_dir = 'collection', \
                          postings_encoding = VBEPostings, \
                          output_dir = 'index')

  def make_ranking(results, qid):
    ranking = []
    for (score, doc) in results:
      # HATI-HATI, doc id saat indexing bisa jadi berbeda dengan doc id
      # yang tertera di qrels
      did = int(re.search(r'\/.*\/.*\/(.*)\.txt', doc).group(1))
      ranking.append(qrels[qid][did])
    return ranking

  with open(query_file) as file:
    rbp_tfidf,    rbp_bm25    = [], []
    ndcg10_tfidf, ndcg10_bm25 = [], []
    ndcg_tfidf,   ndcg_bm25   = [], []
    ap_tfidf,     ap_bm25     = [], []

    for qline in file:
      parts = qline.strip().split()
      qid   = parts[0]
      query = " ".join(parts[1:])

      r_tfidf = make_ranking(BSBI_instance.retrieve_tfidf(query, k=k), qid)
      r_bm25  = make_ranking(BSBI_instance.retrieve_bm25(query,  k=k), qid)

      rbp_tfidf.append(rbp(r_tfidf))
      rbp_bm25.append(rbp(r_bm25))
      ndcg10_tfidf.append(ndcg(r_tfidf, p=10))
      ndcg10_bm25.append(ndcg(r_bm25,  p=10))
      ndcg_tfidf.append(ndcg(r_tfidf))
      ndcg_bm25.append(ndcg(r_bm25))
      ap_tfidf.append(average_precision(r_tfidf))
      ap_bm25.append(average_precision(r_bm25))

  n = len(rbp_tfidf)
  print("=" * 55)
  print(f"{'Metric':<20} {'TF-IDF':>15} {'BM25':>15}")
  print("=" * 55)
  print(f"{'RBP (p=0.8)':<20} {sum(rbp_tfidf)/n:>15.4f} {sum(rbp_bm25)/n:>15.4f}")
  print(f"{'NDCG@10':<20} {sum(ndcg10_tfidf)/n:>15.4f} {sum(ndcg10_bm25)/n:>15.4f}")
  print(f"{'NDCG@{k}':<20} {sum(ndcg_tfidf)/n:>15.4f} {sum(ndcg_bm25)/n:>15.4f}")
  print(f"{'MAP':<20} {sum(ap_tfidf)/n:>15.4f} {sum(ap_bm25)/n:>15.4f}")
  print("=" * 55)

if __name__ == '__main__':
  qrels = load_qrels()

  assert qrels["Q1"][166] == 1, "qrels salah"
  assert qrels["Q1"][300] == 0, "qrels salah"

  eval(qrels)