"""
תרגיל 07.3 — מנוע RAG מלא מאפס: Chunking, BM25, Hybrid Search (RRF) ומדדי הערכה (Recall/MRR/NDCG)
========================================================================================================

1. מטרת התרגיל והוראות ביצוע:
   רוב מערכות ה-AI בפרודקשן מבוססות על Retrieval-Augmented Generation (RAG), ובמערכות
   אמיתיות חיפוש וקטורי (Dense) לבדו מפספס מילות מפתח מדויקות (שמות קוד, מזהים).
   לכן משתמשים ב-**Hybrid Search (BM25 + Dense) + Reciprocal Rank Fusion (RRF)** ומודדים
   איכות בעזרת מדדי IR קלאסיים.
   בתרגיל זה תממש:
   - `chunk_text_with_overlap`: חיתוך מסמכים למקטעים עם חפיפה (`overlap`) בין מקטעים.
   - `BM25Index`: אינדוקס מסמכים וחישוב ציון BM25 (`k1=1.5, b=0.75`) לשאילתה.
   - `hybrid_rrf_search`: מיזוג דירוגים מ-Dense Cosine Similarity ומ-BM25 בעזרת **RRF**.
   - מדדי הערכה ל-Retrieval: `recall_at_k`, `mrr_at_k` (Mean Reciprocal Rank) ו-`ndcg_at_k`.

2. חומרי למידה ורענון מקדימים:
   - Okapi BM25 formula (TF saturation `k1` + document length normalization `b`).
   - "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods" (Cormack et al., 2009 — RRF `1 / (k + rank)`).
   - Information Retrieval Metrics: Recall@K, MRR@K, DCG@K / NDCG@K.

3. חוזה מימדים / ממשק:
   - `chunk_text_with_overlap(words, chunk_size, overlap)` -> `list[list[str]]`
   - `BM25Index.search(query_tokens, top_k)` -> `list[tuple[int, float]]` של `(doc_id, score)` ממוין יורד.
   - `hybrid_rrf_search(ranked_lists, k_rrf=60, top_k=5)` -> `list[tuple[int, float]]`.

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m07_ai_ecosystem_and_tooling/test_ex03_rag_hybrid_retrieval_and_eval.py`
   - שאלות לראיון:
     1) למה Hybrid Search (BM25 + Dense Embeddings) מנצח כמעט תמיד Dense בלבד בנתונים ארגוניים?
     2) למה משתמשים ב-RRF (שמבוסס רק על *מיקום בדירוג*) במקום לחבר ישירות את ציוני BM25 ו-Cosine Similarity?
     3) מה ההבדל בין Bi-Encoder (מהיר, אינדוקס מראש) ל-Cross-Encoder Reranker (מדויק, יקר), ואיפה ממקמים כל אחד בצינור RAG?
"""

from __future__ import annotations
from collections import Counter
import math
import numpy as np


def chunk_tokens_with_overlap(tokens: list[str], chunk_size: int, overlap: int) -> list[list[str]]:
    """
    פיצול רשימת טוקנים למקטעים באורך מקסימלי `chunk_size` עם צעד `step = chunk_size - overlap`.
    ודא `0 <= overlap < chunk_size`. אם הרשימה ריקה החזר `[]`.
    """
    # TODO 1: Validate overlap < chunk_size and build sliding overlapping chunks
    raise NotImplementedError("TODO 1: Implement chunk_tokens_with_overlap")


class BM25Index:
    def __init__(self, tokenized_docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = tokenized_docs
        self.num_docs = len(tokenized_docs)
        self.k1 = k1
        self.b = b
        self.doc_lens = [len(d) for d in tokenized_docs]
        self.avgdl = sum(self.doc_lens) / max(self.num_docs, 1)
        self.tf: list[Counter[str]] = [Counter(d) for d in tokenized_docs]
        self.idf: dict[str, float] = {}
        self._build_idf()

    def _build_idf(self) -> None:
        """
        חישוב IDF (גרסת Lucene / Robertson-Sparck Jones יציבה וחיובית):
          idf(q) = log(1 + (N - df(q) + 0.5) / (df(q) + 0.5))
        """
        # TODO 2: Compute document frequency df(q) and positive smoothed IDF for every term
        raise NotImplementedError("TODO 2: Implement BM25Index._build_idf")

    def score(self, query_tokens: list[str], doc_id: int) -> float:
        """
        BM25(Q, D) = sum_{q in Q} idf(q) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (|D| / avgdl)))
        """
        # TODO 3: Compute BM25 relevance score for doc_id
        raise NotImplementedError("TODO 3: Implement BM25Index.score")

    def search(self, query_tokens: list[str], top_k: int = 5) -> list[tuple[int, float]]:
        """
        החזר את `top_k` המסמכים עם הציון הגבוה ביותר כרשימת `(doc_id, score)`.
        """
        # TODO 4: Score all documents and return top_k descending
        raise NotImplementedError("TODO 4: Implement BM25Index.search")


def dense_cosine_search(
    query_vec: np.ndarray,
    doc_matrix: np.ndarray,
    top_k: int = 5,
) -> list[tuple[int, float]]:
    """
    חיפוש Cosine Similarity בין `query_vec: (D,)` ל-`doc_matrix: (N, D)`.
    מחזיר `top_k` זוגות `(doc_id, cosine_score)` בסדר יורד.
    """
    # TODO 5: Normalize query and doc vectors safely and return top_k (doc_id, score)
    raise NotImplementedError("TODO 5: Implement dense_cosine_search")


def hybrid_rrf_search(
    ranked_doc_ids_list: list[list[int]],
    k_rrf: int = 60,
    top_k: int = 5,
) -> list[tuple[int, float]]:
    """
    Reciprocal Rank Fusion (RRF):
    עבור כל רשימת דירוג של מנוע חיפוש (למשל [BM25_ids, Dense_ids]):
      למסמך במקום `rank` (1-indexed: 1, 2, 3...) הוסף `1.0 / (k_rrf + rank)`.
    החזר `top_k` זוגות `(doc_id, rrf_score)` ממוינים בסדר יורד (תיקו: doc_id קטן יותר קודם).
    """
    # TODO 6: Accumulate 1 / (k_rrf + rank) across all retrieval lists and sort top_k
    raise NotImplementedError("TODO 6: Implement hybrid_rrf_search")


def retrieval_metrics_at_k(
    retrieved_ids: list[int],
    relevant_ids: set[int],
    k: int,
) -> dict[str, float]:
    """
    חישוב מדדי הערכה לשאילתה יחידה על K התוצאות הראשונות:
      - `recall@k`: |retrieved[:k] & relevant| / len(relevant) (0.0 אם relevant ריק)
      - `mrr@k`: 1 / rank_1indexed של התוצאה הרלוונטית הראשונה בתוך top-k (או 0.0)
      - `ndcg@k`: DCG@k / IDCG@k עבור רלוונטיות בינארית (1 או 0), עם `1 / log2(rank + 1)`
    """
    # TODO 7: Compute recall@k, mrr@k, and ndcg@k
    raise NotImplementedError("TODO 7: Implement retrieval_metrics_at_k")
