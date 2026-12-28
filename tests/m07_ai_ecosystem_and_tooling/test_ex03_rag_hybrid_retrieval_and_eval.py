import math
import numpy as np

from exercises.m07_ai_ecosystem_and_tooling.ex03_rag_hybrid_retrieval_and_eval import (
    BM25Index,
    chunk_tokens_with_overlap,
    dense_cosine_search,
    hybrid_rrf_search,
    retrieval_metrics_at_k,
)


def test_chunking_bm25_and_hybrid_rrf():
    chunks = chunk_tokens_with_overlap(["a", "b", "c", "d", "e", "f", "g"], chunk_size=4, overlap=2)
    assert chunks == [["a", "b", "c", "d"], ["c", "d", "e", "f"], ["e", "f", "g"]]

    docs = [
        ["flash", "attention", "tiling", "sram", "hbm"],
        ["kv", "cache", "paged", "attention", "vllm"],
        ["mixture", "of", "experts", "router", "deepseek"],
        ["flash", "attention", "cuda", "kernel", "flash"],
    ]
    bm25 = BM25Index(docs)
    res_bm25 = bm25.search(["flash", "sram"], top_k=2)
    assert res_bm25[0][0] == 0, f"Doc 0 contains both 'flash' and 'sram', got {res_bm25}"

    # Dense search
    doc_embs = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.8, 0.2, 0.0],
    ])
    q_emb = np.array([0.9, 0.1, 0.0])
    res_dense = dense_cosine_search(q_emb, doc_embs, top_k=2)
    assert res_dense[0][0] in (0, 3)

    # RRF fusion: doc 0 is rank 1 in both lists -> must win!
    fused = hybrid_rrf_search([[0, 3, 1], [0, 1, 2]], k_rrf=60, top_k=3)
    assert fused[0][0] == 0
    assert math.isclose(fused[0][1], 2.0 / 61.0, rel_tol=1e-9)


def test_retrieval_metrics_at_k():
    # Relevant docs: {10, 30}; retrieved: [20, 10, 40, 30]
    m = retrieval_metrics_at_k(retrieved_ids=[20, 10, 40, 30], relevant_ids={10, 30}, k=3)
    # In top-3: [20, 10, 40] -> 1 of 2 relevant -> recall@3 = 0.5
    assert math.isclose(m["recall@k"], 0.5, rel_tol=1e-9)
    # First relevant is at rank 2 -> MRR@3 = 0.5
    assert math.isclose(m["mrr@k"], 0.5, rel_tol=1e-9)
    # DCG@3 = 1/log2(2+1) = 1/log2(3); IDCG@3 (2 relevant items at ranks 1,2) = 1/log2(2) + 1/log2(3)
    expected_ndcg = (1.0 / math.log2(3)) / (1.0 / math.log2(2) + 1.0 / math.log2(3))
    assert math.isclose(m["ndcg@k"], expected_ndcg, rel_tol=1e-9)
