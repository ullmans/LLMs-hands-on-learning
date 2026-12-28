import numpy as np

from exercises.m05_inference_and_optimizations.ex02_kv_cache_and_paged_attention import (
    ContinuousBatchingScheduler,
    InferenceRequest,
    KVCache,
    PagedKVCacheManager,
)


def test_kv_cache_prefill_and_decode():
    rng = np.random.default_rng(7)
    B, H, T_total, d_h = 2, 3, 6, 4
    k_full = rng.normal(size=(B, H, T_total, d_h))
    v_full = rng.normal(size=(B, H, T_total, d_h))

    cache = KVCache(B, H, max_seq_len=8, head_dim=d_h)
    k_p, v_p = cache.append(k_full[:, :, :4, :], v_full[:, :, :4, :])
    assert k_p.shape == (B, H, 4, d_h)
    np.testing.assert_allclose(k_p, k_full[:, :, :4, :])

    for t in range(4, T_total):
        k_d, v_d = cache.append(k_full[:, :, t : t + 1, :], v_full[:, :, t : t + 1, :])
        assert k_d.shape == (B, H, t + 1, d_h)
        np.testing.assert_allclose(k_d, k_full[:, :, : t + 1, :])
        np.testing.assert_allclose(v_d, v_full[:, :, : t + 1, :])


def test_paged_attention_matches_dense_gqa():
    rng = np.random.default_rng(15)
    H_q, H_kv, d_h, block_size = 4, 2, 6, 3
    mgr = PagedKVCacheManager(num_blocks=6, block_size=block_size, num_kv_heads=H_kv, head_dim=d_h)

    mgr.allocate_sequence(101)
    mgr.allocate_sequence(202)

    # Interleave appends across two sequences so physical blocks are non-contiguous!
    k1 = rng.normal(size=(7, H_kv, d_h))
    v1 = rng.normal(size=(7, H_kv, d_h))
    k2 = rng.normal(size=(2, H_kv, d_h))
    v2 = rng.normal(size=(2, H_kv, d_h))

    for t in range(7):
        mgr.append_token(101, k1[t], v1[t])
        if t < 2:
            mgr.append_token(202, k2[t], v2[t])

    # seq 101 needs ceil(7/3)=3 blocks, seq 202 needs 1 block -> 2 free blocks left
    assert len(mgr.free_blocks) == 2

    q_tok = rng.normal(size=(H_q, d_h))
    out_paged = mgr.attend_decode(101, q_tok)

    # Dense reference with GQA
    k_rep = np.repeat(k1.transpose(1, 0, 2), repeats=2, axis=0)  # (4, 7, d_h)
    v_rep = np.repeat(v1.transpose(1, 0, 2), repeats=2, axis=0)
    scores = np.einsum("hd,htd->ht", q_tok, k_rep) / np.sqrt(d_h)
    probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    probs /= np.sum(probs, axis=-1, keepdims=True)
    ref_out = np.einsum("ht,htd->hd", probs, v_rep)

    np.testing.assert_allclose(out_paged, ref_out, atol=1e-12, err_msg="PagedAttention GQA decode mismatch")

    mgr.free_sequence(202)
    assert len(mgr.free_blocks) == 3, "Freeing sequence must return its physical blocks"


def test_continuous_batching_scheduler():
    sched = ContinuousBatchingScheduler(max_batch_size=2)
    sched.add_request(InferenceRequest(req_id=1, prompt_len=4, max_new_tokens=2))
    sched.add_request(InferenceRequest(req_id=2, prompt_len=4, max_new_tokens=4))
    sched.add_request(InferenceRequest(req_id=3, prompt_len=4, max_new_tokens=1))

    step1 = sched.step()
    assert set(step1) == {1, 2}
    step2 = sched.step()
    assert set(step2) == {1, 2}  # req 1 finishes after step 2
    step3 = sched.step()
    assert set(step3) == {2, 3}, f"Continuous batching should immediately admit req 3 at step 3, got {step3}"
