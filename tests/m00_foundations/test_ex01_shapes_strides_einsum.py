import numpy as np
import pytest

from exercises.m00_foundations.ex01_shapes_strides_einsum import (
    batched_qkt_einsum,
    broadcast_shape,
    compute_flat_offset,
    embedding_lookup_and_lm_head,
    gqa_repeat_kv,
    merge_heads,
    row_major_strides,
    split_heads,
)


def test_strides_and_offset():
    strides = row_major_strides((2, 3, 4))
    assert strides == (12, 4, 1)
    assert row_major_strides(()) == ()

    arr = np.arange(24).reshape(2, 3, 4)
    for idx in [(0, 0, 0), (1, 2, 3), (1, 0, 2)]:
        offset = compute_flat_offset(idx, strides)
        assert arr.ravel()[offset] == arr[idx]

    with pytest.raises(ValueError):
        compute_flat_offset((0, 1), (12, 4, 1))


def test_broadcast_shape():
    assert broadcast_shape((2, 1, 4), (1, 3, 4)) == (2, 3, 4)
    assert broadcast_shape((5, 3), (3,)) == (5, 3)
    assert broadcast_shape((1,), (4, 5, 6)) == (4, 5, 6)

    with pytest.raises(ValueError):
        broadcast_shape((2, 3), (4, 3))
    with pytest.raises(ValueError):
        broadcast_shape((3, 4), (3, 5))


def test_split_and_merge_heads():
    rng = np.random.default_rng(42)
    B, T, H, d_h = 2, 5, 4, 8
    x = rng.normal(size=(B, T, H * d_h))

    split = split_heads(x, H)
    assert split.shape == (B, H, T, d_h)
    # Token 2, head 1 should match slice [:, 2, d_h : 2*d_h]
    np.testing.assert_allclose(split[:, 1, 2, :], x[:, 2, d_h : 2 * d_h])

    merged = merge_heads(split)
    assert merged.shape == (B, T, H * d_h)
    np.testing.assert_allclose(merged, x)

    with pytest.raises(ValueError):
        split_heads(x, num_heads=3)


def test_batched_qkt_einsum():
    rng = np.random.default_rng(7)
    q = rng.normal(size=(2, 3, 4, 8))
    k = rng.normal(size=(2, 3, 6, 8))
    out = batched_qkt_einsum(q, k)
    expected = np.matmul(q, np.swapaxes(k, -1, -2))
    assert out.shape == (2, 3, 4, 6)
    np.testing.assert_allclose(out, expected, atol=1e-12)


def test_gqa_repeat_kv():
    rng = np.random.default_rng(11)
    kv = rng.normal(size=(2, 2, 5, 4))
    rep = gqa_repeat_kv(kv, num_q_heads=6)
    assert rep.shape == (2, 6, 5, 4)
    for g in range(3):
        np.testing.assert_allclose(rep[:, g, :, :], kv[:, 0, :, :])
        np.testing.assert_allclose(rep[:, 3 + g, :, :], kv[:, 1, :, :])

    with pytest.raises(ValueError):
        gqa_repeat_kv(kv, num_q_heads=5)


def test_embedding_lookup_and_lm_head():
    rng = np.random.default_rng(3)
    V, D = 10, 6
    token_ids = np.array([[1, 4, 2], [0, 9, 1]], dtype=np.int64)
    emb = rng.normal(size=(V, D))

    x_emb, logits = embedding_lookup_and_lm_head(token_ids, emb)
    assert x_emb.shape == (2, 3, D)
    assert logits.shape == (2, 3, V)
    np.testing.assert_allclose(x_emb[0, 1], emb[4])
    np.testing.assert_allclose(logits, x_emb @ emb.T, atol=1e-12)
