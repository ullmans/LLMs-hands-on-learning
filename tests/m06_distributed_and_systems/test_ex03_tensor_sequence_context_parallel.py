import numpy as np

from exercises.m06_distributed_and_systems.ex03_tensor_sequence_context_parallel import (
    _gelu_exact_approx,
    ring_attention_forward,
    sequence_parallel_tp_block,
    tp_mlp_backward,
    tp_mlp_forward,
)


def test_tp_mlp_matches_single_device():
    rng = np.random.default_rng(14)
    P = 4
    B, T, D, D_ff = 2, 5, 8, 16
    x = rng.normal(size=(B, T, D))
    W1 = rng.normal(size=(D, D_ff))
    W2 = rng.normal(size=(D_ff, D))
    dout = rng.normal(size=(B, T, D))

    w1_shards = np.split(W1, P, axis=1)
    w2_shards = np.split(W2, P, axis=0)

    # Single device forward + backward
    z_ref = x @ W1
    h_ref, dgelu_ref = _gelu_exact_approx(z_ref)
    y_ref = h_ref @ W2

    dW2_ref = np.einsum("btd,bte->de", h_ref, dout)
    dh_ref = dout @ W2.T
    dz_ref = dh_ref * dgelu_ref
    dW1_ref = np.einsum("btd,bte->de", x, dz_ref)
    dx_ref = dz_ref @ W1.T

    # TP forward + backward
    y_tp, cache = tp_mlp_forward(x, w1_shards, w2_shards)
    np.testing.assert_allclose(y_tp, y_ref, atol=1e-12, err_msg="TP MLP forward mismatch vs single device")

    dx_tp, dW1_shards, dW2_shards = tp_mlp_backward(dout, cache)
    np.testing.assert_allclose(dx_tp, dx_ref, atol=1e-12, err_msg="TP MLP backward dx mismatch")
    np.testing.assert_allclose(np.concatenate(dW1_shards, axis=1), dW1_ref, atol=1e-12, err_msg="TP dW1 mismatch")
    np.testing.assert_allclose(np.concatenate(dW2_shards, axis=0), dW2_ref, atol=1e-12, err_msg="TP dW2 mismatch")


def test_sequence_parallel_and_ring_attention():
    rng = np.random.default_rng(33)
    P = 4
    B, T_total, D, D_ff = 2, 12, 8, 16
    x = rng.normal(size=(B, T_total, D))
    gamma = rng.normal(1.0, 0.2, size=(D,))
    W1 = rng.normal(size=(D, D_ff))
    W2 = rng.normal(size=(D_ff, D))

    # Reference RMSNorm + MLP
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-6)
    x_norm = (x / rms) * gamma
    h_ref, _ = _gelu_exact_approx(x_norm @ W1)
    y_ref = h_ref @ W2

    x_seq_shards = np.split(x, P, axis=1)
    out_sp = sequence_parallel_tp_block(x_seq_shards, gamma, np.split(W1, P, axis=1), np.split(W2, P, axis=0))
    np.testing.assert_allclose(
        np.concatenate(out_sp, axis=1),
        y_ref,
        atol=1e-12,
        err_msg="Sequence Parallelism + TP block output mismatch",
    )

    # Ring Attention equivalence
    H, d_h = 3, 6
    q = rng.normal(size=(B, H, T_total, d_h))
    k = rng.normal(size=(B, H, T_total, d_h))
    v = rng.normal(size=(B, H, T_total, d_h))

    for causal in (False, True):
        scores = (q @ np.swapaxes(k, -1, -2)) / np.sqrt(d_h)
        if causal:
            mask = np.triu(np.full((T_total, T_total), -np.inf), k=1)
            scores = scores + mask
        probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        probs /= np.sum(probs, axis=-1, keepdims=True)
        attn_ref = probs @ v

        ring_out = ring_attention_forward(
            np.split(q, P, axis=2),
            np.split(k, P, axis=2),
            np.split(v, P, axis=2),
            causal=causal,
        )
        np.testing.assert_allclose(
            np.concatenate(ring_out, axis=2),
            attn_ref,
            atol=1e-11,
            err_msg=f"Ring Attention mismatch vs full attention (causal={causal})",
        )
