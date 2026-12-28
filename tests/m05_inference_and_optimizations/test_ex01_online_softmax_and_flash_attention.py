import numpy as np

from exercises.m02_attention_and_transformer.ex01_sdpa_and_masking import (
    make_causal_mask,
    sdpa_backward,
    sdpa_forward,
)
from exercises.m05_inference_and_optimizations.ex01_online_softmax_and_flash_attention import (
    flash_attention_2_forward,
    flash_attention_backward_recompute,
    online_softmax_tiled,
)


def test_online_softmax_tiled():
    rng = np.random.default_rng(1)
    x = rng.normal(loc=500.0, scale=20.0, size=(4, 15))  # large offset + non-multiple of block_size=4
    out = online_softmax_tiled(x, block_size=4)
    exp_ref = np.exp(x - np.max(x, axis=-1, keepdims=True))
    ref = exp_ref / np.sum(exp_ref, axis=-1, keepdims=True)
    np.testing.assert_allclose(out, ref, atol=1e-12, err_msg="Online tiled softmax mismatch vs exact softmax")


def test_flash_attention_forward_and_backward_equivalence():
    rng = np.random.default_rng(42)
    B, H, T, d_h = 2, 3, 13, 8  # non-divisible T=13 tests boundary tiles!
    q = rng.normal(size=(B, H, T, d_h))
    k = rng.normal(size=(B, H, T, d_h))
    v = rng.normal(size=(B, H, T, d_h))
    dout = rng.normal(size=(B, H, T, d_h))

    for causal in (False, True):
        mask = make_causal_mask(T) if causal else None
        # Reference standard SDPA (if student hasn't solved M02 ex01 yet, compute inline numpy ref here!)
        scores = (q @ np.swapaxes(k, -1, -2)) / np.sqrt(d_h)
        if mask is not None:
            scores = scores + mask
        m = np.max(scores, axis=-1, keepdims=True)
        e = np.exp(scores - m)
        p = e / np.sum(e, axis=-1, keepdims=True)
        ref_out = p @ v

        # Reference backward
        ref_dv = np.swapaxes(p, -1, -2) @ dout
        dp = dout @ np.swapaxes(v, -1, -2)
        ds = p * (dp - np.sum(dp * p, axis=-1, keepdims=True))
        ref_dq = (ds @ k) / np.sqrt(d_h)
        ref_dk = (np.swapaxes(ds, -1, -2) @ q) / np.sqrt(d_h)

        out, lse = flash_attention_2_forward(q, k, v, block_q=4, block_kv=3, causal=causal)
        assert out.shape == (B, H, T, d_h)
        assert lse.shape == (B, H, T)
        np.testing.assert_allclose(
            out,
            ref_out,
            atol=1e-10,
            err_msg=f"FlashAttention-2 forward mismatch (causal={causal})",
        )

        dq, dk, dv = flash_attention_backward_recompute(
            q, k, v, out, lse, dout, block_q=4, block_kv=3, causal=causal
        )
        np.testing.assert_allclose(dq, ref_dq, atol=1e-10, err_msg=f"FlashAttention dQ mismatch (causal={causal})")
        np.testing.assert_allclose(dk, ref_dk, atol=1e-10, err_msg=f"FlashAttention dK mismatch (causal={causal})")
        np.testing.assert_allclose(dv, ref_dv, atol=1e-10, err_msg=f"FlashAttention dV mismatch (causal={causal})")
