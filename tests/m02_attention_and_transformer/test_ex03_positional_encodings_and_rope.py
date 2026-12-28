import numpy as np

from exercises.m02_attention_and_transformer.ex03_positional_encodings_and_rope import (
    apply_rope_backward,
    apply_rope_forward,
    compute_alibi_slopes,
    make_alibi_bias,
    ntk_scaled_base,
    precompute_rope_freqs,
)
from tests.conftest import numerical_gradient


def test_rope_relative_invariance_norm_and_backward():
    rng = np.random.default_rng(31)
    B, H, T, d_h = 2, 3, 8, 6
    cos, sin = precompute_rope_freqs(d_h, max_seq_len=16)
    assert cos.shape == (16, d_h // 2) and sin.shape == (16, d_h // 2)

    q = rng.normal(size=(B, H, T, d_h))
    k = rng.normal(size=(B, H, T, d_h))
    q_rot = apply_rope_forward(q, cos, sin)
    k_rot = apply_rope_forward(k, cos, sin)

    # 1) Norm preservation
    np.testing.assert_allclose(
        np.linalg.norm(q_rot, axis=-1),
        np.linalg.norm(q, axis=-1),
        atol=1e-12,
        err_msg="RoPE must preserve vector norms (orthogonal rotation)",
    )

    # 2) Relative position invariance: dot(R_m q, R_n k) == dot(R_{m+delta} q, R_{n+delta} k)
    pos_a = np.array([[2, 5]])  # diff = 3
    pos_b = np.array([[7, 10]])  # diff = 3
    q_single = rng.normal(size=(1, 1, 2, d_h))
    k_single = rng.normal(size=(1, 1, 2, d_h))
    dot_a = np.sum(apply_rope_forward(q_single, cos, sin, pos_a)[:, :, 0] * apply_rope_forward(k_single, cos, sin, pos_a)[:, :, 1])
    dot_b = np.sum(apply_rope_forward(q_single, cos, sin, pos_b)[:, :, 0] * apply_rope_forward(k_single, cos, sin, pos_b)[:, :, 1])
    np.testing.assert_allclose(dot_a, dot_b, atol=1e-12, err_msg="RoPE failed relative distance invariance check")

    # 3) Backward check
    dout = rng.normal(size=(B, H, T, d_h))
    dq = apply_rope_backward(dout, cos, sin)
    num_dq = numerical_gradient(lambda qq: apply_rope_forward(qq, cos, sin), q, grad_out=dout)
    np.testing.assert_allclose(dq, num_dq, atol=1e-6, err_msg="RoPE backward failed gradient check")


def test_ntk_and_alibi():
    base_ntk = ntk_scaled_base(10000.0, head_dim=64, original_max_len=2048, target_max_len=8192)
    expected = 10000.0 * (4.0 ** (64 / 62))
    np.testing.assert_allclose(base_ntk, expected, rtol=1e-9, err_msg="NTK scaled base mismatch")

    slopes_8 = compute_alibi_slopes(8)
    np.testing.assert_allclose(slopes_8, np.array([2 ** (-i) for i in range(1, 9)]), err_msg="ALiBi slopes for H=8 mismatch")

    slopes_6 = compute_alibi_slopes(6)
    assert slopes_6.shape == (6,) and np.all(np.diff(slopes_6) < 0), "Non-power-of-2 ALiBi slopes must be strictly decreasing"

    bias = make_alibi_bias(4, 5)
    assert bias.shape == (1, 4, 5, 5)
    assert bias[0, 0, 3, 3] == 0.0 and np.isneginf(bias[0, 0, 2, 3])
    np.testing.assert_allclose(bias[0, 0, 4, 1], -slopes_8_0_or_4(4)[0] * 3)


def slopes_8_0_or_4(h):
    return compute_alibi_slopes(h)
