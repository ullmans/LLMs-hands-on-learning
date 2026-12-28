import numpy as np
import torch

from exercises.m02_attention_and_transformer.ex02_mha_mqa_gqa_mla import (
    GroupedQueryAttention,
    MultiHeadLatentAttention,
)
from tests.conftest import numerical_gradient


def test_gqa_forward_and_backward_gradients():
    rng = np.random.default_rng(17)
    gqa = GroupedQueryAttention(d_model=12, num_q_heads=4, num_kv_heads=2, seed=5)
    x = rng.normal(size=(2, 5, 12))
    dout = rng.normal(size=(2, 5, 12))

    out = gqa.forward(x, causal=True)
    assert out.shape == (2, 5, 12), f"Expected (2, 5, 12), got {out.shape}"

    dx = gqa.backward(dout)
    num_dx = numerical_gradient(lambda xx: gqa.forward(xx, causal=True), x, grad_out=dout)
    np.testing.assert_allclose(dx, num_dx, atol=1e-6, err_msg="GQA dx failed finite-difference gradient check")

    for name in ("W_q", "W_k", "W_v", "W_o"):
        orig = getattr(gqa, name)
        grad_w = getattr(gqa, f"d{name}")

        def fn(w, attr=name):
            saved = getattr(gqa, attr)
            setattr(gqa, attr, w)
            y = gqa.forward(x, causal=True)
            setattr(gqa, attr, saved)
            return y

        num_dw = numerical_gradient(fn, orig, grad_out=dout)
        np.testing.assert_allclose(
            grad_w,
            num_dw,
            atol=1e-6,
            err_msg=f"GQA d{name} failed gradient check (check KV head group gradient summation!)",
        )


def test_mla_forward_and_latent_cache():
    torch.manual_seed(0)
    mla = MultiHeadLatentAttention(d_model=32, num_heads=4, kv_latent_dim=8, head_dim=8)
    x = torch.randn(2, 6, 32, requires_grad=True)
    out, c_kv = mla(x, causal=True)
    assert out.shape == (2, 6, 32), f"MLA output shape mismatch: {out.shape}"
    assert c_kv.shape == (2, 6, 8), f"MLA latent c_kv shape mismatch: {c_kv.shape}"

    # Verify causal property: changing future token t=5 must not affect output at t=0
    x2 = x.detach().clone()
    x2[:, 5, :] += 10.0
    out2, _ = mla(x2, causal=True)
    torch.testing.assert_close(out[:, :5, :].detach(), out2[:, :5, :], msg="MLA violated causal masking")

    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all(), "MLA backward produced invalid gradients"
