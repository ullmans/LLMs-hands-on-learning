import numpy as np
import torch
import torch.nn.functional as F

from exercises.m02_attention_and_transformer.ex01_sdpa_and_masking import (
    make_causal_mask,
    make_sliding_window_mask,
    sdpa_backward,
    sdpa_forward,
)
from tests.conftest import numerical_gradient


def test_masks():
    cm = make_causal_mask(4)
    assert cm.shape == (1, 1, 4, 4), f"Expected (1, 1, 4, 4), got {cm.shape}"
    assert cm[0, 0, 0, 0] == 0.0 and np.isneginf(cm[0, 0, 0, 1]), "Upper triangle must be -inf"
    assert cm[0, 0, 3, 0] == 0.0 and cm[0, 0, 3, 3] == 0.0, "Lower triangle including diagonal must be 0.0"

    swa = make_sliding_window_mask(5, window_size=2)
    assert swa.shape == (1, 1, 5, 5)
    # Token 4 can attend to 3 and 4, NOT 0, 1, 2
    assert swa[0, 0, 4, 4] == 0.0 and swa[0, 0, 4, 3] == 0.0
    assert np.isneginf(swa[0, 0, 4, 2]), "Sliding window of size 2 must mask distance >= 2"
    assert np.isneginf(swa[0, 0, 1, 2]), "Sliding window must remain causal"


def test_sdpa_forward_and_backward():
    rng = np.random.default_rng(10)
    B, H, T, d_k, d_v = 2, 3, 5, 4, 6
    q = rng.normal(size=(B, H, T, d_k))
    k = rng.normal(size=(B, H, T, d_k))
    v = rng.normal(size=(B, H, T, d_v))
    dout = rng.normal(size=(B, H, T, d_v))
    mask = make_causal_mask(T)

    out, cache = sdpa_forward(q, k, v, attn_mask=mask)
    assert out.shape == (B, H, T, d_v), f"Expected output shape {(B, H, T, d_v)}, got {out.shape}"

    # Cross-check with PyTorch
    qt = torch.tensor(q, dtype=torch.float64, requires_grad=True)
    kt = torch.tensor(k, dtype=torch.float64, requires_grad=True)
    vt = torch.tensor(v, dtype=torch.float64, requires_grad=True)
    mt = torch.tensor(mask, dtype=torch.float64)
    ref_out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mt)
    ref_out.backward(torch.tensor(dout))

    np.testing.assert_allclose(out, ref_out.detach().numpy(), atol=1e-7, err_msg="SDPA forward mismatch vs PyTorch")

    dq, dk, dv = sdpa_backward(dout, cache)
    np.testing.assert_allclose(dq, qt.grad.numpy(), atol=1e-6, err_msg="SDPA dQ mismatch vs PyTorch autograd")
    np.testing.assert_allclose(dk, kt.grad.numpy(), atol=1e-6, err_msg="SDPA dK mismatch vs PyTorch autograd")
    np.testing.assert_allclose(dv, vt.grad.numpy(), atol=1e-6, err_msg="SDPA dV mismatch vs PyTorch autograd")

    num_dq = numerical_gradient(lambda qq: sdpa_forward(qq, k, v, attn_mask=mask)[0], q, grad_out=dout)
    np.testing.assert_allclose(dq, num_dq, atol=1e-6, err_msg="SDPA dQ failed finite-difference gradient check")
