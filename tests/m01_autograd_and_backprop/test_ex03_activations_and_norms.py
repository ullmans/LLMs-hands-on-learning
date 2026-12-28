import numpy as np
import torch
import torch.nn.functional as F

from exercises.m01_autograd_and_backprop.ex03_activations_and_norms import (
    LayerNorm,
    RMSNorm,
    SwiGLU,
    gelu_tanh_backward,
    gelu_tanh_forward,
    silu_backward,
    silu_forward,
)
from tests.conftest import numerical_gradient


def test_gelu_and_silu():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(3, 7))
    dout = rng.normal(size=(3, 7))

    out_gelu, cache_g = gelu_tanh_forward(x)
    ref_gelu = F.gelu(torch.tensor(x), approximate="tanh").numpy()
    np.testing.assert_allclose(out_gelu, ref_gelu, atol=1e-7, err_msg="GELU forward mismatch vs PyTorch")

    dx_gelu = gelu_tanh_backward(dout, cache_g)
    num_dx_gelu = numerical_gradient(lambda xx: gelu_tanh_forward(xx)[0], x, grad_out=dout)
    np.testing.assert_allclose(dx_gelu, num_dx_gelu, atol=1e-6, err_msg="GELU backward failed gradient check")

    out_silu, cache_s = silu_forward(x)
    ref_silu = F.silu(torch.tensor(x)).numpy()
    np.testing.assert_allclose(out_silu, ref_silu, atol=1e-7, err_msg="SiLU forward mismatch vs PyTorch")

    dx_silu = silu_backward(dout, cache_s)
    num_dx_silu = numerical_gradient(lambda xx: silu_forward(xx)[0], x, grad_out=dout)
    np.testing.assert_allclose(dx_silu, num_dx_silu, atol=1e-6, err_msg="SiLU backward failed gradient check")


def test_swiglu_forward_backward():
    rng = np.random.default_rng(13)
    mlp = SwiGLU(d_model=6, d_ff=10, seed=3)
    x = rng.normal(size=(2, 3, 6))
    dout = rng.normal(size=(2, 3, 6))

    out = mlp.forward(x)
    assert out.shape == (2, 3, 6)
    dx = mlp.backward(dout)

    num_dx = numerical_gradient(lambda xx: mlp.forward(xx), x, grad_out=dout)
    np.testing.assert_allclose(dx, num_dx, atol=1e-6, err_msg="SwiGLU dx failed gradient check")

    for name in ("W_gate", "W_up", "W_down"):
        orig = getattr(mlp, name)
        dW = getattr(mlp, f"d{name}")

        def fn(w, attr=name):
            saved = getattr(mlp, attr)
            setattr(mlp, attr, w)
            y = mlp.forward(x)
            setattr(mlp, attr, saved)
            return y

        num_dw = numerical_gradient(fn, orig, grad_out=dout)
        np.testing.assert_allclose(dW, num_dw, atol=1e-6, err_msg=f"SwiGLU d{name} failed gradient check")


def test_layernorm_and_rmsnorm():
    rng = np.random.default_rng(21)
    x = rng.normal(size=(2, 4, 8))
    dout = rng.normal(size=(2, 4, 8))

    ln = LayerNorm(8, eps=1e-5)
    ln.gamma = rng.normal(1.0, 0.2, size=(8,))
    ln.beta = rng.normal(0.0, 0.2, size=(8,))
    out_ln = ln.forward(x)

    x_t = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    g_t = torch.tensor(ln.gamma, dtype=torch.float64, requires_grad=True)
    b_t = torch.tensor(ln.beta, dtype=torch.float64, requires_grad=True)
    ref_ln = F.layer_norm(x_t, (8,), weight=g_t, bias=b_t, eps=1e-5)
    ref_ln.backward(torch.tensor(dout))

    np.testing.assert_allclose(out_ln, ref_ln.detach().numpy(), atol=1e-7, err_msg="LayerNorm forward mismatch")
    dx_ln = ln.backward(dout)
    np.testing.assert_allclose(dx_ln, x_t.grad.numpy(), atol=1e-6, err_msg="LayerNorm dx mismatch")
    np.testing.assert_allclose(ln.dgamma, g_t.grad.numpy(), atol=1e-6, err_msg="LayerNorm dgamma mismatch")
    np.testing.assert_allclose(ln.dbeta, b_t.grad.numpy(), atol=1e-6, err_msg="LayerNorm dbeta mismatch")

    rms = RMSNorm(8, eps=1e-6)
    rms.gamma = rng.normal(1.0, 0.2, size=(8,))
    out_rms = rms.forward(x)
    dx_rms = rms.backward(dout)

    num_dx_rms = numerical_gradient(lambda xx: rms.forward(xx), x, grad_out=dout)
    np.testing.assert_allclose(dx_rms, num_dx_rms, atol=1e-6, err_msg="RMSNorm dx failed gradient check")

    def rms_g_fn(gg):
        saved = rms.gamma
        rms.gamma = gg
        y = rms.forward(x)
        rms.gamma = saved
        return y

    num_dg_rms = numerical_gradient(rms_g_fn, rms.gamma, grad_out=dout)
    np.testing.assert_allclose(rms.dgamma, num_dg_rms, atol=1e-6, err_msg="RMSNorm dgamma failed gradient check")
