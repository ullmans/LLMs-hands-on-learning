import numpy as np
import torch

from exercises.m01_autograd_and_backprop.ex01_micro_autograd import Tensor, unbroadcast


def test_unbroadcast():
    g = np.ones((2, 3, 4))
    out1 = unbroadcast(g, (4,))
    assert out1.shape == (4,), f"Expected shape (4,), got {out1.shape}"
    np.testing.assert_allclose(out1, np.full((4,), 6.0), err_msg="unbroadcast sum over leading dims failed")

    out2 = unbroadcast(g, (2, 1, 4))
    assert out2.shape == (2, 1, 4), f"Expected shape (2, 1, 4), got {out2.shape}"
    np.testing.assert_allclose(out2, np.full((2, 1, 4), 3.0), err_msg="unbroadcast sum over dim=1 failed")


def test_tensor_autograd_against_pytorch():
    rng = np.random.default_rng(123)
    a_np = rng.normal(size=(3, 4))
    b_np = rng.normal(size=(4, 5))
    bias_np = rng.normal(size=(5,))
    scale_np = rng.normal(size=(3, 5))

    # Custom Tensor graph
    a = Tensor(a_np)
    b = Tensor(b_np)
    bias = Tensor(bias_np)
    scale = Tensor(scale_np)

    h = ((a @ b) + bias).relu()
    # Fan-out: use h twice (h * scale + h)
    z = (h * scale + h) * 0.5
    loss = (z.exp().log()).sum()
    loss.backward()

    # PyTorch reference
    a_t = torch.tensor(a_np, dtype=torch.float64, requires_grad=True)
    b_t = torch.tensor(b_np, dtype=torch.float64, requires_grad=True)
    bias_t = torch.tensor(bias_np, dtype=torch.float64, requires_grad=True)
    scale_t = torch.tensor(scale_np, dtype=torch.float64, requires_grad=True)

    h_t = torch.relu((a_t @ b_t) + bias_t)
    z_t = (h_t * scale_t + h_t) * 0.5
    loss_t = torch.log(torch.exp(z_t)).sum()
    loss_t.backward()

    np.testing.assert_allclose(loss.data, loss_t.item(), atol=1e-7, err_msg="Forward scalar loss mismatch")
    np.testing.assert_allclose(a.grad, a_t.grad.numpy(), atol=1e-7, err_msg="Gradient mismatch on 'a' (matmul + fan-out)")
    np.testing.assert_allclose(b.grad, b_t.grad.numpy(), atol=1e-7, err_msg="Gradient mismatch on 'b' (matmul)")
    np.testing.assert_allclose(bias.grad, bias_t.grad.numpy(), atol=1e-7, err_msg="Gradient mismatch on 'bias' (unbroadcast)")
    np.testing.assert_allclose(scale.grad, scale_t.grad.numpy(), atol=1e-7, err_msg="Gradient mismatch on 'scale'")


def test_batched_matmul_unbroadcast():
    rng = np.random.default_rng(9)
    a_np = rng.normal(size=(2, 3, 4))
    b_np = rng.normal(size=(1, 4, 5))  # broadcasted batch dim

    a = Tensor(a_np)
    b = Tensor(b_np)
    loss = (a @ b).sum()
    loss.backward()

    a_t = torch.tensor(a_np, dtype=torch.float64, requires_grad=True)
    b_t = torch.tensor(b_np, dtype=torch.float64, requires_grad=True)
    (a_t @ b_t).sum().backward()

    assert b.grad.shape == (1, 4, 5), f"Expected b.grad shape (1, 4, 5), got {b.grad.shape}"
    np.testing.assert_allclose(a.grad, a_t.grad.numpy(), atol=1e-7, err_msg="Batched matmul dA mismatch")
    np.testing.assert_allclose(b.grad, b_t.grad.numpy(), atol=1e-7, err_msg="Batched matmul dB (broadcasted) mismatch")
