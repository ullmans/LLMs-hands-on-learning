import numpy as np
import torch
import torch.nn.functional as F

from exercises.m01_autograd_and_backprop.ex04_softmax_and_losses import (
    cross_entropy_forward_backward,
    log_sum_exp,
    softmax_backward,
    softmax_forward,
    z_loss_forward_backward,
)
from tests.conftest import numerical_gradient


def test_softmax_stability_and_backward():
    # Huge logits that would overflow naive exp(x)
    x = np.array([[1000.0, 1001.0, 999.0], [-1000.0, -999.0, -1001.0]])
    p = softmax_forward(x, axis=-1)
    assert np.all(np.isfinite(p)), "Softmax produced NaN/Inf on extreme logits"
    np.testing.assert_allclose(p.sum(axis=-1), np.ones(2), atol=1e-12, err_msg="Softmax rows must sum to 1")

    lse = log_sum_exp(x, axis=-1)
    np.testing.assert_allclose(
        lse,
        np.log(np.exp(x - np.max(x, axis=-1, keepdims=True)).sum(axis=-1)) + np.max(x, axis=-1),
        atol=1e-12,
        err_msg="log_sum_exp stability/value mismatch",
    )

    rng = np.random.default_rng(4)
    x2 = rng.normal(size=(3, 5))
    dout = rng.normal(size=(3, 5))
    p2 = softmax_forward(x2, axis=-1)
    dx = softmax_backward(dout, p2, axis=-1)
    num_dx = numerical_gradient(lambda xx: softmax_forward(xx, axis=-1), x2, grad_out=dout)
    np.testing.assert_allclose(dx, num_dx, atol=1e-6, err_msg="Softmax backward failed gradient check")


def test_cross_entropy_with_ignore_index():
    rng = np.random.default_rng(8)
    logits = rng.normal(size=(2, 4, 7))
    targets = np.array([[1, -100, 3, 6], [-100, 0, 2, -100]], dtype=np.int64)

    loss, dlogits = cross_entropy_forward_backward(logits, targets, ignore_index=-100)

    logits_t = torch.tensor(logits, dtype=torch.float64, requires_grad=True)
    targets_t = torch.tensor(targets, dtype=torch.long)
    ref_loss = F.cross_entropy(logits_t.view(-1, 7), targets_t.view(-1), ignore_index=-100)
    ref_loss.backward()

    np.testing.assert_allclose(loss, ref_loss.item(), atol=1e-7, err_msg="Cross-entropy loss mismatch with ignore_index")
    np.testing.assert_allclose(dlogits, logits_t.grad.numpy(), atol=1e-7, err_msg="Cross-entropy dlogits mismatch")

    # All ignored edge case
    loss_empty, dlogits_empty = cross_entropy_forward_backward(logits, np.full((2, 4), -100), ignore_index=-100)
    assert loss_empty == 0.0
    np.testing.assert_allclose(dlogits_empty, np.zeros_like(logits), err_msg="All-ignored batch must return zero grad")


def test_z_loss():
    rng = np.random.default_rng(19)
    logits = rng.normal(size=(2, 3, 5))
    loss, dlogits = z_loss_forward_backward(logits, z_weight=0.05)

    num_dlogits = numerical_gradient(lambda ll: np.array(z_loss_forward_backward(ll, z_weight=0.05)[0]), logits)
    assert loss > 0.0
    np.testing.assert_allclose(dlogits, num_dlogits, atol=1e-6, err_msg="Z-loss dlogits failed gradient check")
