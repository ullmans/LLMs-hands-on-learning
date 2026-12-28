import numpy as np

from exercises.m01_autograd_and_backprop.ex02_matrix_calculus_layers import (
    EmbeddingLayer,
    LinearLayer,
    kaiming_normal,
    residual_proj_init,
    xavier_uniform,
)
from tests.conftest import numerical_gradient


def test_linear_forward_and_backward_3d():
    rng = np.random.default_rng(42)
    layer = LinearLayer(in_features=5, out_features=3, bias=True, seed=1)
    x = rng.normal(size=(2, 4, 5))
    dout = rng.normal(size=(2, 4, 3))

    out = layer.forward(x)
    assert out.shape == (2, 4, 3), f"Expected (2, 4, 3), got {out.shape}"
    np.testing.assert_allclose(out, x @ layer.W + layer.b, atol=1e-12, err_msg="Linear forward mismatch")

    dx = layer.backward(dout)
    assert dx.shape == x.shape, f"dx shape mismatch: {dx.shape} vs {x.shape}"
    assert layer.dW.shape == layer.W.shape, f"dW shape mismatch: {layer.dW.shape} vs {layer.W.shape}"
    assert layer.db.shape == layer.b.shape, f"db shape mismatch: {layer.db.shape} vs {layer.b.shape}"

    num_dx = numerical_gradient(lambda xx: layer.forward(xx), x, grad_out=dout)
    np.testing.assert_allclose(dx, num_dx, atol=1e-6, err_msg="Linear dx failed finite-difference gradient check")

    def loss_w(w):
        orig = layer.W
        layer.W = w
        y = layer.forward(x)
        layer.W = orig
        return y

    num_dw = numerical_gradient(loss_w, layer.W, grad_out=dout)
    np.testing.assert_allclose(layer.dW, num_dw, atol=1e-6, err_msg="Linear dW failed finite-difference gradient check")

    def loss_b(b):
        orig = layer.b
        layer.b = b
        y = layer.forward(x)
        layer.b = orig
        return y

    num_db = numerical_gradient(loss_b, layer.b, grad_out=dout)
    np.testing.assert_allclose(layer.db, num_db, atol=1e-6, err_msg="Linear db failed finite-difference gradient check")


def test_embedding_repeated_ids_backward():
    rng = np.random.default_rng(7)
    emb = EmbeddingLayer(vocab_size=6, embed_dim=4, seed=2)
    # Token ID 1 appears 3 times!
    ids = np.array([[1, 2, 1], [1, 0, 5]], dtype=np.int64)
    dout = rng.normal(size=(2, 3, 4))

    out = emb.forward(ids)
    assert out.shape == (2, 3, 4), f"Expected (2, 3, 4), got {out.shape}"
    np.testing.assert_allclose(out[0, 0], emb.W[1], err_msg="Embedding lookup failed")

    emb.backward(dout)
    expected_id1 = dout[0, 0] + dout[0, 2] + dout[1, 0]
    np.testing.assert_allclose(
        emb.dW[1],
        expected_id1,
        atol=1e-12,
        err_msg="Embedding backward must accumulate (np.add.at) rather than overwrite repeated token IDs",
    )
    np.testing.assert_allclose(emb.dW[3], np.zeros(4), atol=1e-12, err_msg="Unused token ID should have zero gradient")


def test_initializations():
    rng = np.random.default_rng(0)
    w_xav = xavier_uniform(256, 512, rng)
    limit = np.sqrt(6.0 / (256 + 512))
    assert w_xav.shape == (256, 512)
    assert np.all(np.abs(w_xav) <= limit + 1e-12), "Xavier uniform exceeded [-limit, limit]"

    w_kai = kaiming_normal(1000, 1000, rng)
    assert abs(np.std(w_kai) - np.sqrt(2.0 / 1000)) < 0.005, "Kaiming normal std mismatch"

    w_res = residual_proj_init(512, 512, num_layers=32, rng=rng, base_std=0.02)
    expected_std = 0.02 / np.sqrt(2 * 32)
    assert abs(np.std(w_res) - expected_std) < 0.0005, "Residual proj init std mismatch"
