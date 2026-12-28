import numpy as np

from exercises.m03_moe_and_modern_arch.ex03_linear_attention_and_ssm import (
    elu_plus_one,
    gated_delta_step,
    linear_attention_parallel,
    linear_attention_recurrent,
)


def test_linear_attention_parallel_equals_recurrent():
    rng = np.random.default_rng(12)
    B, H, T, D = 2, 3, 10, 8
    q = rng.normal(size=(B, H, T, D))
    k = rng.normal(size=(B, H, T, D))
    v = rng.normal(size=(B, H, T, D))

    phi_x = elu_plus_one(np.array([-10.0, 0.0, 2.0]))
    assert np.all(phi_x > 0), "phi(x) must be strictly positive"

    out_par = linear_attention_parallel(q, k, v)
    out_rec = linear_attention_recurrent(q, k, v)

    assert out_par.shape == (B, H, T, D)
    assert out_rec.shape == (B, H, T, D)
    np.testing.assert_allclose(
        out_par,
        out_rec,
        atol=1e-10,
        err_msg="Parallel and Recurrent Linear Attention outputs must match identically!",
    )


def test_gated_delta_step_associative_recall():
    rng = np.random.default_rng(99)
    B, H, D = 1, 1, 4
    state = np.zeros((B, H, D, D))

    # Unit-norm key k -> with alpha=1.0, beta=1.0, memory should store v exactly!
    k = np.array([[[[1.0, 0.0, 0.0, 0.0]]]])[:, 0]  # (1, 1, 4)
    v = rng.normal(size=(B, H, D))
    alpha = np.ones((B, H, 1))
    beta = np.ones((B, H, 1))

    new_state = gated_delta_step(state, k, v, alpha, beta)
    recalled = np.einsum("bhde,bhd->bhe", new_state, k)
    np.testing.assert_allclose(
        recalled,
        v,
        atol=1e-12,
        err_msg="Gated delta step failed to store and recall key-value pair on unit key",
    )

    # Overwrite same key with new value v2 -> delta rule should replace v with v2!
    v2 = rng.normal(size=(B, H, D))
    state2 = gated_delta_step(new_state, k, v2, alpha, beta)
    recalled2 = np.einsum("bhde,bhd->bhe", state2, k)
    np.testing.assert_allclose(
        recalled2,
        v2,
        atol=1e-12,
        err_msg="Gated delta step failed to overwrite old value via error subtraction (v - S@k)",
    )
