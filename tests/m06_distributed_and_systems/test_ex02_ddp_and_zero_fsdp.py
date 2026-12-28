import numpy as np

from exercises.m06_distributed_and_systems.ex02_ddp_and_zero_fsdp import (
    ddp_average_gradients,
    zero3_linear_backward,
    zero3_linear_forward,
    zero_memory_per_rank,
)


def test_zero_memory_per_rank():
    N, P = 1_000_000, 8
    assert zero_memory_per_rank(N, P, 0) == 16 * N
    assert zero_memory_per_rank(N, P, 1) == (4 + 12 / P) * N
    assert zero_memory_per_rank(N, P, 2) == (2 + 14 / P) * N
    assert zero_memory_per_rank(N, P, 3) == (16 / P) * N


def test_ddp_and_zero3_fsdp_equivalence():
    rng = np.random.default_rng(22)
    P = 4
    B_local, D_in, D_out = 3, 5, 8
    W_full = rng.normal(size=(D_in, D_out))
    w_shards = np.split(W_full, P, axis=1)

    x_per_rank = [rng.normal(size=(B_local, D_in)) for _ in range(P)]
    dout_per_rank = [rng.normal(size=(B_local, D_out)) for _ in range(P)]

    # Single-device reference on concatenated global batch
    x_global = np.concatenate(x_per_rank, axis=0)
    dout_global = np.concatenate(dout_per_rank, axis=0)
    ref_y = x_global @ W_full
    ref_dx = dout_global @ W_full.T
    # Mean gradient over P ranks (each rank averages local loss, or global average)
    ref_dW_avg = (x_global.T @ dout_global) / P

    # DDP grad sync check
    local_dWs = [x_r.T @ d_r for x_r, d_r in zip(x_per_rank, dout_per_rank)]
    synced_dWs = ddp_average_gradients(local_dWs)
    for r, g in enumerate(synced_dWs):
        np.testing.assert_allclose(g, ref_dW_avg, atol=1e-12, err_msg=f"DDP grad sync mismatch on rank {r}")

    # ZeRO-3 forward & backward check
    y_per_rank = zero3_linear_forward(x_per_rank, w_shards)
    y_cat = np.concatenate(y_per_rank, axis=0)
    np.testing.assert_allclose(y_cat, ref_y, atol=1e-12, err_msg="ZeRO-3 forward mismatch vs single-GPU")

    dx_per_rank, dW_shards = zero3_linear_backward(dout_per_rank, x_per_rank, w_shards)
    dx_cat = np.concatenate(dx_per_rank, axis=0)
    dW_cat = np.concatenate(dW_shards, axis=1)
    np.testing.assert_allclose(dx_cat, ref_dx, atol=1e-12, err_msg="ZeRO-3 backward dx mismatch")
    np.testing.assert_allclose(dW_cat, ref_dW_avg, atol=1e-12, err_msg="ZeRO-3 backward dW shards mismatch")
