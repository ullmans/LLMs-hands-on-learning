import numpy as np
import pytest

from exercises.m05_inference_and_optimizations.ex06_kernel_fusion_triton_and_cuda_graphs import (
    cuda_graph_step_time,
    kernel_fusion_hbm_analysis,
    swizzled_tile_order,
    triton_cdiv,
    triton_tiled_matmul_sim,
)


def test_kernel_fusion_hbm_savings():
    res = kernel_fusion_hbm_analysis(num_elements=1_000_000, num_ops_in_chain=4, bytes_per_elem=2)
    assert res["unfused_bytes"] == 16_000_000
    assert res["fused_bytes"] == 4_000_000
    assert res["memory_traffic_reduction"] == pytest.approx(4.0)


def test_triton_swizzle_and_tiled_matmul():
    assert triton_cdiv(13, 4) == 4
    assert triton_cdiv(12, 4) == 3

    order = swizzled_tile_order(grid_m=4, grid_n=3, group_size_m=2)
    assert len(order) == 12 and len(set(order)) == 12
    # First group covers m in {0, 1} across n=0,1,2 in column-major order within group:
    assert order[:6] == [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]

    rng = np.random.default_rng(7)
    a = rng.normal(size=(11, 15))
    b = rng.normal(size=(15, 9))
    c, tile_order = triton_tiled_matmul_sim(a, b, block_m=4, block_n=3, block_k=5, group_size_m=2)
    assert len(tile_order) == 3 * 3
    np.testing.assert_allclose(c, a @ b, atol=1e-11, err_msg="Triton tiled matmul output mismatch vs exact A @ B")


def test_cuda_graph_speedup():
    stats = cuda_graph_step_time(
        num_kernels_per_step=200,
        cpu_launch_overhead_us=8.0,
        gpu_kernel_time_us=2.0,
        graph_replay_overhead_us=20.0,
    )
    assert stats["eager_time_us"] == pytest.approx(1600.0)
    assert stats["graph_time_us"] == pytest.approx(420.0)
    assert stats["speedup"] == pytest.approx(1600.0 / 420.0)
