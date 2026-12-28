import pytest

from exercises.m06_distributed_and_systems.ex04_pipeline_expert_and_3d_planner import (
    expert_parallel_forward,
    gpipe_metrics,
    one_f_one_b_metrics,
    plan_3d_parallelism,
)
import numpy as np


def test_pipeline_schedules():
    gp = gpipe_metrics(num_stages=4, num_microbatches=12, t_fwd=1.0, t_bwd=2.0)
    s1f1b = one_f_one_b_metrics(num_stages=4, num_microbatches=12, t_fwd=1.0, t_bwd=2.0)

    assert gp["bubble_fraction"] == pytest.approx(3 / 15)
    assert s1f1b["bubble_fraction"] == pytest.approx(3 / 15)
    assert gp["total_time"] == pytest.approx(45.0)
    assert s1f1b["total_time"] == pytest.approx(45.0)
    assert gp["peak_inflight_activations"] == 12
    assert s1f1b["peak_inflight_activations"] == 4, "1F1B caps inflight activations at num_stages"


def test_expert_parallel_all_to_all():
    rng = np.random.default_rng(5)
    P, D = 3, 4
    # Three different expert linear transforms
    expert_mats = [rng.normal(size=(D, D)) for _ in range(P)]
    expert_fns = [lambda t, W=mat: t @ W for mat in expert_mats]

    x_per_rank = [rng.normal(size=(5, D)) for _ in range(P)]
    expert_ids_per_rank = [rng.integers(0, P, size=(5,)) for _ in range(P)]

    out_per_rank = expert_parallel_forward(x_per_rank, expert_ids_per_rank, expert_fns)
    assert len(out_per_rank) == P

    for r in range(P):
        assert out_per_rank[r].shape == x_per_rank[r].shape
        for i in range(5):
            e_id = int(expert_ids_per_rank[r][i])
            expected = x_per_rank[r][i] @ expert_mats[e_id]
            np.testing.assert_allclose(
                out_per_rank[r][i],
                expected,
                atol=1e-12,
                err_msg=f"Expert parallel output mismatch at rank {r}, token {i}",
            )


def test_plan_3d_parallelism():
    # 64 GPUs across 8 nodes (8 GPUs/node). Need at least TP>=4, PP>=2 -> optimal is (4, 2, 8)
    tp, pp, dp = plan_3d_parallelism(
        num_gpus=64,
        gpus_per_node=8,
        min_tp_for_model_memory=4,
        min_pp_for_model_memory=2,
        num_microbatches=32,
    )
    assert (tp, pp, dp) == (4, 2, 8), f"Expected (4, 2, 8), got {(tp, pp, dp)}"

    with pytest.raises(ValueError):
        plan_3d_parallelism(
            num_gpus=16,
            gpus_per_node=8,
            min_tp_for_model_memory=16,  # exceeds gpus_per_node!
            min_pp_for_model_memory=1,
            num_microbatches=8,
        )
