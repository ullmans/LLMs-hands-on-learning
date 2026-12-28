import numpy as np

from exercises.m06_distributed_and_systems.ex01_collectives_and_alpha_beta import (
    all_gather,
    all_to_all,
    reduce_scatter,
    ring_all_reduce,
    ring_all_reduce_time,
)


def test_all_gather_and_reduce_scatter():
    shards = [np.array([[1.0, 2.0]]), np.array([[3.0, 4.0]]), np.array([[5.0, 6.0]])]
    gathered = all_gather(shards, axis=0)
    expected = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    assert len(gathered) == 3
    for r, g in enumerate(gathered):
        np.testing.assert_allclose(g, expected, err_msg=f"AllGather output mismatch on rank {r}")

    tensors = [
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
        np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0]),
    ]
    rs = reduce_scatter(tensors, axis=0)
    np.testing.assert_allclose(rs[0], np.array([111.0, 222.0]), err_msg="ReduceScatter rank 0 mismatch")
    np.testing.assert_allclose(rs[1], np.array([333.0, 444.0]), err_msg="ReduceScatter rank 1 mismatch")
    np.testing.assert_allclose(rs[2], np.array([555.0, 666.0]), err_msg="ReduceScatter rank 2 mismatch")


def test_ring_all_reduce_and_all_to_all_and_cost():
    rng = np.random.default_rng(7)
    P = 4
    tensors = [rng.normal(size=(8, 3)) for _ in range(P)]
    expected_sum = sum(tensors)

    out = ring_all_reduce(tensors)
    assert len(out) == P
    for r, arr in enumerate(out):
        np.testing.assert_allclose(arr, expected_sum, atol=1e-12, err_msg=f"Ring-AllReduce sum mismatch on rank {r}")

    send = [
        [np.array([src * 10 + dst]) for dst in range(3)]
        for src in range(3)
    ]
    recv = all_to_all(send)
    for dst in range(3):
        for src in range(3):
            np.testing.assert_allclose(recv[dst][src], np.array([src * 10 + dst]))

    assert ring_all_reduce_time(1000, num_ranks=1, alpha_latency_sec=1e-5, beta_sec_per_byte=1e-9) == 0.0
    t = ring_all_reduce_time(1_000_000, num_ranks=4, alpha_latency_sec=1e-5, beta_sec_per_byte=1e-9)
    expected_t = 2 * 3 * 1e-5 + 2 * (3 / 4) * 1_000_000 * 1e-9
    np.testing.assert_allclose(t, expected_t, rtol=1e-9)
