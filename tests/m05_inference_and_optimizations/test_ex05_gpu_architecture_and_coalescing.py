import pytest

from exercises.m05_inference_and_optimizations.ex05_gpu_architecture_and_coalescing import (
    compute_sm_occupancy,
    count_global_mem_transactions,
    count_smem_bank_replay,
    tensor_core_compute_efficiency,
    tensor_core_padded_dim,
    warp_simt_efficiency,
)


def test_sm_occupancy_limits():
    # Limited by max_threads_per_sm: 256 threads/block -> 8 blocks = 2048 threads = 64 warps -> 100%
    blocks, warps, occ = compute_sm_occupancy(threads_per_block=256, regs_per_thread=32, smem_per_block_bytes=4096)
    assert (blocks, warps) == (8, 64)
    assert occ == pytest.approx(1.0)

    # Register limited: 128 regs/thread * 256 threads = 32768 regs/block -> only 2 blocks fit in 65536 regs!
    blocks_r, warps_r, occ_r = compute_sm_occupancy(threads_per_block=256, regs_per_thread=128, smem_per_block_bytes=0)
    assert (blocks_r, warps_r) == (2, 16)
    assert occ_r == pytest.approx(0.25)

    # Shared memory limited: 49152B/block -> 2 blocks in 102400B
    blocks_s, _, occ_s = compute_sm_occupancy(threads_per_block=256, regs_per_thread=16, smem_per_block_bytes=49152)
    assert blocks_s == 2 and occ_s == pytest.approx(0.25)


def test_warp_divergence_coalescing_and_bank_conflicts():
    assert warp_simt_efficiency([0] * 32) == pytest.approx(1.0)
    assert warp_simt_efficiency([0] * 16 + [1] * 16) == pytest.approx(0.5)
    assert warp_simt_efficiency([i % 4 for i in range(32)]) == pytest.approx(0.25)

    # Coalesced: 32 threads reading consecutive 4-byte floats starting at 0 -> 128B -> 1 transaction!
    coalesced_addrs = [4 * t for t in range(32)]
    assert count_global_mem_transactions(coalesced_addrs, cache_line_bytes=128) == 1

    # Strided: 32 threads reading column of matrix with stride 1024 bytes -> 32 separate 128B transactions!
    strided_addrs = [1024 * t for t in range(32)]
    assert count_global_mem_transactions(strided_addrs, cache_line_bytes=128) == 32

    # Bank conflicts:
    assert count_smem_bank_replay(list(range(32)), num_banks=32) == 1  # conflict-free
    assert count_smem_bank_replay([7] * 32, num_banks=32) == 1        # hardware broadcast!
    assert count_smem_bank_replay([t * 32 for t in range(32)], num_banks=32) == 32  # 32-way conflict!
    # Stride +1 padding fix: row-major 32x33 matrix column access -> indices t * 33 -> all map to distinct banks!
    assert count_smem_bank_replay([t * 33 for t in range(32)], num_banks=32) == 1


def test_tensor_core_alignment():
    assert tensor_core_padded_dim(50257, alignment=64) == 50304
    assert tensor_core_padded_dim(4096, alignment=16) == 4096
    eff = tensor_core_compute_efficiency(16, 16, 16, alignment=16)
    assert eff == pytest.approx(1.0)
    eff_unaligned = tensor_core_compute_efficiency(17, 16, 16, alignment=16)
    assert eff_unaligned == pytest.approx(17 / 32)
