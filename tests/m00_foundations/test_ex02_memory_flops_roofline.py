import math
import pytest

from exercises.m00_foundations.ex02_memory_flops_roofline import (
    LlamaModelConfig,
    arithmetic_intensity,
    chinchilla_optimal_split,
    compute_mfu,
    count_parameters,
    is_compute_bound,
    kv_cache_bytes,
    training_flops_approx,
    training_static_memory_bytes,
)


def test_count_parameters():
    cfg = LlamaModelConfig(
        vocab_size=1000,
        hidden_size=128,
        intermediate_size=384,
        num_layers=4,
        num_q_heads=4,
        num_kv_heads=2,
        tie_word_embeddings=False,
    )
    # Per layer:
    # Q: 128*128, K: 128*64, V: 128*64, O: 128*128 -> 49152
    # SwiGLU: 3 * 128 * 384 -> 147456
    # Norms: 2 * 128 = 256
    # Total per layer = 196864; 4 layers = 787456
    # Emb + LM head + final norm = 1000*128 + 1000*128 + 128 = 256128
    assert count_parameters(cfg) == 787456 + 256128

    cfg_tied = LlamaModelConfig(
        vocab_size=1000,
        hidden_size=128,
        intermediate_size=384,
        num_layers=4,
        num_q_heads=4,
        num_kv_heads=2,
        tie_word_embeddings=True,
    )
    assert count_parameters(cfg_tied) == count_parameters(cfg) - 1000 * 128


def test_memory_and_kv_cache():
    assert training_static_memory_bytes(1_000_000, mixed_precision_adamw=True) == 16_000_000
    assert training_static_memory_bytes(1_000_000, mixed_precision_adamw=False) == 16_000_000

    cfg = LlamaModelConfig(
        vocab_size=32000,
        hidden_size=4096,
        intermediate_size=11008,
        num_layers=32,
        num_q_heads=32,
        num_kv_heads=8,
    )
    # 2 * 32 layers * 1 batch * 1024 seq * 8 kv_heads * 128 head_dim * 2 bytes = 134,217,728 bytes (128 MiB)
    assert kv_cache_bytes(cfg, batch_size=1, seq_len=1024, bytes_per_element=2) == 134_217_728


def test_flops_roofline_and_mfu():
    assert training_flops_approx(7_000_000_000, 1_000_000) == pytest.approx(6 * 7e9 * 1e6)
    assert arithmetic_intensity(1000.0, 10.0) == pytest.approx(100.0)

    # H100-like SXM5: ~989 TFLOPS BF16, ~3.35 TB/s -> ridge ~295 FLOPs/byte
    peak = 989e12
    bw = 3.35e12
    assert is_compute_bound(flops=500e12, bytes_moved=1e12, peak_flops_per_sec=peak, hbm_bandwidth_bytes_per_sec=bw) is True
    assert is_compute_bound(flops=10e12, bytes_moved=1e12, peak_flops_per_sec=peak, hbm_bandwidth_bytes_per_sec=bw) is False

    mfu = compute_mfu(num_params=7e9, tokens_per_sec=10_000, peak_hardware_flops_per_sec=989e12)
    assert mfu == pytest.approx((6 * 7e9 * 10_000) / 989e12)


def test_chinchilla_split():
    budget = 6.0 * (70e9) * (1.4e12)
    n_opt, d_opt = chinchilla_optimal_split(budget, tokens_per_param=20.0)
    assert n_opt == pytest.approx(70e9, rel=1e-6)
    assert d_opt == pytest.approx(1.4e12, rel=1e-6)
    assert math.isclose(6.0 * n_opt * d_opt, budget, rel_tol=1e-6)
