import numpy as np

from exercises.m05_inference_and_optimizations.ex03_decoding_and_speculative import (
    sample_from_logits,
    speculative_decoding_step,
)


def test_sampling_filters():
    rng = np.random.default_rng(0)
    logits = np.array([10.0, 9.0, 1.0, -5.0, -10.0])

    # Greedy
    assert sample_from_logits(logits, rng, temperature=0.0) == 0

    # Top-k = 2 should never sample index >= 2
    samples = {sample_from_logits(logits, rng, temperature=1.0, top_k=2) for _ in range(50)}
    assert samples.issubset({0, 1}), f"Top-k=2 sampled out-of-set tokens: {samples}"

    # Min-p = 0.5 against max prob filters out low-prob tail
    samples_minp = {sample_from_logits(np.array([5.0, 4.8, 0.0, -5.0]), rng, temperature=1.0, min_p=0.5) for _ in range(50)}
    assert samples_minp.issubset({0, 1}), f"Min-p failed to prune tail: {samples_minp}"


def test_speculative_decoding_preserves_target_distribution():
    """
    Verify statistically that speculative decoding samples the EXACT target distribution,
    even when the draft distribution is noticeably skewed!
    """
    rng = np.random.default_rng(123)
    V = 4
    q_dist = np.array([0.70, 0.20, 0.05, 0.05])
    p_dist = np.array([0.20, 0.30, 0.35, 0.15])

    def draft_fn(ids):
        return q_dist

    def target_fn(ids):
        # Return (gamma + 1, V) where every position has target distribution p_dist
        # ids length = prefix(1) + gamma -> return shape (len(ids), V) or (gamma+1, V);
        # prefix len is 1 so len(ids) == gamma + 1
        return np.tile(p_dist, (len(ids), 1))

    counts = np.zeros(V, dtype=np.int64)
    n_trials = 6000
    for _ in range(n_trials):
        accepted = speculative_decoding_step([0], draft_fn, target_fn, gamma=3, rng=rng)
        assert 1 <= len(accepted) <= 4
        # First emitted token in any i.i.d. step must follow p_dist!
        counts[accepted[0]] += 1

    empirical = counts / counts.sum()
    np.testing.assert_allclose(
        empirical,
        p_dist,
        atol=0.025,
        err_msg=f"Speculative decoding altered target distribution! empirical={empirical}, target={p_dist}",
    )
