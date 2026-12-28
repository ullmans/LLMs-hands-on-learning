import math
import torch
import torch.nn.functional as F

from exercises.m04_training_and_post_training.ex03_post_training_sft_dpo_grpo import (
    compute_perplexity,
    dpo_loss,
    grpo_loss,
    sequence_logprobs,
    sft_masked_loss,
    unbiased_pass_at_k,
)


def test_sft_masked_loss_and_sequence_logprobs():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 10, requires_grad=True)
    # Prompt tokens masked with -100; only last 2 tokens are assistant response
    labels = torch.tensor([[-100, -100, -100, 3, 7], [-100, -100, 1, 4, -100]])

    loss = sft_masked_loss(logits, labels, ignore_index=-100)
    ref_loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, 10), labels[:, 1:].reshape(-1), ignore_index=-100)
    torch.testing.assert_close(loss, ref_loss, msg="SFT masked loss mismatch")

    seq_lp = sequence_logprobs(logits, labels, ignore_index=-100)
    assert seq_lp.shape == (2,), f"Expected shape (2,), got {seq_lp.shape}"
    # Average over total valid tokens (2 + 2 = 4) must equal -sft_loss
    torch.testing.assert_close(-seq_lp.sum() / 4.0, loss, msg="sequence_logprobs inconsistent with sft_masked_loss")


def test_dpo_loss():
    pi_w = torch.tensor([-1.0, -2.0], requires_grad=True)
    pi_l = torch.tensor([-3.0, -4.0], requires_grad=True)
    ref_w = torch.tensor([-2.0, -2.5])
    ref_l = torch.tensor([-2.0, -2.5])

    loss, rw, rl = dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.1)
    assert loss.ndim == 0 and loss.item() > 0.0
    assert torch.all(rw > rl), "Chosen implicit rewards should exceed rejected when policy prefers chosen over ref"
    loss.backward()
    assert pi_w.grad is not None and torch.all(pi_w.grad < 0), "DPO must push policy chosen logp up (negative grad)"
    assert pi_l.grad is not None and torch.all(pi_l.grad > 0), "DPO must push policy rejected logp down (positive grad)"


def test_grpo_loss_and_metrics():
    torch.manual_seed(3)
    B, G, T = 2, 4, 6
    log_probs = torch.randn(B, G, T, requires_grad=True)
    old_log_probs = log_probs.detach().clone()
    ref_log_probs = torch.randn(B, G, T)
    rewards = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    mask = torch.ones(B, G, T)
    mask[:, :, -1] = 0.0  # mask final pad token

    loss = grpo_loss(log_probs, old_log_probs, ref_log_probs, rewards, mask, clip_eps=0.2, kl_beta=0.05)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert log_probs.grad is not None
    # Masked pad token must have zero gradient!
    torch.testing.assert_close(log_probs.grad[:, :, -1], torch.zeros(B, G), msg="Masked tokens must get zero GRPO grad")

    # Zero-variance group edge case (all rewards equal -> no NaNs!)
    loss_same = grpo_loss(
        log_probs.detach().requires_grad_(True),
        old_log_probs,
        ref_log_probs,
        torch.ones(B, G),
        mask,
    )
    assert torch.isfinite(loss_same), "GRPO produced NaN when all rewards in a group were identical"

    assert math.isclose(compute_perplexity(math.log(5.0)), 5.0, rel_tol=1e-9)
    assert math.isclose(unbiased_pass_at_k(n=10, c=0, k=3), 0.0)
    assert math.isclose(unbiased_pass_at_k(n=10, c=8, k=3), 1.0)
    # 1 - C(5, 2)/C(10, 2) = 1 - 10/45 = 35/45
    assert math.isclose(unbiased_pass_at_k(n=10, c=5, k=2), 35.0 / 45.0, rel_tol=1e-9)
