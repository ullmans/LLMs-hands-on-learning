import math
import numpy as np
import torch

from exercises.m04_training_and_post_training.ex02_optimizers_and_training_tricks import (
    AdamWScratch,
    accumulate_token_weighted_gradients,
    clip_grad_norm_,
    cosine_warmup_lr,
)


def test_adamw_matches_pytorch():
    rng = np.random.default_rng(1)
    w_init = [rng.normal(size=(4, 3)), rng.normal(size=(3,))]
    g_seq = [[rng.normal(size=(4, 3)), rng.normal(size=(3,))] for _ in range(5)]

    # Custom AdamW
    w_custom = [w.copy() for w in w_init]
    opt_custom = AdamWScratch([w.shape for w in w_init], lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)

    # PyTorch AdamW
    w_torch = [torch.tensor(w, dtype=torch.float64, requires_grad=True) for w in w_init]
    opt_torch = torch.optim.AdamW(w_torch, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)

    for grads in g_seq:
        opt_custom.step(w_custom, grads)
        opt_torch.zero_grad()
        for wt, g in zip(w_torch, grads):
            wt.grad = torch.tensor(g, dtype=torch.float64)
        opt_torch.step()

    for wc, wt in zip(w_custom, w_torch):
        np.testing.assert_allclose(wc, wt.detach().numpy(), atol=1e-10, err_msg="AdamW step mismatch vs PyTorch AdamW")


def test_clip_grad_norm_and_schedule():
    grads = [np.array([3.0, 0.0]), np.array([0.0, 4.0])]  # global norm = 5.0
    total_norm = clip_grad_norm_(grads, max_norm=2.5)
    assert math.isclose(total_norm, 5.0, rel_tol=1e-9), f"Expected norm 5.0, got {total_norm}"
    new_norm = math.sqrt(sum(np.sum(g ** 2) for g in grads))
    assert math.isclose(new_norm, 2.5, rel_tol=1e-5), f"Clipped norm should be 2.5, got {new_norm}"

    assert math.isclose(cosine_warmup_lr(0, 10, 100, 1e-3, 1e-4), 1e-4)
    assert math.isclose(cosine_warmup_lr(9, 10, 100, 1e-3, 1e-4), 1e-3)
    assert math.isclose(cosine_warmup_lr(100, 10, 100, 1e-3, 1e-4), 1e-4)


def test_token_weighted_gradient_accumulation():
    # Linear regression toy problem with variable valid token counts:
    # Micro-batch 1 has 1 valid token; Micro-batch 2 has 9 valid tokens.
    w = np.array([2.0, -1.0])

    def loss_and_grad(x: np.ndarray, mask: np.ndarray):
        valid = mask > 0
        n_valid = int(np.sum(valid))
        preds = x @ w
        diffs = (preds - 1.0)[valid]
        loss = float(np.mean(diffs ** 2))
        grad = (2.0 / n_valid) * (x[valid].T @ diffs)
        return loss, n_valid, [grad]

    x1 = np.array([[1.0, 2.0], [99.0, 99.0]])
    m1 = np.array([1, 0])  # 1 valid token
    x2 = np.ones((9, 2)) * 0.5
    m2 = np.ones(9)        # 9 valid tokens

    # Full batch ground truth over all 10 valid tokens
    x_all = np.concatenate([x1, x2], axis=0)
    m_all = np.concatenate([m1, m2], axis=0)
    full_loss, _, full_grads = loss_and_grad(x_all, m_all)

    acc_loss, acc_grads = accumulate_token_weighted_gradients([(x1, m1), (x2, m2)], loss_and_grad)
    np.testing.assert_allclose(acc_loss, full_loss, atol=1e-12, err_msg="Token-weighted accumulated loss mismatch")
    np.testing.assert_allclose(
        acc_grads[0],
        full_grads[0],
        atol=1e-12,
        err_msg="Token-weighted accumulated gradient must equal single full-batch gradient",
    )
