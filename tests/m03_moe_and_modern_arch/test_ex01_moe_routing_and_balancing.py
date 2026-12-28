import torch

from exercises.m03_moe_and_modern_arch.ex01_moe_routing_and_balancing import (
    load_balancing_aux_loss,
    router_z_loss,
    topk_router,
    update_aux_free_bias,
)


def test_topk_router_and_bias_separation():
    torch.manual_seed(0)
    N, D, E, K = 16, 8, 4, 2
    x = torch.randn(N, D)
    w = torch.randn(D, E)

    weights, indices, probs, logits = topk_router(x, w, top_k=K, normalize_weights=True)
    assert weights.shape == (N, K), f"weights shape mismatch: {weights.shape}"
    assert indices.shape == (N, K), f"indices shape mismatch: {indices.shape}"
    assert probs.shape == (N, E) and logits.shape == (N, E)
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(N), msg="Normalized top-k weights must sum to 1")

    # Bias should affect selection indices, NOT corrupt weight normalization or gather source (must gather from probs)
    huge_bias = torch.tensor([0.0, 0.0, 100.0, 100.0])
    w2, idx2, p2, _ = topk_router(x, w, top_k=K, normalize_weights=False, routing_bias=huge_bias)
    assert torch.all((idx2 == 2) | (idx2 == 3)), "routing_bias must steer expert selection"
    expected_unnorm = torch.gather(p2, dim=-1, index=idx2)
    torch.testing.assert_close(w2, expected_unnorm, msg="Weights must be gathered from probs, not probs + bias")


def test_aux_loss_and_z_loss_and_bias_update():
    N, E, K = 8, 4, 2
    # Perfectly uniform probs and assignments -> aux_loss == 1.0
    probs = torch.full((N, E), 1.0 / E, requires_grad=True)
    indices = torch.tensor([[0, 1], [2, 3], [0, 1], [2, 3], [0, 1], [2, 3], [0, 1], [2, 3]])
    loss = load_balancing_aux_loss(probs, indices, num_experts=E)
    assert abs(loss.item() - 1.0) < 1e-6, f"Uniform routing should give aux_loss=1.0, got {loss.item()}"
    loss.backward()
    assert probs.grad is not None, "Aux loss must backprop gradients into router probs"

    # Z-loss
    logits = torch.zeros(N, E, requires_grad=True)
    z = router_z_loss(logits)
    assert abs(z.item() - (torch.log(torch.tensor(float(E))) ** 2).item()) < 1e-5

    # Aux-free bias update: expert 0 overloaded, expert 3 underloaded
    bias = torch.zeros(E)
    skewed_idx = torch.zeros((8, 1), dtype=torch.long)  # all go to expert 0
    new_bias = update_aux_free_bias(bias, skewed_idx, num_experts=E, gamma=0.01)
    assert new_bias[0].item() < 0.0, "Overloaded expert bias must decrease"
    assert new_bias[3].item() > 0.0, "Underloaded expert bias must increase"
