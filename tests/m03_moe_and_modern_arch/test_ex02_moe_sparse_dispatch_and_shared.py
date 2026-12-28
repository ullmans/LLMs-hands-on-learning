import torch

from exercises.m03_moe_and_modern_arch.ex02_moe_sparse_dispatch_and_shared import (
    MoELayerWithSharedExperts,
)


def test_moe_sparse_dispatch_gradients_and_capacity():
    torch.manual_seed(7)
    moe = MoELayerWithSharedExperts(
        d_model=16,
        d_ff_expert=24,
        num_routed_experts=4,
        top_k=2,
        num_shared_experts=1,
    )
    x = torch.randn(2, 5, 16, requires_grad=True)

    out, aux_loss = moe(x, capacity_factor=None)
    assert out.shape == (2, 5, 16), f"MoE output shape mismatch: {out.shape}"
    assert aux_loss.ndim == 0 and aux_loss.item() > 0.0, "Expected scalar positive aux_loss"

    total_loss = out.pow(2).mean() + 0.01 * aux_loss
    total_loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all(), "Input gradient invalid"
    assert moe.router_weight.grad is not None and moe.router_weight.grad.abs().sum() > 0, (
        "Router weight received zero gradient"
    )
    shared_grad_sum = sum(p.grad.abs().sum().item() for p in moe.shared_experts.parameters() if p.grad is not None)
    assert shared_grad_sum > 0, "Shared experts received zero gradient"

    # With tiny capacity_factor, fewer tokens are processed -> output changes if any expert overflows
    out_capped, _ = moe(x.detach(), capacity_factor=0.5)
    assert out_capped.shape == (2, 5, 16)
    # Check deterministic matching when capacity is huge
    out_uncapped_2, _ = moe(x.detach(), capacity_factor=100.0)
    torch.testing.assert_close(out.detach(), out_uncapped_2, msg="Large capacity_factor should match dropless dispatch")
