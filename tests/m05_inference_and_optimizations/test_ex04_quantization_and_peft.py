import numpy as np
import torch

from exercises.m05_inference_and_optimizations.ex04_quantization_and_peft import (
    DoRALinear,
    LoRALinear,
    STERound,
    dequantize_absmax_int8,
    dequantize_groupwise_uint4,
    quantize_absmax_int8,
    quantize_groupwise_uint4,
)


def test_int8_and_groupwise_uint4_quantization():
    rng = np.random.default_rng(10)
    w = rng.normal(size=(4, 64))
    # Inject a big outlier in group 0 to test group-wise isolation
    w[0, 0] = 25.0

    wq8, s8 = quantize_absmax_int8(w)
    assert wq8.dtype == np.int8 and s8.shape == (4, 1)
    w_rec8 = dequantize_absmax_int8(wq8, s8)
    # Row 1 (no outlier) should have very small error
    assert np.max(np.abs(w[1] - w_rec8[1])) < 0.03

    wq4, s4, z4 = quantize_groupwise_uint4(w, group_size=16)
    assert wq4.dtype == np.uint8 and wq4.shape == (4, 4, 16)
    assert int(wq4.min()) >= 0 and int(wq4.max()) <= 15
    w_rec4 = dequantize_groupwise_uint4(wq4, s4, z4)
    assert w_rec4.shape == (4, 64)
    # Group 1 of row 0 (unaffected by outlier at index 0) must stay accurate!
    assert np.mean(np.abs(w[0, 16:32] - w_rec4[0, 16:32])) < 0.15


def test_ste_lora_and_dora():
    x = torch.tensor([1.2, 2.7, -0.4], requires_grad=True)
    y = STERound.apply(x)
    torch.testing.assert_close(y, torch.tensor([1.0, 3.0, -0.0]))
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones(3), msg="STE backward must pass gradient as identity")

    torch.manual_seed(0)
    lora = LoRALinear(16, 12, r=4, alpha=8.0)
    assert not lora.base.weight.requires_grad, "Base weight in LoRA must be frozen"
    inp = torch.randn(2, 5, 16)
    # Initially B == 0 -> LoRA output equals base output exactly!
    torch.testing.assert_close(lora(inp), lora.base(inp), msg="LoRA with B=0 must equal base linear initially")

    # Simulate non-zero B and test weight merging equivalence
    with torch.no_grad():
        lora.lora_B.normal_(0.0, 0.1)
    out_unmerged = lora(inp).detach()
    lora.merge_weights()
    out_merged = lora(inp).detach()
    torch.testing.assert_close(out_unmerged, out_merged, msg="Merged LoRA output mismatch")

    dora = DoRALinear(16, 12, r=4, alpha=8.0)
    assert not dora.base.weight.requires_grad
    # Initially B == 0 and m == ||W|| -> DoRA output equals base output!
    torch.testing.assert_close(dora(inp), dora.base(inp), msg="DoRA with B=0 must equal base linear initially")
    dora(inp).sum().backward()
    assert dora.m.grad is not None and dora.lora_B.grad is not None
