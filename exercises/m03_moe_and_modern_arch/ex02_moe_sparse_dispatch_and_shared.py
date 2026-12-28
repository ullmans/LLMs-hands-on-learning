"""
תרגיל 03.2 — MoE Sparse Dispatch, Capacity Factor, Token Dropping ו-Shared Experts
===================================================================================

1. מטרת התרגיל והוראות ביצוע:
   במימוש MoE אמיתי לא מריצים כל מומחה על כל הטוקנים — אוספים (Gather) עבור כל מומחה
   רק את הטוקנים שנותבו אליו, מעבירים אותם ב-SwiGLU של המומחה, ומפזרים חזרה (Scatter-Add)
   כפול משקל הניתוב. בנוסף, במודלים כמו DeepSeek-MoE קיימים **Shared Experts** שתמיד פעילים.
   בתרגיל זה תממש ב-PyTorch:
   - `MoELayerWithSharedExperts`:
     - אוסף טוקנים לפי `indices` (Token-choice sparse dispatch).
     - תומך ב-`capacity_factor` אופציונלי: אם `capacity = ceil(capacity_factor * N * K / E)`
       קטן ממספר הטוקנים שנותבו למומחה, הטוקנים העודפים מעבר לקיבולת נזרקים (Token Dropping)!
     - מוסיף את הפלט של `num_shared_experts` (מומחים שפעילים על כל טוקן).
     - מוודא שכל הגרדיאנטים זורמים נקי אחורה גם לשער וגם למומחים.

2. חומרי למידה ורענון מקדימים:
   - "GShard: Scaling Giant Models with Conditional Computation" (Lepikhin et al., 2020 — Capacity Factor).
   - "DeepSeekMoE: Towards Ultimate Expert Specialization" (Dai et al., 2024 — Fine-grained & Shared Experts).
   - Dropless MoE (MegaBlocks / Scatter-Gather dispatch).

3. חוזה מימדים (Shape Contract):
   - `MoELayerWithSharedExperts.forward(x, capacity_factor=None)`:
     `x: (B, T, D)` -> `(out: (B, T, D), aux_loss: scalar Tensor)`

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m03_moe_and_modern_arch/test_ex02_moe_sparse_dispatch_and_shared.py`
   - שאלות לראיון:
     1) מה קורה לטוקן שכל המומחים שלו חרגו מה-Capacity (Token Dropping), ולמה Residual Connection מציל אותו?
     2) למה DeepSeek משתמשים בהרבה מומחים קטנים ("Fine-grained") + Shared Experts?
     3) איך מפעילים `Grouped GEMM` על GPU כדי להריץ את כל המומחים במקביל בלי לולאת `for`?
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from exercises.m03_moe_and_modern_arch.ex01_moe_routing_and_balancing import (
    load_balancing_aux_loss,
    topk_router,
)


class ExpertSwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class MoELayerWithSharedExperts(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff_expert: int,
        num_routed_experts: int,
        top_k: int,
        num_shared_experts: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_routed_experts = num_routed_experts
        self.top_k = top_k
        self.num_shared_experts = num_shared_experts

        self.router_weight = nn.Parameter(torch.randn(d_model, num_routed_experts) * (d_model ** -0.5))
        self.routed_experts = nn.ModuleList(
            [ExpertSwiGLU(d_model, d_ff_expert) for _ in range(num_routed_experts)]
        )
        self.shared_experts = nn.ModuleList(
            [ExpertSwiGLU(d_model, d_ff_expert) for _ in range(num_shared_experts)]
        )

    def forward(
        self,
        x: torch.Tensor,
        capacity_factor: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, T, D)
        1. Flatten x to (N, D) where N = B * T.
        2. Route with topk_router -> weights (N, K), indices (N, K), probs (N, E).
        3. Compute aux_loss = load_balancing_aux_loss(probs, indices, num_routed_experts).
        4. Sparse dispatch: for each expert e, gather assigned tokens (truncating to `capacity`
           if capacity_factor is not None, where capacity = ceil(capacity_factor * N * K / E)),
           run expert e on those tokens, multiply by routing weights, and scatter-add into output.
        5. Add outputs of all shared_experts(x_flat).
        6. Reshape back to (B, T, D) and return (out, aux_loss).
        """
        # TODO 1: Implement sparse MoE dispatch with optional capacity truncation + shared experts
        raise NotImplementedError("TODO 1: Implement MoELayerWithSharedExperts.forward")
