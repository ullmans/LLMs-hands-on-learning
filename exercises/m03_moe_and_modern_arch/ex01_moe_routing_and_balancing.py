"""
תרגיל 03.1 — Mixture of Experts (MoE): Top-K Routing, Load Balancing ו-Aux-Loss-Free (DeepSeek-V3)
====================================================================================================

1. מטרת התרגיל והוראות ביצוע:
   ארכיטקטורות MoE (כמו Mixtral ו-DeepSeek-V3) מפעילות רק תת-קבוצה קטנה של פרמטרים
   לכל טוקן, וכך משיגות מודל גדול בעלות חישובית של מודל קטן. האתגר המרכזי הוא
   מניעת קריסת הניתוב (Routing Collapse) למומחה אחד בלבד.
   בתרגיל זה תממש ב-PyTorch:
   - `topk_router`: חישוב הסתברויות הניתוב, בחירת Top-K מומחים (כולל תמיכה ב-`routing_bias`
     שמשפיע *רק* על הבחירה ולא על המשקל עצמו — טריק DeepSeek-V3), ונרמול משקלי ה-Top-K.
   - `load_balancing_aux_loss`: פונקציית עזר סטנדרטית (Switch / Mixtral) המאזנת בין שכיחות
     הבחירה בפועל (`f_i`) לבין ההסתברות הממוצעת (`P_i`).
   - `router_z_loss`: ייצוב לוג'יטים של השער למניעת התבדרות ב-BF16.
   - `update_aux_free_bias`: עדכון ה-bias הדינמי ללא גרדיאנטים לפי חריגת העומס מהממוצע.

2. חומרי למידה ורענון מקדימים:
   - "Switch Transformers: Scaling to Trillion Parameter Models" (Fedus et al., 2021).
   - "Mixtral of Experts" (Mistral AI, 2024).
   - "ST-MoE: Designing Stable and Transferable Sparse Expert Models" (Zoph et al., 2022 — Router Z-loss).
   - "Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts" / DeepSeek-V3 Technical Report (2024).

3. חוזה מימדים (Shape Contract):
   - `x`: `(N_tokens, D)` (לאחר איחוד `(B, T, D) -> (B*T, D)`)
   - `router_weight`: `(D, E)` כאשר `E = num_experts`
   - `topk_router(...)`: מחזיר `(weights: (N, K), indices: (N, K), probs: (N, E), logits: (N, E))`
   - `load_balancing_aux_loss(probs: (N, E), indices: (N, K), num_experts: int)` -> סקלר Tensor

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m03_moe_and_modern_arch/test_ex01_moe_routing_and_balancing.py`
   - שאלות לראיון:
     1) למה `f_i` (אינדקס בדיד / argmax) אינו גזיר, ואיך מכפלת `f_i * P_i` בכל זאת מייצרת גרדיאנט שמוריד הסתברות של מומחה עמוס?
     2) למה הערך המינימלי של `E * sum(f_i * P_i)` (כאשר `sum(f_i) = 1` ו-`sum(P_i) = 1`) מתקבל בהתפלגות אחידה ושווה בדיוק ל-`1.0`?
     3) למה DeepSeek-V3 עברו ל-Aux-Loss-Free Balancing במקום Auxiliary Loss? (איזה ניגוד אינטרסים יש בין Cross-Entropy ל-Aux Loss?)
"""

from __future__ import annotations
import torch
import torch.nn.functional as F


def topk_router(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    top_k: int,
    normalize_weights: bool = True,
    routing_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    1. logits = x @ router_weight  -> (N, E)
    2. probs = softmax(logits, dim=-1)  -> (N, E)
    3. For expert selection ONLY: selection_scores = probs + routing_bias (if provided) else probs
    4. Select top_k indices from selection_scores: indices -> (N, K)
    5. Gather weights from `probs` (NOT from selection_scores!) at `indices`: weights -> (N, K)
    6. If normalize_weights: weights = weights / weights.sum(dim=-1, keepdim=True)
    Returns: (weights, indices, probs, logits)
    """
    # TODO 1: Implement Top-K routing with optional bias-assisted selection
    raise NotImplementedError("TODO 1: Implement topk_router")


def load_balancing_aux_loss(
    probs: torch.Tensor,
    indices: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """
    Switch / Mixtral auxiliary load balancing loss:
      P_i = mean over all tokens of probs[:, i]   (shape: (E,))
      f_i = count(indices == i) / (N * K)         (fraction of routing assignments to expert i; sums to 1.0)
      aux_loss = num_experts * sum_i(f_i * P_i)
    """
    # TODO 2: Compute f_i, P_i, and return num_experts * sum(f_i * P_i)
    raise NotImplementedError("TODO 2: Implement load_balancing_aux_loss")


def router_z_loss(logits: torch.Tensor) -> torch.Tensor:
    """
    ST-MoE Router Z-loss: mean(logsumexp(logits, dim=-1) ** 2)
    """
    # TODO 3: Compute router z-loss
    raise NotImplementedError("TODO 3: Implement router_z_loss")


@torch.no_grad()
def update_aux_free_bias(
    routing_bias: torch.Tensor,
    indices: torch.Tensor,
    num_experts: int,
    gamma: float = 1e-3,
) -> torch.Tensor:
    """
    עדכון Auxiliary-Loss-Free (סגנון DeepSeek-V3):
    חשב את כמות הטוקנים שנותבו לכל מומחה לעומת הממוצע הצפוי target = (N * K) / num_experts.
    עבור מומחה עם עומס יתר (count > target) הפחת gamma מ-routing_bias;
    עבור מומחה בתת-עומס (count < target) הוסף gamma ל-routing_bias.
    עדכן in-place (או החזר טנסור מעודכן).
    """
    # TODO 4: Update routing_bias using sign(target - count) * gamma
    raise NotImplementedError("TODO 4: Implement update_aux_free_bias")
