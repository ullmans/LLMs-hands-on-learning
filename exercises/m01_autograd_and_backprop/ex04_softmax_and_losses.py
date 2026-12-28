r"""
תרגיל 01.4 — Softmax יציב נומרית, Jacobian, Fused Cross-Entropy ו-Z-Loss
============================================================================

1. מטרת התרגיל והוראות ביצוע:
   המעבר מהלוג'יטים בסוף ה-LLM (`(B, T, V)`) להסתברויות ופונקציית ההפסד הוא נקודה
   רגישה ליציבות נומרית (Overflow של `exp`, Underflow של `log(0)`), והבנת ה-Jacobian
   של Softmax היא קריטית גם למימוש Attention Backward וגם ל-Cross-Entropy.
   בתרגיל זה תממש מאפס:
   - `log_sum_exp`: חישוב יציב נומרית של $\log \sum_i e^{x_i}$.
   - `softmax_forward` & `softmax_backward`: Softmax יציב ונגזרת ה-VJP שלו (`p * (dy - sum(p * dy))`).
   - `cross_entropy_forward_backward`: חישוב ממוזג (Fused) של Cross-Entropy כולל תמיכה
     ב-`ignore_index` (לדוגמה `-100` עבור טוקני Padding או Prompt ב-SFT), והחזרת `(loss, dlogits)`.
   - `z_loss_forward_backward`: קנס ה-Z-loss (`z_weight * mean(logsumexp(logits)^2)`) והגרדיאנט שלו.

2. חומרי למידה ורענון מקדימים:
   - Numerical Stability in Softmax & Log-Sum-Exp trick.
   - הגזירה של Softmax Jacobian: $\frac{\partial p_i}{\partial x_j} = p_i (\delta_{ij} - p_j)$.
   - "PaLM: Scaling Language Modeling with Pathways" (Chowdhery et al., 2022) — Auxiliary Z-loss.

3. חוזה מימדים (Shape Contract):
   - `softmax_forward(x, axis=-1)`: `(..., C)` -> `(..., C)`
   - `softmax_backward(dout, probs, axis=-1)`: `(..., C)` -> `(..., C)`
   - `cross_entropy_forward_backward(logits, targets, ignore_index=-100)`:
     `logits: (N, V)` או `(B, T, V)`, `targets: (N,)` או `(B, T)` -> `(loss: float, dlogits: same shape as logits)`
   - `z_loss_forward_backward(logits, z_weight)`:
     `logits: (..., V)` -> `(loss: float, dlogits: same shape as logits)`

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m01_autograd_and_backprop/test_ex04_softmax_and_losses.py`
   - שאלות לראיון:
     1) למה מחסרים `max(x)` לפני `exp(x)` ב-Softmax, והאם חיסור קבוע משנה את תוצאת ה-Softmax או ה-Log-Sum-Exp?
     2) למה מחשבים Cross-Entropy מתוך `logits` ישירות (Log-Softmax) ולא `log(softmax(logits))`?
     3) איך מפשטים את נגזרת Cross-Entropy ביחס ללוג'יטים ל-`(p - one_hot) / num_valid_tokens`, ומה תפקיד Z-loss באימון BF16?
"""

from __future__ import annotations
import numpy as np


def log_sum_exp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """
    חישוב יציב נומרית של log(sum(exp(x), axis=axis)).
    """
    # TODO 1: Implement numerically stable log_sum_exp
    raise NotImplementedError("TODO 1: Implement log_sum_exp")


def softmax_forward(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Softmax יציב נומרית לאורך ציר נתון.
    """
    # TODO 2: Implement numerically stable softmax
    raise NotImplementedError("TODO 2: Implement softmax_forward")


def softmax_backward(dout: np.ndarray, probs: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    העברת גרדיאנט אחורה דרך Softmax מבלי לבנות מטריצת Jacobian מפורשת:
    dx = probs * (dout - sum(dout * probs, axis=axis, keepdims=True))
    """
    # TODO 3: Implement Softmax VJP
    raise NotImplementedError("TODO 3: Implement softmax_backward")


def cross_entropy_forward_backward(
    logits: np.ndarray,
    targets: np.ndarray,
    ignore_index: int = -100,
) -> tuple[float, np.ndarray]:
    """
    חישוב Fused Cross-Entropy Loss (ממוצע על פני הטוקנים התקפים בלבד, כלומר targets != ignore_index)
    והגרדיאנט dlogits ביחס ללוג'יטים.
    תומך גם ב-logits בצורה (N, V) וגם בצורה (B, T, V) עם targets תואמים.
    אם כל הטוקנים הם ignore_index, החזר (0.0, zeros_like(logits)).
    """
    # TODO 4: Compute stable log_probs, masked mean loss, and exact dlogits
    raise NotImplementedError("TODO 4: Implement cross_entropy_forward_backward")


def z_loss_forward_backward(logits: np.ndarray, z_weight: float = 1e-4) -> tuple[float, np.ndarray]:
    """
    Auxiliary Z-loss: L_z = z_weight * mean(lse^2) כאשר lse = log_sum_exp(logits, axis=-1).
    מחזיר (loss_scalar, dlogits).
    """
    # TODO 5: Compute z_loss scalar and its gradient w.r.t. logits
    raise NotImplementedError("TODO 5: Implement z_loss_forward_backward")
