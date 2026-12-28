"""
תרגיל 04.2 — AdamW מאפס, Gradient Clipping, Cosine Warmup ו-Gradient Accumulation מדויק
=============================================================================================

1. מטרת התרגיל והוראות ביצוע:
   פרטים "קטנים" בלופ האימון מבדילים בין אימון מתבדר לאימון יציב.
   בתרגיל זה תממש ב-NumPy:
   - `AdamWScratch`: מומנט ראשון `m`, מומנט שני `v`, תיקון הטיה (Bias Correction),
     ו-**Decoupled Weight Decay** (חיסור `lr * weight_decay * w` ישירות מהמשקל ולא מהגרדיאנט).
   - `clip_grad_norm_`: חיתוך גרדיאנטים לפי הנורמה הגלובלית (Global L2 Norm) על פני כל המטריצות.
   - `cosine_warmup_lr`: עקומת קצב למידה סטנדרטית (Linear Warmup + Cosine Decay ל-`min_lr`).
   - `accumulate_token_weighted_gradients`: הדגמה של באג נפוץ ב-Gradient Accumulation —
     כאשר למיקרו-באצ'ים יש מספר שונה של טוקנים תקפים (`valid_tokens`), ממוצע פשוט
     של המיקרו-באצ'ים שגוי; יש לשקלל לפי מספר הטוקנים התקפים הכולל!

2. חומרי למידה ורענון מקדימים:
   - "Decoupled Weight Decay Regularization" (Loshchilov & Hutter, 2019 — AdamW).
   - "Fixing Gradient Accumulation in Hugging Face / LLM Trainers" (Weighted loss per valid token).
   - "On the Difficulty of Training Recurrent Neural Networks" (Pascanu et al. — Gradient Norm Clipping).

3. חוזה מימדים / ממשק:
   - `AdamWScratch.step(params, grads)`: מעדכן `params` in-place.
   - `clip_grad_norm_(grads, max_norm)`: מעדכן `grads` in-place ומחזיר `total_norm: float`.
   - `accumulate_token_weighted_gradients(micro_batches, loss_and_grad_fn)`:
     מחזיר `(total_mean_loss: float, accumulated_grads: list[np.ndarray])`.

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m04_training_and_post_training/test_ex02_optimizers_and_training_tricks.py`
   - שאלות לראיון:
     1) מה ההבדל המתמטי בין L2 Regularization בתוך Adam רגיל לבין Decoupled Weight Decay ב-AdamW?
     2) למה מחשבים Global Norm על פני *כל* הפרמטרים יחד ולא חותכים כל שכבה בנפרד?
     3) מדוע ממוצע נאיבי של Gradient Accumulation על פני מיקרו-באצ'ים באורך משתנה מטה את האימון?
"""

from __future__ import annotations
from typing import Callable
import math
import numpy as np


class AdamWScratch:
    def __init__(
        self,
        param_shapes: list[tuple[int, ...]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = [np.zeros(s, dtype=np.float64) for s in param_shapes]
        self.v = [np.zeros(s, dtype=np.float64) for s in param_shapes]

    def step(self, params: list[np.ndarray], grads: list[np.ndarray]) -> None:
        """
        עדכון AdamW (in-place על `params`):
          t += 1
          עבור כל (p, g, m_i, v_i):
            1. Decoupled weight decay: p *= (1 - lr * weight_decay)
            2. m_i = beta1 * m_i + (1 - beta1) * g
            3. v_i = beta2 * v_i + (1 - beta2) * (g ** 2)
            4. m_hat = m_i / (1 - beta1 ** t)
            5. v_hat = v_i / (1 - beta2 ** t)
            6. p -= lr * m_hat / (sqrt(v_hat) + eps)
        """
        # TODO 1: Implement AdamW update step in-place
        raise NotImplementedError("TODO 1: Implement AdamWScratch.step")


def clip_grad_norm_(grads: list[np.ndarray], max_norm: float) -> float:
    """
    חיתוך גרדיאנטים לפי Global L2 Norm:
      total_norm = sqrt(sum_i sum(g_i ** 2))
      אם total_norm > max_norm: כופלים כל g_i ב-(max_norm / (total_norm + 1e-6)).
    מחזיר את total_norm (לפני החיתוך).
    """
    # TODO 2: Compute global L2 norm and scale grads in-place if needed
    raise NotImplementedError("TODO 2: Implement clip_grad_norm_")


def cosine_warmup_lr(
    step: int,
    warmup_steps: int,
    max_steps: int,
    max_lr: float,
    min_lr: float = 0.0,
) -> float:
    """
    עקומת LR תקנית:
    - עבור step < warmup_steps: עלייה לינארית מ-0 ל-max_lr: max_lr * (step + 1) / warmup_steps
    - עבור step >= max_steps: החזר min_lr
    - בין לבין: דעיכת Cosine חלקה מ-max_lr ל-min_lr.
    """
    # TODO 3: Implement linear warmup + cosine decay schedule
    raise NotImplementedError("TODO 3: Implement cosine_warmup_lr")


def accumulate_token_weighted_gradients(
    micro_batches: list[tuple[np.ndarray, np.ndarray]],
    loss_and_grad_fn: Callable[[np.ndarray, np.ndarray], tuple[float, int, list[np.ndarray]]],
) -> tuple[float, list[np.ndarray]]:
    """
    צבירת גרדיאנטים מדויקת על פני מיקרו-באצ'ים בעלי מספר טוקנים תקפים שונה!
    `loss_and_grad_fn(x, targets)` מחזיר עבור מיקרו-באץ' בודד:
      (mean_loss_on_valid_tokens, num_valid_tokens, grads_from_mean_loss)
    יש להחזיר (global_mean_loss, global_accumulated_grads) השקולים לחישוב על כל הטוקנים בבאץ' אחד.
    """
    # TODO 4: Accumulate sum of (loss * n_tokens) and (grad * n_tokens), then divide by total_valid_tokens
    raise NotImplementedError("TODO 4: Implement accumulate_token_weighted_gradients")
