r"""
תרגיל 02.1 — Scaled Dot-Product Attention (Forward & Backward ידני) ומסכות
===========================================================================

1. מטרת התרגיל והוראות ביצוע:
   לב ליבו של ה-Transformer הוא חישוב הקשב:
   $\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$.
   כדי לשלוט במנגנון עד היסוד, תממש ב-NumPy:
   - `make_causal_mask(seq_len)`: מסכת חיבור (`0.0` לתאים מותרים, `-np.inf` לעתיד).
   - `make_sliding_window_mask(seq_len, window_size)`: מסכה סיבתית + חלון הזזה (SWA, כמו ב-Mistral/Gemma).
   - `sdpa_forward(q, k, v, attn_mask)`: מעבר קדימה כולל פקטור $1/\sqrt{d_k}$, מסכה, Softmax יציב והכפלה ב-$V$.
   - `sdpa_backward(dout, cache)`: מעבר אחורה ידני מלא שמחזיר `(dq, dk, dv)` דרך כפלי המטריצות ו-Softmax Jacobian.

2. חומרי למידה ורענון מקדימים:
   - "Attention Is All You Need" (Vaswani et al., 2017) — סעיף 3.2.1 (למה מחלקים ב-$\sqrt{d_k}$).
   - "Longformer" (Beltagy et al., 2020) / "Mistral 7B" (Jiang et al., 2023) — Sliding Window Attention.
   - גזירת מטריצות ב-Attention Backward: קשר בין `dP`, `dS` (אחרי Softmax backward), ו-`dQ, dK, dV`.

3. חוזה מימדים (Shape Contract):
   - `q`: `(B, H, T_q, d_k)`
   - `k`: `(B, H, T_k, d_k)`
   - `v`: `(B, H, T_k, d_v)`
   - `attn_mask` (אופציונלי): משודר (broadcastable) ל-`(B, H, T_q, T_k)` עם `0.0` או `-np.inf`.
   - פלט `sdpa_forward`: `(out: (B, H, T_q, d_v), cache: dict)`
   - פלט `sdpa_backward`: `(dq, dk, dv)` בצורות של `q, k, v`.

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m02_attention_and_transformer/test_ex01_sdpa_and_masking.py`
   - שאלות לראיון:
     1) אם כל רכיבי $Q$ ו-$K$ הם בלתי תלויים עם ממוצע 0 ושונות 1, מה השונות של $q \cdot k$ לפני ואחרי חלוקה ב-$\sqrt{d_k}$? ומה קורה ל-Softmax בלי החלוקה?
     2) מה הסיבוכיות בזמן ובזיכרון של SDPA סטנדרטי ביחס לאורך הרצף $T$?
     3) איך Sliding Window Attention משנה את השדה הרצפטיבי על פני $L$ שכבות (Effective Receptive Field)?
"""

from __future__ import annotations
import numpy as np


def make_causal_mask(seq_len: int) -> np.ndarray:
    """
    יוצר מסכה סיבתית בצורה (1, 1, seq_len, seq_len):
    0.0 עבור j <= i, ו--np.inf עבור j > i.
    """
    # TODO 1: Build additive causal mask of shape (1, 1, seq_len, seq_len)
    raise NotImplementedError("TODO 1: Implement make_causal_mask")


def make_sliding_window_mask(seq_len: int, window_size: int) -> np.ndarray:
    """
    מסכת Sliding Window סיבתית בצורה (1, 1, seq_len, seq_len):
    טוקן i רואה את טוקן j רק אם j <= i וגם (i - j) < window_size.
    תאים מותרים מקבלים 0.0 והשאר -np.inf.
    """
    # TODO 2: Build causal sliding-window additive mask
    raise NotImplementedError("TODO 2: Implement make_sliding_window_mask")


def sdpa_forward(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    attn_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Scaled Dot-Product Attention forward pass in NumPy.
    Returns (output, cache) where cache holds tensors needed for sdpa_backward.
    """
    # TODO 3: Compute scaled scores, add mask, stable softmax, and output @ V
    raise NotImplementedError("TODO 3: Implement sdpa_forward")


def sdpa_backward(dout: np.ndarray, cache: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Manual backward pass through SDPA.
    Returns (dq, dk, dv).
    """
    # TODO 4: Compute dv, dP, dScores (via Softmax backward), dq, and dk
    raise NotImplementedError("TODO 4: Implement sdpa_backward")
