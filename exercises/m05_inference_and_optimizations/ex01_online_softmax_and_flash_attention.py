r"""
תרגיל 05.1 — Online Softmax, FlashAttention-2 (Tiled Forward) ו-Recomputation Backward
=========================================================================================

1. מטרת התרגיל והוראות ביצוע:
   SDPA רגיל כותב מטריצת $S, P \in \mathbb{R}^{T \times T}$ ל-HBM האיטי, מה שהופך אותו ל-Memory-Bound
   ומגביל הקשר ארוך. **FlashAttention-2** שומר על $O(T)$ זיכרון בלבד ע"י חישוב בבלוקים (Tiles)
   תוך שימוש ב-**Online Softmax** ובמעבר אחורה ע"י **Recomputation** (שמירת `logsumexp` בלבד).
   בתרגיל זה תממש ב-NumPy:
   - `online_softmax_tiled(x, block_size)`: חישוב Softmax על וקטור/מטריצה במעבר אחד על בלוקים.
   - `flash_attention_2_forward(q, k, v, block_q, block_kv, causal)`:
     מעבר קדימה בחלוקה לבלוקי $B_r, B_c$ עם עדכון ו-rescaling של המצבר `O_i`,
     דילוג על בלוקים מוסתרים ב-Causal Mask, והחזרת `(out, logsumexp)`.
   - `flash_attention_backward_recompute(q, k, v, out, logsumexp, dout, block_q, block_kv, causal)`:
     מעבר אחורה בבלוקים שמשחזר את $P_{ij}$ מה-`logsumexp` (בלי לשמור מטריצת $T \times T$!)
     ומחשב `(dq, dk, dv)` בדיוק זהה ל-SDPA רגיל.

2. חומרי למידה ורענון מקדימים:
   - "Online normalizer calculation for softmax" (Milakov & Gimelshein, 2018).
   - "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness" (Dao et al., 2022).
   - "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning" (Dao, 2023).

3. חוזה מימדים (Shape Contract):
   - `q, k, v, dout`: `(B, H, T, d_h)`
   - `flash_attention_2_forward(...)`: מחזיר `(out: (B, H, T, d_h), logsumexp: (B, H, T))`
   - `flash_attention_backward_recompute(...)`: מחזיר `(dq, dk, dv)` בצורת `(B, H, T, d_h)`

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m05_inference_and_optimizations/test_ex01_online_softmax_and_flash_attention.py`
   - שאלות לראיון:
     1) למה FlashAttention מחזיר בדיוק את אותה תוצאה מתמטית כמו Attention רגיל (Exact, לא קירוב) ועדיין מהיר פי 2–4?
     2) למה במעבר אחורה של FlashAttention שומרים רק את וקטור ה-`logsumexp` בגודל $O(T)$ במקום את מטריצת ה-$P$ בגודל $O(T^2)$?
     3) איך הטריק $D_i = \text{rowsum}(dO_i \odot O_i)$ חוסך חישוב תלות רוחבית של Softmax בזמן ה-backward?
"""

from __future__ import annotations
import numpy as np


def online_softmax_tiled(x: np.ndarray, block_size: int = 4) -> np.ndarray:
    """
    חישוב Softmax לאורך הציר האחרון של מטריצה 2D (N, D) באמצעות זרימת בלוקים:
    מעבר 1 על בלוקים בגודל block_size לחישוב m (running max) ו-l (rescaled sum of exp),
    ומעבר 2 לנרמול exp(x - m) / l.
    """
    # TODO 1: Implement tiled online softmax along axis=-1 for 2D array
    raise NotImplementedError("TODO 1: Implement online_softmax_tiled")


def flash_attention_2_forward(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    block_q: int = 4,
    block_kv: int = 4,
    causal: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    FlashAttention-2 Tiled Forward Pass (simulated in NumPy):
    q, k, v: (B, H, T, d_h)
    Returns:
      out:       (B, H, T, d_h)
      logsumexp: (B, H, T) where L_i = m_i + log(l_i) for each query row.
    """
    # TODO 2: Implement outer loop over Q tiles, inner loop over KV tiles (skip masked tiles if causal),
    # rescale running accumulator O_i and l_i, normalize at end of Q tile, and store logsumexp L_i.
    raise NotImplementedError("TODO 2: Implement flash_attention_2_forward")


def flash_attention_backward_recompute(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    out: np.ndarray,
    logsumexp: np.ndarray,
    dout: np.ndarray,
    block_q: int = 4,
    block_kv: int = 4,
    causal: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    FlashAttention Backward Pass via Tiled Recomputation (no full T x T matrix materialized!):
    Precompute D = sum(dout * out, axis=-1) -> (B, H, T).
    For each tile pair (i, j), recompute S_ij and P_ij = exp(S_ij - L_i),
    then accumulate dV_j, dP_ij, dS_ij = P_ij * (dP_ij - D_i), dQ_i, dK_j.
    Returns: (dq, dk, dv)
    """
    # TODO 3: Implement tiled FlashAttention backward with on-the-fly recomputation from logsumexp
    raise NotImplementedError("TODO 3: Implement flash_attention_backward_recompute")
