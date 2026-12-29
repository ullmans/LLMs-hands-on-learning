"""
תרגיל 00.1 — מימדי טנסורים, Strides, Broadcasting, Einsum ו-Embeddings
========================================================================

1. מטרת התרגיל והוראות ביצוע:
   במימוש LLMs רוב הבאגים השקטים (silent bugs) נובעים מ-reshaping שגוי (ערבוב בין
   Batch/Seq/Head dims), מ-broadcasting לא מכוון, או מחוסר הבנה של איך טנסור יושב בזיכרון.
   בתרגיל זה תממש מאפס:
   - חישוב כתובת לינארית בזיכרון לפי strides של מערך row-major (`compute_flat_offset`).
   - חלוקה ואיחוד של ראשי Attention (`split_heads` / `merge_heads`) בצורה שמשמרת סדר טוקנים.
   - בדיקת תאימות broadcasting ידנית וחישוב צורת הפלט (`broadcast_shape`).
   - מכפלת Attention ופירוק/שחזור GQA באמצעות `np.einsum` (`batched_qkt_einsum`, `gqa_repeat_kv`).
   - טבלת Embedding ו-Weight Tying (`embedding_lookup_and_lm_head`).

2. חומרי למידה ורענון מקדימים:
   - NumPy Internals: Strides, Row-major (C-order) memory layout, `view` vs `copy`.
   - PyTorch Tensor Views: ההבדל בין `transpose`/`permute` (משנה strides בלבד) ל-`reshape`/`view`.
   - Einstein Summation (`np.einsum` / `torch.einsum`) — כתיבת מכפלות מטריצות מרובות-מימדים.
   - "Using the Output Embedding to Improve Language Models" (Press & Wolf, 2017) — Weight Tying.

3. חוזה מימדים (Shape Contract):
   - `split_heads(x, num_heads)`: `(B, T, D)` -> `(B, H, T, d_h)` כאשר `D = H * d_h`
   - `merge_heads(x)`: `(B, H, T, d_h)` -> `(B, T, H * d_h)`
   - `batched_qkt_einsum(q, k)`: `q: (B, H, T_q, d_h)`, `k: (B, H, T_k, d_h)` -> `(B, H, T_q, T_k)`
   - `gqa_repeat_kv(kv, num_q_heads)`: `(B, H_kv, T, d_h)` -> `(B, H_q, T, d_h)`
   - `embedding_lookup_and_lm_head(token_ids, emb_weight)`:
     `token_ids: (B, T)`, `emb_weight: (V, D)` -> `(x_emb: (B, T, D), logits: (B, T, V))`

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m00_foundations/test_ex01_shapes_strides_einsum.py`
   - שאלות לראיון:
     1) למה `x.transpose(1, 2).view(B, T, D)` נכשל ב-PyTorch בלי `.contiguous()`, ומה `reshape` עושה?
     2) למה ערבוב בין `(B, T, H, d_h)` לבין `(B, H, T, d_h)` ישירות דרך `reshape(B, H, T, d_h)` בלי `transpose` משחית את המידע בלי שגיאת ריצה?
     3) מה המשמעות בזיכרון של Weight Tying בין `tok_emb` ל-`lm_head` במודל עם אוצר מילים `V=128,256` ו-`D=4096`?
"""

from __future__ import annotations
import numpy as np
import math
from itertools import zip_longest


def compute_flat_offset(indices: tuple[int, ...], strides_elements: tuple[int, ...]) -> int:
    """
    חישוב ההיסט הלינארי (במספר איברים, לא בתים) עבור אינדקס רב-מימדי במערך C-contiguous/strided.
    """
   # TODO 1: Validate lengths match and compute sum(idx * stride)

    if len(indices) != len(strides_elements):
        raise ValueError("indices and strides must have the same length")
    return np.dot(indices, strides_elements)
    
    # raise NotImplementedError("TODO 1: Implement compute_flat_offset")


def row_major_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """
    חישוב ה-strides (במספר איברים) עבור shape נתון בסדר C-contiguous (row-major).
    לדוגמה: (2, 3, 4) -> (12, 4, 1). עבור shape ריק () -> ().
    """
    # TODO 2: Compute row-major element strides from shape
    # 2,3,4 --> 12,4,1
    if shape == ():
        return shape

    return tuple(math.prod(shape[i+1:]) for i in range(len(shape)))
    # i guess it's better to reverse 'shape' and then do it in O(n)

    # raise NotImplementedError("TODO 2: Implement row_major_strides")


def broadcast_shape(shape_a: tuple[int, ...], shape_b: tuple[int, ...]) -> tuple[int, ...]:
    """
    מימוש כללי ה-Broadcasting של NumPy/PyTorch:
    יישור מימדים מימין לשמאל, השוואת זוגות (d_a == d_b או שאחד מהם הוא 1).
    זרוק ValueError אם הצורות אינן תואמות ל-broadcasting.
    """
    # TODO 3: Implement broadcasting shape resolution and raise ValueError on mismatch

    arr = []
    for a, b in zip_longest(reversed(shape_a), reversed(shape_b), fillvalue=1):
        if a != b and a != 1 and b != 1:
            raise ValueError("shapes are not in the same size")
        arr.append(max(a, b))
    return tuple(reversed(arr))

    # raise NotImplementedError("TODO 3: Implement broadcast_shape")


def split_heads(x: np.ndarray, num_heads: int) -> np.ndarray:
    """
    פיצול מימד ה-embedding האחרון למספר ראשים כך שמימד הזמן T יישמר בתוך כל ראש.
    Input:  (B, T, D)
    Output: (B, num_heads, T, D // num_heads)
    """

    B, T, D = x.shape

    if D % num_heads != 0:
        raise ValueError ("can't split_heads of x")

    x = x.reshape(B, T, num_heads, D // num_heads)
    x = x.transpose(0, 2, 1, 3)
    return x


def merge_heads(x: np.ndarray) -> np.ndarray:
    """
    פעולה הופכית ל-split_heads: איחוד ראשי ה-Attention חזרה למימד D.
    Input:  (B, num_heads, T, d_h)
    Output: (B, T, num_heads * d_h)
    """
    # TODO 5: Transpose and reshape back to (B, T, D)

    B, nh, T, dh = x.shape

    x = x.transpose(0, 2, 1, 3)
    x = x.reshape(B, T, nh * dh)
    return x


def batched_qkt_einsum(q: np.ndarray, k: np.ndarray) -> np.ndarray:
    """
    חישוב מטריצת הדמיון Q @ K^T באמצעות np.einsum בלבד (ללא @ או np.matmul).
    q: (B, H, T_q, d_h)
    k: (B, H, T_k, d_h)
    Output: (B, H, T_q, T_k)
    """
    # TODO 6: Compute Q @ K^T with np.einsum
    return np.einsum("bhid, bhjd->bhij", q, k)


def gqa_repeat_kv(kv: np.ndarray, num_q_heads: int) -> np.ndarray:
    """
    הרחבת טנסור K או V במנגנון Grouped-Query Attention מ-H_kv ראשים ל-H_q ראשים,
    כך שכל קבוצת ראשי Q חולקת את אותו ראש KV (לדוגמה עבור 2 ראשי KV ו-4 ראשי Q: [k0, k0, k1, k1]).
    kv: (B, H_kv, T, d_h)
    Output: (B, num_q_heads, T, d_h)
    """
    # TODO 7: Validate num_q_heads % H_kv == 0 and expand KV heads accurately

    if not num_q_heads % kv.shape[1] == 0:
        raise ValueError ("can't implified Grouped-Query Attention")

    return np.repeat(kv, repeats = num_q_heads / kv.shape[1], axis = 1)

    # raise NotImplementedError("TODO 7: Implement gqa_repeat_kv")


def embedding_lookup_and_lm_head(
    token_ids: np.ndarray,
    emb_weight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    שליפת Embeddings של טוקנים והטלה חזרה למרחב אוצר המילים עם Weight Tying.
    token_ids:  (B, T) int array in [0, V)
    emb_weight: (V, D) float array
    Returns:
      x_emb:  (B, T, D)
      logits: (B, T, V) computed as x_emb @ emb_weight.T
    """
    # TODO 8: Gather embeddings and project to vocabulary logits using tied weights

        # x_emb = np.zeros((token_ids.shape[0], token_ids.shape[1], emb_weight.shape[1]))

        # for b in range(token_ids.shape[0]):
        #     for t in range(token_ids.shape[1]):
        #         x_emb[b, t] = emb_weight[token_ids[b, t]]

    x_emb = emb_weight[token_ids] # this kine does the same as the code above it, but cleaner

    # logits = x_emb @ emb_weight.T
    logits = np.einsum("btd, vd -> btv", x_emb, emb_weight) # another option  that do the same as the line above it

    return x_emb, logits