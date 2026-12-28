r"""
תרגיל 02.3 — קידודי מיקום: RoPE (קדימה/אחורה), NTK/YaRN Context Extension ו-ALiBi
====================================================================================

1. מטרת התרגיל והוראות ביצוע:
   ב-LLMs מודרניים (Llama, Mistral, Qwen, DeepSeek) מיקום הטוקנים מקודד דרך סיבוב
   מרחבי ישיר של $Q$ ו-$K$ (**RoPE**) או באמצעות הטיית מרחק לינארית ב-Attention (**ALiBi**).
   בתרגיל זה תממש ב-NumPy:
   - `precompute_rope_freqs`: חישוב טבלאות $\cos, \sin$ כולל תמיכה ב-Position Interpolation (`scaling_factor`)
     וחישוב בסיס תדר מוגדל בסגנון **NTK-aware scaling** (`ntk_scaled_base`).
   - `apply_rope_forward` & `apply_rope_backward`: סיבוב חצאי הווקטור (`x[..., :d/2], x[..., d/2:]`)
     והפיכת הסיבוב במעבר אחורה (`dQ, dK` דרך RoPE!).
   - `compute_alibi_slopes` & `make_alibi_bias`: חישוב שיפועי הראשים ההנדסיים ומטריצת ההטיה.

2. חומרי למידה ורענון מקדימים:
   - "RoFormer: Enhanced Transformer with Rotary Position Embedding" (Su et al., 2021).
   - "YaRN: Efficient Context Window Extension of Large Language Models" (Peng et al., 2023) & NTK-aware RoPE scaling.
   - "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation" (Press et al., 2021 — ALiBi).

3. חוזה מימדים (Shape Contract):
   - `precompute_rope_freqs(head_dim, max_seq_len, ...)`: מחזיר `(cos, sin)` בצורה `(max_seq_len, head_dim // 2)`.
   - `apply_rope_forward(x, cos, sin, positions=None)`:
     `x: (B, H, T, head_dim)`, `positions: (B, T)` או `None` (ברירת מחדל `0..T-1`) -> `(B, H, T, head_dim)`.
   - `apply_rope_backward(dout, cos, sin, positions=None)`: `(B, H, T, head_dim)` -> `(B, H, T, head_dim)`.
   - `make_alibi_bias(num_heads, seq_len)`: `(1, num_heads, seq_len, seq_len)`.

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m02_attention_and_transformer/test_ex03_positional_encodings_and_rope.py`
   - שאלות לראיון:
     1) הוכח מדוע המכפלה הסקלרית $\langle R_m q, R_n k \rangle$ תלויה אך ורק בהפרש המיקומים $(m - n)$ ולא במיקום המוחלט!
     2) למה ב-RoPE נורמת הווקטורים $\|q\|, \|k\|$ נשמרת (Orthogonal transformation), ואיך נראית המטריצה ההופכית במעבר אחורה?
     3) למה Position Interpolation לינארי דוחס תדרים גבוהים ופוגע ברזולוציה מקומית, ואיך NTK-aware / YaRN פותרים זאת?
"""

from __future__ import annotations
import numpy as np


def ntk_scaled_base(base: float, head_dim: int, original_max_len: int, target_max_len: int) -> float:
    """
    NTK-aware RoPE base scaling:
    base' = base * (alpha ** (head_dim / (head_dim - 2)))
    where alpha = target_max_len / original_max_len (if target_max_len <= original_max_len, return base).
    """
    # TODO 1: Compute NTK-scaled theta base
    raise NotImplementedError("TODO 1: Implement ntk_scaled_base")


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    base: float = 10000.0,
    scaling_factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    חישוב טבלאות cos ו-sin עבור RoPE (half-split convention):
    theta_i = base ** (-2 * i / head_dim) for i = 0 .. head_dim//2 - 1
    positions = np.arange(max_seq_len) / scaling_factor
    angles = outer(positions, theta) -> shape (max_seq_len, head_dim // 2)
    Returns (np.cos(angles), np.sin(angles)).
    """
    # TODO 2: Validate even head_dim and precompute (cos, sin)
    raise NotImplementedError("TODO 2: Implement precompute_rope_freqs")


def apply_rope_forward(
    x: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    positions: np.ndarray | None = None,
) -> np.ndarray:
    """
    סיבוב RoPE בסגנון half-split:
      x1 = x[..., :d/2], x2 = x[..., d/2:]
      out1 = x1 * cos - x2 * sin
      out2 = x1 * sin + x2 * cos
    x: (B, H, T, d_h)
    cos, sin: (max_seq_len, d_h // 2)
    positions: optional int array of shape (B, T) or (T,). If None, use [0, ..., T-1].
    """
    # TODO 3: Index cos/sin by positions, broadcast over (B, H, T, d_h//2), and apply rotation
    raise NotImplementedError("TODO 3: Implement apply_rope_forward")


def apply_rope_backward(
    dout: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    positions: np.ndarray | None = None,
) -> np.ndarray:
    """
    מעבר אחורה דרך RoPE (טרנספוזיציית מטריצת הסיבוב = סיבוב בזווית -theta).
    """
    # TODO 4: Implement exact inverse rotation for dout
    raise NotImplementedError("TODO 4: Implement apply_rope_backward")


def compute_alibi_slopes(num_heads: int) -> np.ndarray:
    """
    חישוב שיפועי ALiBi עבור H ראשים:
    אם H הוא חזקה של 2: m_k = 2 ** (-8 * k / H) עבור k = 1..H.
    (עבור חישוב כללי, ראה הנוסחה המלאה של Ofir Press עבור חזקות שאינן של 2, או התחל ממימוש כללי לשניהם).
    Returns: (num_heads,)
    """
    # TODO 5: Compute geometric ALiBi slopes (support powers of 2 and non-powers of 2)
    raise NotImplementedError("TODO 5: Implement compute_alibi_slopes")


def make_alibi_bias(num_heads: int, seq_len: int) -> np.ndarray:
    """
    בניית טנסור הטיית ALiBi סיבתית בצורה (1, num_heads, seq_len, seq_len):
    bias[:, h, i, j] = -slopes[h] * (i - j) עבור j <= i, ו--np.inf עבור j > i.
    """
    # TODO 6: Build causal ALiBi attention bias tensor
    raise NotImplementedError("TODO 6: Implement make_alibi_bias")
