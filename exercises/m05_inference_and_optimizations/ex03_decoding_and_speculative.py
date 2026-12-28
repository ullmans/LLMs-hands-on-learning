r"""
תרגיל 05.3 — אסטרטגיות דגימה (Top-K, Top-P, Min-P) ו-Speculative Decoding מדויק
======================================================================================

1. מטרת התרגיל והוראות ביצוע:
   שלב הדגימה משפיע דרמטית על איכות הפלט, ו-**Speculative Decoding** היא הטכניקה
   הקלאסית להאצת Decode מבלי לשנות אפילו במעט את התפלגות מודל המטרה (Lossless!).
   בתרגיל זה תממש ב-NumPy:
   - `filter_and_sample`: החלת Temperature, Top-K, Top-P (Nucleus) ו-Min-P על logits ודגימה.
   - `speculative_decoding_step`:
     1) מודל טיוטה (Draft) מייצר `gamma` טוקנים בזה אחר זה + הסתברויות `q_0..q_{gamma-1}`.
     2) מודל המטרה (Target) מריץ Forward **יחיד** על `prefix + draft_tokens` ומפיק `p_0..p_{gamma}`.
     3) ביצוע Rejection Sampling מדויק:
        לכל $i = 0 \dots \gamma - 1$, קבל את $x_i$ בהסתברות $\min(1, p_i(x_i) / q_i(x_i))$.
        בדחייה הראשונה, דגום טוקן חלופי מתוך $\text{norm}(\max(0, p_i - q_i))$ ועצור!
        אם כל $\gamma$ הטוקנים התקבלו, דגום טוקן בונוס מהתפלגות $p_\gamma$.

2. חומרי למידה ורענון מקדימים:
   - "The Curious Case of Neural Text Degeneration" (Holtzman et al., 2020 — Nucleus/Top-P Sampling).
   - "Fast Inference from Transformers via Speculative Decoding" (Leviathan et al., 2023) & Chen et al. (2023).
   - Turning Point / Min-P sampling.

3. חוזה מימדים / ממשק:
   - `logits`: `(V,)` float array.
   - `draft_fn(ids: list[int]) -> np.ndarray`: מחזיר הסתברויות `(V,)` לטוקן הבא.
   - `target_fn(ids: list[int]) -> np.ndarray`: מקבל רצף באורך `L + gamma`, מחזיר מטריצת הסתברויות `(gamma + 1, V)` עבור העמדות מ-`L-1` עד `L + gamma - 1`.

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m05_inference_and_optimizations/test_ex03_decoding_and_speculative.py`
   - שאלות לראיון:
     1) הוכח מדוע Rejection Sampling עם קבלה $\min(1, p/q)$ ושאריות $\text{norm}(\max(0, p - q))$ מפיק **בדיוק** את התפלגות המטרה $p(x)$!
     2) למה Speculative Decoding מאיץ Decode למרות שהוא מגדיל את כמות ה-FLOPs? (קשר למודל Roofline מתרגיל 00.2!)
     3) מה ההבדל בין Top-P ל-Min-P כשההתפלגות שטוחה מול חדה?
"""

from __future__ import annotations
from typing import Callable
import numpy as np


def sample_from_logits(
    logits: np.ndarray,
    rng: np.random.Generator,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    min_p: float | None = None,
) -> int:
    """
    דגימת טוקן יחיד מתוך וקטור logits (V,):
    - אם temperature == 0.0: החזר argmax(logits).
    - חלק ב-temperature.
    - החל Top-K (השאר רק k הגדולים ביותר).
    - החל Min-P (לאחר softmax, אפס הסתברויות שקטנות מ-min_p * max_prob, ונרמל).
    - החל Top-P / Nucleus (מיין מהגדול לקטן, השאר סט מינימלי שסכומו >= top_p, ונרמל).
    """
    # TODO 1: Implement temperature, top_k, min_p, top_p filtering and multinomial sampling
    raise NotImplementedError("TODO 1: Implement sample_from_logits")


def speculative_decoding_step(
    prefix_ids: list[int],
    draft_fn: Callable[[list[int]], np.ndarray],
    target_fn: Callable[[list[int]], np.ndarray],
    gamma: int,
    rng: np.random.Generator,
) -> list[int]:
    """
    צעד Speculative Decoding יחיד המפיק בין 1 ל-(gamma + 1) טוקנים חדשים
    לפי התפלגות המטרה המדויקת:
    1. Generate `gamma` draft tokens x_0..x_{gamma-1} autoregressively using `draft_fn`.
    2. Call `target_fn(prefix_ids + draft_tokens)` once to obtain `target_probs` of shape (gamma + 1, V).
    3. Verify sequentially with rejection sampling; on first rejection sample from norm(max(0, p_i - q_i)).
    4. If all `gamma` tokens are accepted, sample bonus token from `target_probs[gamma]`.
    Returns: list of accepted/new token IDs (length between 1 and gamma + 1).
    """
    # TODO 2: Implement draft loop, single target verification call, and exact rejection sampling
    raise NotImplementedError("TODO 2: Implement speculative_decoding_step")
