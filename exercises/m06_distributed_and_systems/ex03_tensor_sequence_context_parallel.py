"""
תרגיל 06.3 — Tensor Parallelism (Megatron-LM), Sequence Parallelism ו-Ring Attention
=======================================================================================

1. מטרת התרגיל והוראות ביצוע:
   כששכבה בודדת גדולה מדי או איטית מדי ל-GPU אחד, מפצלים את **תוך השכבה**
   על פני GPUs סמוכים עם NVLink מהיר (Tensor Parallelism), ואת אקטיבציות הרצף הארוך
   מפצלים בעזרת Sequence Parallelism ו-Ring Attention (Context Parallelism).
   בתרגיל זה תממש בסימולציה על CPU:
   - `tp_mlp_forward` & `tp_mlp_backward`:
     מימוש MLP של Megatron-LM:
       1) **ColumnParallelLinear**: מפצל את `W1` לאורך העמודות (`(D, D_ff // P)`), כך שכל Rank מחשב
          `GELU(x @ W1_r)` עצמאית — **אפס תקשורת בין השכבות!**
       2) **RowParallelLinear**: מפצל את `W2` לאורך השורות (`(D_ff // P, D)`), כך שכל Rank מחשב
          `h_r @ W2_r` ובסוף מבצעים **`AllReduce` יחיד** ב-Forward (ו-`AllReduce` יחיד על `dx` ב-Backward!).
   - `sequence_parallel_rmsnorm`: הדגמת Sequence Parallelism (פיצול הרצף לאורך `T` ב-RMSNorm,
     ואז `AllGather` לפני ה-ColumnParallelLinear ו-`ReduceScatter` אחרי ה-RowParallelLinear).
   - `ring_attention_forward`: **Context Parallelism / Ring Attention** — כל Rank מחזיק רק
     בלוק של `Q` באורך `T // P`, ומעביר בלוקי `(K, V)` בטבעת במשך `P` צעדים תוך עדכון
     Online Softmax — לקבלת תוצאה זהה לחלוטין ל-Attention מלא!

2. חומרי למידה ורענון מקדימים:
   - "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism" (Shoeybi et al., 2019).
   - "Reducing Activation Recomputation in Large Transformer Models" (Korthikanti et al., 2022 — Sequence Parallelism).
   - "Ring Attention with Blockwise Transformers for Near-Infinite Context" (Liu et al., 2023).

3. חוזה מימדים (Shape Contract):
   - `tp_mlp_forward(x: (B, T, D), w1_shards: list[(D, D_ff // P)], w2_shards: list[(D_ff // P, D)])` -> `(B, T, D)`
   - `ring_attention_forward(q_chunks, k_chunks, v_chunks, causal=True)`:
     כל chunk בצורה `(B, H, T_local, d_h)` -> מחזיר רשימה באורך `P` של `(B, H, T_local, d_h)`.

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m06_distributed_and_systems/test_ex03_tensor_sequence_context_parallel.py`
   - שאלות לראיון:
     1) למה ב-Megatron-LM שמים `ColumnParallel` ואחריו `RowParallel` (ולא להפך או שתי ColumnParallel)? כמה `AllReduce` זה חוסך?
     2) מה תפקיד `Sequence Parallelism`? (אילו אקטיבציות היו משוכפלות בכל GPU לפניו?)
     3) איך Ring Attention פותר הקשר של מיליון טוקנים שלא נכנסים בזיכרון של GPU בודד?
"""

from __future__ import annotations
import numpy as np

from exercises.m06_distributed_and_systems.ex01_collectives_and_alpha_beta import (
    all_gather,
    reduce_scatter,
    ring_all_reduce,
)


def _gelu_exact_approx(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * (x ** 3))
    th = np.tanh(u)
    y = 0.5 * x * (1.0 + th)
    du_dx = c * (1.0 + 3.0 * 0.044715 * (x ** 2))
    dy_dx = 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th ** 2) * du_dx
    return y, dy_dx


def tp_mlp_forward(
    x: np.ndarray,
    w1_shards: list[np.ndarray],
    w2_shards: list[np.ndarray],
) -> tuple[np.ndarray, dict]:
    """
    Megatron-style Tensor Parallel MLP:
      1. ColumnParallel: h_r = gelu(x @ w1_shard_r)   (no communication; nonlinear activation is elementwise!)
      2. RowParallel:    y_partial_r = h_r @ w2_shard_r
      3. AllReduce sum across ranks: y = sum_r y_partial_r
    Returns: (y, cache)
    """
    # TODO 1: Implement ColumnParallel -> elementwise GELU -> RowParallel -> AllReduce
    raise NotImplementedError("TODO 1: Implement tp_mlp_forward")


def tp_mlp_backward(dout: np.ndarray, cache: dict) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """
    Megatron Tensor Parallel MLP Backward:
      - Forward `AllReduce` -> Backward `Identity` (every rank starts with `dout`)
      - Backward through `RowParallel`: `dW2_r = h_r^T @ dout`, `dh_r = dout @ w2_shard_r^T`
      - Backward through `GELU`: `dz_r = dh_r * dgelu_r`
      - Backward through `ColumnParallel`: `dW1_r = x^T @ dz_r`, `dx_partial_r = dz_r @ w1_shard_r^T`
      - Forward `Identity (f)` -> Backward `AllReduce` on `dx_partial_r`!
    Returns: (dx, dW1_shards, dW2_shards)
    """
    # TODO 2: Implement TP MLP backward including AllReduce on dx_partial_r
    raise NotImplementedError("TODO 2: Implement tp_mlp_backward")


def sequence_parallel_tp_block(
    x_seq_shards: list[np.ndarray],
    rms_gamma: np.ndarray,
    w1_shards: list[np.ndarray],
    w2_shards: list[np.ndarray],
    eps: float = 1e-6,
) -> list[np.ndarray]:
    """
    Sequence Parallelism + Tensor Parallelism step:
      1. Each rank r holds a sequence chunk `x_r: (B, T_local, D)` and applies RMSNorm locally.
      2. `AllGather` along sequence dim (axis=1) -> every rank has full `(B, T, D)`.
      3. Run ColumnParallel + GELU + RowParallel locally -> `y_partial_r: (B, T, D)`.
      4. Instead of `AllReduce` followed by split, do `ReduceScatter` along sequence dim (axis=1)!
         Each rank gets `out_r: (B, T_local, D)` ready for the next Residual/RMSNorm!
    """
    # TODO 3: Implement SP RMSNorm -> AllGather(seq) -> TP MLP -> ReduceScatter(seq)
    raise NotImplementedError("TODO 3: Implement sequence_parallel_tp_block")


def ring_attention_forward(
    q_chunks: list[np.ndarray],
    k_chunks: list[np.ndarray],
    v_chunks: list[np.ndarray],
    causal: bool = True,
) -> list[np.ndarray]:
    """
    Ring Attention (Context Parallelism across P ranks):
      - Rank r owns `Q_r: (B, H, T_local, d_h)` at global query positions `[r*T_local : (r+1)*T_local]`.
      - Initially rank r holds `(K_r, V_r)` from global key positions `[r*T_local : (r+1)*T_local]`.
      - Over P ring steps `step = 0 .. P-1`:
        Each rank computes attention scores between its `Q_r` and the current `(K_cur, V_cur)` chunk,
        applies causal masking using global query/key indices if `causal=True`,
        updates running `(m_r, l_r, O_r)` with Online Softmax rescaling,
        and passes `(K_cur, V_cur)` to the next rank `(r + 1) % P`!
      - Finally normalizes `O_r / l_r`.
    Returns: list of P output chunks, each `(B, H, T_local, d_h)`.
    """
    # TODO 4: Implement Ring Attention using online softmax and P ring rotations
    raise NotImplementedError("TODO 4: Implement ring_attention_forward")
