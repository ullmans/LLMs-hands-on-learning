"""
תרגיל 06.2 — DDP ו-ZeRO-1 / ZeRO-2 / ZeRO-3 (FSDP) מאפס
==========================================================

1. מטרת התרגיל והוראות ביצוע:
   איך מאמנים מודל של 70B כשלכל GPU יש רק 80GB VRAM?
   **ZeRO (Zero Redundancy Optimizer)** ו-**FSDP** מבטלים שכפול מיותר של מצבי אופטימייזר,
   גרדיאנטים ומשקולות על פני ה-GPUs של Data Parallelism.
   בתרגיל זה תממש:
   - `zero_memory_per_rank`: מחשבון הזיכרון המדויק (בבתים ל-GPU) עבור DDP (ZeRO-0),
     ZeRO-1 (Optimizer States sharded), ZeRO-2 (+ Gradients sharded), ו-ZeRO-3/FSDP (+ Params sharded).
   - `ddp_average_gradients`: סימולציית DDP שבה כל Rank רואה מיני-באץ' אחר, מסנכרנים גרדיאנטים
     עם `AllReduce / P`, ומוודאים שהתוצאה זהה לבאץ' אחד גדול.
   - `zero3_linear_forward` & `zero3_linear_backward`: מימוש מנגנון **ZeRO-3 / FSDP** מלא
     עבור שכבת Linear:
       - כל Rank מחזיק לצמיתות רק `1/P` מעמודות `W` (`(D_in, D_out // P)` או פרוסה).
       - ב-Forward: `AllGather` למשקולות -> חישוב מקומי -> שחרור המשקולות המלאות.
       - ב-Backward: `AllGather` למשקולות -> חישוב `dx_r` ו-`dW_r` מקומיים -> **`ReduceScatter`**
         על `dW_r` (וממוצע על `P`) כך שכל Rank מקבל רק את פרוסת ה-`dW` שלו!

2. חומרי למידה ורענון מקדימים:
   - "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models" (Rajbhandari et al., 2020).
   - "PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel" (Zhao et al., 2023).
   - נפח התקשורת של ZeRO-1/2 (`2*Psi`) מול ZeRO-3 (`3*Psi` בגלל ה-AllGather הנוסף ב-backward).

3. חוזה מימדים / ממשק:
   - `w_shards`: רשימה באורך `P`, כל פרוסה בצורה `(D_out // P, D_in)` (בסגנון `nn.Linear` weight transposed-ready או `(D_in, D_out // P)` — בתרגיל זה נגדיר בבירור `(D_in, D_out // P)` לאורך `axis=1`).
   - `x_per_rank`: רשימה באורך `P`, כל איבר בצורה `(B_local, D_in)`.

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m06_distributed_and_systems/test_ex02_ddp_and_zero_fsdp.py`
   - שאלות לראיון:
     1) במודל 7B ב-Mixed Precision עם AdamW (16 bytes/param) על 8 GPUs: כמה זיכרון סטטי תופס כל GPU ב-DDP, ב-ZeRO-1, ב-ZeRO-2 וב-ZeRO-3?
     2) למה ב-ZeRO-3 עושים `AllGather` למשקולות *פעמיים* (ב-Forward ושוב ב-Backward) ומעבירים `3 * Psi` בתים סה"כ?
     3) איך Overlap בין תקשורת לחישוב (Prefetching של השכבה הבאה) מסתיר את השהיית ה-`AllGather` ב-FSDP?
"""

from __future__ import annotations
import numpy as np

from exercises.m06_distributed_and_systems.ex01_collectives_and_alpha_beta import (
    all_gather,
    reduce_scatter,
    ring_all_reduce,
)


def zero_memory_per_rank(
    num_params: int,
    world_size: int,
    zero_stage: int,
) -> float:
    """
    חישוב הזיכרון הסטטי ל-GPU (בבתים) באימון Mixed-Precision AdamW:
      - Model weights (BF16): 2 bytes/param
      - Gradients (BF16): 2 bytes/param
      - Optimizer states (FP32 master + m + v): 12 bytes/param
    Stages:
      0 (DDP):    2 + 2 + 12 = 16 bytes/param per rank (no sharding)
      1 (ZeRO-1): 2 + 2 + 12 / P
      2 (ZeRO-2): 2 + (2 + 12) / P
      3 (ZeRO-3): (2 + 2 + 12) / P
    """
    # TODO 1: Validate zero_stage in {0, 1, 2, 3} and return static bytes per rank
    raise NotImplementedError("TODO 1: Implement zero_memory_per_rank")


def ddp_average_gradients(grads_per_rank: list[np.ndarray]) -> list[np.ndarray]:
    """
    DDP gradient synchronization: sum via `ring_all_reduce` and divide by `world_size`.
    """
    # TODO 2: Synchronize and average gradients across ranks
    raise NotImplementedError("TODO 2: Implement ddp_average_gradients")


def zero3_linear_forward(
    x_per_rank: list[np.ndarray],
    w_shards: list[np.ndarray],
) -> list[np.ndarray]:
    """
    ZeRO-3 / FSDP Forward for Linear(D_in, D_out) without bias:
    Each rank r holds `x_r: (B_local, D_in)` and weight shard `w_shard_r: (D_in, D_out // P)`.
    1. AllGather `w_shards` along axis=1 to reconstruct temporary `W_full: (D_in, D_out)` on each rank.
    2. Compute `y_r = x_r @ W_full` on each rank.
    3. Return `[y_0, ..., y_{P-1}]` (temporary `W_full` is discarded!).
    """
    # TODO 3: Implement ZeRO-3 AllGather + local forward
    raise NotImplementedError("TODO 3: Implement zero3_linear_forward")


def zero3_linear_backward(
    dout_per_rank: list[np.ndarray],
    x_per_rank: list[np.ndarray],
    w_shards: list[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    ZeRO-3 / FSDP Backward:
    1. AllGather `w_shards` along axis=1 -> temporary `W_full: (D_in, D_out)`.
    2. On each rank r:
         dx_r = dout_r @ W_full.T                     -> (B_local, D_in)
         dW_full_r = x_r.T @ dout_r                   -> (D_in, D_out)
    3. ReduceScatter `dW_full_r` across ranks along axis=1 (and divide by P for average over ranks!)
       so each rank r keeps ONLY its shard `dW_shard_r: (D_in, D_out // P)`.
    Returns: (dx_per_rank, dW_shards)
    """
    # TODO 4: Implement ZeRO-3 backward with AllGather + local grads + ReduceScatter
    raise NotImplementedError("TODO 4: Implement zero3_linear_backward")
