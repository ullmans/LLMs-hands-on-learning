"""
תרגיל 06.4 — Pipeline Parallelism (GPipe vs 1F1B), Expert Parallelism (AllToAll) ומתכנן 3D/4D
==================================================================================================

1. מטרת התרגיל והוראות ביצוע:
   השלמת תמונת הביזור הגדולה של LLMs: איך משלבים Pipeline Parallelism בין שרתים,
   Expert Parallelism עבור מודלי MoE, ואיך מתכננים ארכיטקטורת 3D/4D Parallelism בראיון System Design:
   - `gpipe_metrics` & `one_f_one_b_metrics`: חישוב זמן ביצוע, **Bubble Fraction**, ומספר מקסימלי
     של אקטיבציות micro-batches שמורות בו-זמנית בשלב 0 (`peak_inflight_activations`).
   - `expert_parallel_forward`: מימוש **Expert Parallelism (EP)** עם `AllToAll` כפול:
     שיגור טוקנים מ-Data-Parallel Ranks אל ה-Ranks שמחזיקים את המומחים -> חישוב מקומי ->
     `AllToAll` חזרה אל ה-Ranks המקוריים!
   - `plan_3d_parallelism`: פונקציית System Design שבוחרת `(tp, pp, dp)` עבור קלאסטר
     בגודל `num_gpus` ותצורת Node (NVLink בתוך Node מול InfiniBand בין Nodes).

2. חומרי למידה ורענון מקדימים:
   - "GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism" (Huang et al., 2019).
   - "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM" (Narayanan et al., 2021 — 1F1B & Interleaved 1F1B).
   - "GShard" / "DeepSeek-V3" — AllToAll Expert Parallelism.
   - Ultrascale Playbook (Hugging Face, 2024/2025) — 3D/4D Parallelism tradeoffs.

3. חוזה מימדים / ממשק:
   - `gpipe_metrics(num_stages, num_microbatches, t_fwd=1.0, t_bwd=2.0)` -> `dict` עם `total_time`, `bubble_fraction`, `peak_inflight_activations`.
   - `one_f_one_b_metrics(num_stages, num_microbatches, t_fwd=1.0, t_bwd=2.0)` -> `dict` עם אותם מפתחות.
   - `expert_parallel_forward(x_per_rank, expert_ids_per_rank, expert_fns)`:
     מחזיר פלט לכל Rank באותה צורה כמו `x_per_rank`.

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m06_distributed_and_systems/test_ex04_pipeline_expert_and_3d_planner.py`
   - שאלות לראיון:
     1) לשני האלגוריתמים GPipe ו-1F1B יש אותו Bubble Fraction $\frac{P - 1}{M + P - 1}$ — אז למה 1F1B עדיף משמעותית?
     2) למה Tensor Parallelism כמעט תמיד מוגבל לתוך Node אחד (`TP <= 8`), בעוד Pipeline Parallelism ו-DP מתפרשים בין Nodes?
     3) כשמאמנים MoE ענק, למה `AllToAll` יכול להפוך לצוואר בקבוק ואיך DeepSeek-V3 פותרים את זה (Node-limited routing + DualPipe overlap)?
"""

from __future__ import annotations
from typing import Callable
import numpy as np

from exercises.m06_distributed_and_systems.ex01_collectives_and_alpha_beta import all_to_all


def gpipe_metrics(
    num_stages: int,
    num_microbatches: int,
    t_fwd: float = 1.0,
    t_bwd: float = 2.0,
) -> dict[str, float | int]:
    """
    חישוב מדדים עבור GPipe (כל ה-M Forward רצים לפני שמתחיל Backward):
      - ideal_compute_time = M * (t_fwd + t_bwd)
      - bubble_time = (P - 1) * (t_fwd + t_bwd)
      - total_time = (M + P - 1) * (t_fwd + t_bwd)
      - bubble_fraction = (P - 1) / (M + P - 1)
      - peak_inflight_activations = M  (Stage 0 must store activations for all M microbatches!)
    """
    # TODO 1: Compute GPipe pipeline metrics dict
    raise NotImplementedError("TODO 1: Implement gpipe_metrics")


def one_f_one_b_metrics(
    num_stages: int,
    num_microbatches: int,
    t_fwd: float = 1.0,
    t_bwd: float = 2.0,
) -> dict[str, float | int]:
    """
    חישוב מדדים עבור 1F1B (One-Forward-One-Backward) Non-interleaved Schedule:
      - bubble_fraction זהה ל-GPipe: (P - 1) / (M + P - 1)
      - total_time = (M + P - 1) * (t_fwd + t_bwd)
      - peak_inflight_activations = min(P, M) (Stage 0 stores at most P activations in flight!)
    """
    # TODO 2: Compute 1F1B pipeline metrics dict
    raise NotImplementedError("TODO 2: Implement one_f_one_b_metrics")


def expert_parallel_forward(
    x_per_rank: list[np.ndarray],
    expert_ids_per_rank: list[np.ndarray],
    expert_fns: list[Callable[[np.ndarray], np.ndarray]],
) -> list[np.ndarray]:
    """
    Expert Parallelism (EP) with Top-1 routing and 2x AllToAll across P ranks (1 expert per rank):
      - Rank r holds tokens `x_r: (N_r, D)` and target expert ID `expert_ids_r: (N_r,)` in [0, P).
      - Step 1 (Dispatch): Prepare `send_chunks[src][dst]` containing tokens from rank `src` destined
        for expert `dst` (keep track of original indices so order can be restored!).
        Call `all_to_all(send_chunks)`.
      - Step 2 (Compute): On each rank `e`, concatenate incoming tokens from all source ranks,
        run `expert_fns[e](tokens_e)` (if non-empty), and split outputs back by source rank.
      - Step 3 (Combine): Call `all_to_all` back to source ranks and place each token output back
        at its original position `(N_r, D)`.
    Returns: list of output arrays `[(N_r, D) for r in range(P)]`.
    """
    # TODO 3: Implement AllToAll dispatch -> local expert compute -> AllToAll combine -> restore token order
    raise NotImplementedError("TODO 3: Implement expert_parallel_forward")


def plan_3d_parallelism(
    num_gpus: int,
    gpus_per_node: int,
    min_tp_for_model_memory: int,
    min_pp_for_model_memory: int,
    num_microbatches: int,
) -> tuple[int, int, int]:
    """
    בחירת תצורת `(tp, pp, dp)` תקינה למערכת אימון:
    אילוצים:
      1. `tp * pp * dp == num_gpus`
      2. `tp >= min_tp_for_model_memory` וגם `tp <= gpus_per_node` (לשמירה בתוך NVLink!)
      3. `pp >= min_pp_for_model_memory`
      4. מקסם את `dp` (כלומר מזער `tp * pp` העומד באילוצים) כדי לצמצם את ה-Pipeline Bubble;
         אם יש תיקו ב-`tp * pp`, העדף `tp` קטן יותר בתוך הנוד או `pp` קטן יותר למזעור Bubble.
         במקרה ספציפי: מזער `(pp, tp)` כך ש-`dp` מקסימלי ו-Bubble מינימלי!
    זרוק ValueError אם אין פתרון חוקי.
    """
    # TODO 4: Search valid (tp, pp, dp) factorization minimizing pipeline bubble (smallest pp, then smallest tp)
    raise NotImplementedError("TODO 4: Implement plan_3d_parallelism")
