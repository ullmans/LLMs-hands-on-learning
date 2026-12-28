r"""
תרגיל 05.6 — Kernel Fusion, Triton Tiled MatMul עם L2 Swizzling ו-CUDA Graphs
===================================================================================

1. מטרת התרגיל והוראות ביצוע:
   אחרי שהבנו איך ה-GPU ניגש לזיכרון, נלמד את שלושת העמודים של אופטימיזציית קרנלים ב-LLMs:
   1) **Kernel Fusion (`torch.compile` / Triton)**: למה איחוד של כמה פעולות memory-bound
      (כמו `RMSNorm + Residual` או `Bias + GELU`) לקרנל אחד חוסך נסיעות ל-HBM האיטי?
   2) **Triton Block-Level Programming & L2 Cache Swizzling**:
      ב-Triton כותבים קוד ברמת הבלוק (`tl.program_id(0)`). כדי ש-Tiled MatMul יקבל
      תעבורת Cache טובה (L2 Hit Rate גבוה), ממפים `pid` לינארי לקואורדינטות `(pid_m, pid_n)`
      בעזרת **Group-M Swizzling** במקום סריקה פשוטה שורה-אחר-שורה!
   3) **CUDA Graphs & Launch Overhead**: למה ב-Decode עם Batch=1 צוואר הבקבוק עלול
      להיות השהיית שיגור הקרנלים מה-CPU (`5-10 us` לקרנל), ואיך CUDA Graphs מעלימים אותה.

2. חומרי למידה ורענון מקדימים:
   - Triton Tutorials: "Vector Addition" & "Matrix Multiplication" (Group-M L2 Cache Swizzling!).
   - "PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation" (Ansel et al., 2024 — `torch.compile` / TorchInductor fusion).
   - NVIDIA Blog: "Getting Started with CUDA Graphs" & vLLM CUDA Graph capture for LLM decode.

3. חוזה מימדים / ממשק:
   - `kernel_fusion_hbm_analysis(num_elements, num_ops_in_chain, bytes_per_elem=2)` -> `dict`
   - `swizzled_tile_order(grid_m, grid_n, group_size_m)` -> רשימת `(pid_m, pid_n)` באורך `grid_m * grid_n`.
   - `triton_tiled_matmul_sim(a, b, block_m, block_n, block_k, group_size_m)` -> `(C: (M, N), tile_order: list[tuple[int, int]])`.
   - `cuda_graph_step_time(...)` -> `dict` עם `eager_time_us`, `graph_time_us`, `speedup`.

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m05_inference_and_optimizations/test_ex06_kernel_fusion_triton_and_cuda_graphs.py`
   - שאלות לראיון:
     1) למה `torch.compile` מאיץ מודל גם בלי לשנות את ה-FLOPs של שכבות Linear?
     2) ב-Triton Matrix Multiplication, למה Group-M Swizzling מקטין דרמטית את ה-L2 Cache Misses לעומת Row-Major Grid?
     3) מה המגבלה של CUDA Graphs (למה צריך צורות טנסורים קבועות / `StaticCache` ובלי תנאי `if` התלויים בערכי GPU)?
"""

from __future__ import annotations
import numpy as np


def kernel_fusion_hbm_analysis(
    num_elements: int,
    num_ops_in_chain: int,
    bytes_per_elem: int = 2,
) -> dict[str, float]:
    """
    השוואת תנועת בתים מ-HBM עבור שרשרת של `K = num_ops_in_chain` פעולות elementwise
    (למשל `x -> op1 -> op2 -> ... -> opK` על טנסור של `N = num_elements` איברים):
      - Unfused: כל אופרטור קורא `N` איברים מה-HBM וכותב `N` איברים חזרה:
        `unfused_bytes = 2 * num_ops_in_chain * num_elements * bytes_per_elem`
      - Fused (קרנל אחד מאוחד): קורא `x` פעם אחת וכותב את הפלט הסופי פעם אחת (שאר המצב ב-Registers!):
        `fused_bytes = 2 * num_elements * bytes_per_elem`
      - `memory_traffic_reduction = unfused_bytes / fused_bytes`
    Returns dict with keys: "unfused_bytes", "fused_bytes", "memory_traffic_reduction".
    """
    # TODO 1: Compute HBM traffic unfused vs fused and reduction factor
    raise NotImplementedError("TODO 1: Implement kernel_fusion_hbm_analysis")


def triton_cdiv(n: int, d: int) -> int:
    """
    Ceiling division (`triton.cdiv(n, d)`): `(n + d - 1) // d`.
    """
    # TODO 2: Implement ceiling division
    raise NotImplementedError("TODO 2: Implement triton_cdiv")


def swizzled_tile_order(grid_m: int, grid_n: int, group_size_m: int) -> list[tuple[int, int]]:
    """
    מיפוי `pid` חד-מימדי (`0 .. grid_m * grid_n - 1`) לסדר בלוקים `(pid_m, pid_n)`
    בשיטת **Group-M L2 Cache Swizzling** של Triton MatMul:
      - `num_pid_in_group = group_size_m * grid_n`
      - עבור כל `pid`:
        - `group_id = pid // num_pid_in_group`
        - `first_pid_m = group_id * group_size_m`
        - `actual_group_size_m = min(grid_m - first_pid_m, group_size_m)`
        - `pid_m = first_pid_m + ((pid % num_pid_in_group) % actual_group_size_m)`
        - `pid_n = (pid % num_pid_in_group) // actual_group_size_m`
    מחזיר רשימה באורך `grid_m * grid_n` של `(pid_m, pid_n)`.
    """
    # TODO 3: Implement Triton Group-M swizzled (pid_m, pid_n) mapping
    raise NotImplementedError("TODO 3: Implement swizzled_tile_order")


def triton_tiled_matmul_sim(
    a: np.ndarray,
    b: np.ndarray,
    block_m: int,
    block_n: int,
    block_k: int,
    group_size_m: int = 2,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """
    סימולציית Triton Tiled MatMul (`C = A @ B`):
      - `A: (M, K)`, `B: (K, N)` -> `C: (M, N)`.
      - בונה את סדר התוכניות (`tile_order = swizzled_tile_order(cdiv(M, block_m), cdiv(N, block_n), group_size_m)`).
      - עבור כל `(pid_m, pid_n)` ב-`tile_order`:
        מאתחל מצבר `acc = zeros((m_len, n_len))` (מדמה Registers),
        רץ בלולאה על ציר `K` בקפיצות `block_k`, טוען אריחים `a_tile`, `b_tile` וצובר `acc += a_tile @ b_tile`,
        וכותב את `acc` חזרה ל-`C`!
    Returns: `(C, tile_order)`.
    """
    # TODO 4: Implement swizzled tiled MatMul simulation
    raise NotImplementedError("TODO 4: Implement triton_tiled_matmul_sim")


def cuda_graph_step_time(
    num_kernels_per_step: int,
    cpu_launch_overhead_us: float,
    gpu_kernel_time_us: float,
    graph_replay_overhead_us: float = 15.0,
) -> dict[str, float]:
    """
    מודל זמן מפושט לצעד Decode (Eager Mode vs CUDA Graph):
      - Eager Mode: ה-CPU משגר כל קרנל בנפרד, וה-GPU ממתין כאשר השיגור איטי מהביצוע.
        מודל מקובל לשלב Decode קטן שבו הקרנלים קצרים:
        `eager_time_us = num_kernels_per_step * max(cpu_launch_overhead_us, gpu_kernel_time_us)`
      - CUDA Graph: שיגור יחיד `graph_replay_overhead_us` + ביצוע רציף של כל הקרנלים ב-GPU:
        `graph_time_us = graph_replay_overhead_us + num_kernels_per_step * gpu_kernel_time_us`
      - `speedup = eager_time_us / graph_time_us`
    Returns dict: {"eager_time_us": ..., "graph_time_us": ..., "speedup": ...}
    """
    # TODO 5: Compute eager vs CUDA graph step time and speedup
    raise NotImplementedError("TODO 5: Implement cuda_graph_step_time")
