r"""
תרגיל 05.5 — ארכיטקטורת GPU מבפנים: Occupancy, Warp Divergence, Memory Coalescing, Bank Conflicts ו-Tensor Cores
====================================================================================================================

1. מטרת התרגיל והוראות ביצוע:
   כדי להבין למה FlashAttention, Triton ו-Tensor Core alignment עובדים כמו שהם עובדים,
   צריך להבין איך ה-GPU באמת מבצע פקודות וניגש לזיכרון:
   - היררכיית הרצה: Grid -> Thread Blocks (CTAs) -> Warps (32 תהליכונים ב-SIMT) על פני SMs.
   - `compute_sm_occupancy`: חישוב כמה Thread Blocks פעילים נכנסים ב-SM אחד תחת
     מגבלות החומרה (Threads, Blocks, Registers, Shared Memory) ומה ה-Occupancy.
   - `warp_simt_efficiency`: מדידת פגיעה ביעילות מ-**Warp Divergence** כאשר תהליכונים
     באותו Warp מתפצלים לענפי `if/else` שונים.
   - `count_global_mem_transactions`: סימולציית **Memory Coalescing** — כמה טרנזקציות
     זיכרון של `128B` נדרשות מ-HBM עבור גישה רציפה מול גישה מדלגת (Strided).
   - `count_smem_bank_replay`: סימולציית **Shared Memory Bank Conflicts** על 32 בנקים
     (כולל תמיכה ב-Broadcast כשכמה תהליכונים קוראים את אותה כתובת בדיוק!).
   - `tensor_core_padded_dim` & `tensor_core_compute_efficiency`: יישור מטריצות ל-Tensor Cores
     (למה Megatron/GPT מרפדים את `vocab_size` מ-50,257 ל-50,304!).

2. חומרי למידה ורענון מקדימים:
   - NVIDIA CUDA C++ Programming Guide — Hardware Implementation (SIMT, Warps, Occupancy).
   - NVIDIA Developer Blog — "How to Access Global Memory Efficiently in CUDA" (Coalescing) & Shared Memory Bank Conflicts.
   - NVIDIA Tensor Core Alignment Requirements & Megatron-LM vocab padding (`make_vocab_size_divisible_by=128`).

3. חוזה מימדים / ממשק:
   - `compute_sm_occupancy(...)` -> `(active_blocks: int, active_warps: int, occupancy: float)`
   - `warp_simt_efficiency(branch_ids: list[int])` -> `float` ב-`(0, 1]`
   - `count_global_mem_transactions(byte_addresses: list[int], cache_line_bytes: int = 128)` -> `int`
   - `count_smem_bank_replay(word_indices: list[int], num_banks: int = 32)` -> `int`

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m05_inference_and_optimizations/test_ex05_gpu_architecture_and_coalescing.py`
   - שאלות לראיון:
     1) למה קריאה לפי עמודות במטריצה row-major (`A[tid, col]` כשה-`tid` רץ על שורות) איטית פי כמה מקריאה לפי שורות (`A[row, tid]`)?
     2) מה זה Shared Memory Bank Conflict, ולמה טריקי "Padding +1" (`smem[32][33]`) במטריצות פותר אותו?
     3) למה ב-GPU לא בהכרח צריך 100% Occupancy כדי להגיע לביצועי שיא (קשר ל-Instruction-Level Parallelism ורווית רוחב-פס)?
     4) למה במודלי GPT מרפדים את אוצר המילים או את `d_ff` לכפולות של 16/64/128?
"""

from __future__ import annotations
from collections import defaultdict
import math


def compute_sm_occupancy(
    threads_per_block: int,
    regs_per_thread: int,
    smem_per_block_bytes: int,
    max_threads_per_sm: int = 2048,
    max_blocks_per_sm: int = 32,
    max_regs_per_sm: int = 65536,
    max_smem_per_sm_bytes: int = 102400,
    warp_size: int = 32,
) -> tuple[int, int, float]:
    """
    חישוב מגבלת ה-Occupancy על SM יחיד:
      - warps_per_block = ceil(threads_per_block / warp_size)
      - block_threads_aligned = warps_per_block * warp_size
      - מגבלת Blocks לפי:
        1) max_blocks_per_sm
        2) max_threads_per_sm // block_threads_aligned
        3) max_regs_per_sm // (block_threads_aligned * regs_per_thread)  (אם regs_per_thread > 0)
        4) max_smem_per_sm_bytes // smem_per_block_bytes               (אם smem_per_block_bytes > 0)
      - active_blocks = min של כל המגבלות
      - active_warps = active_blocks * warps_per_block
      - max_warps_per_sm = max_threads_per_sm // warp_size
      - occupancy = active_warps / max_warps_per_sm
    Returns: (active_blocks, active_warps, occupancy)
    """
    # TODO 1: Compute active_blocks, active_warps, and occupancy under all 4 SM resource limits
    raise NotImplementedError("TODO 1: Implement compute_sm_occupancy")


def warp_simt_efficiency(branch_ids: list[int]) -> float:
    """
    עבור Warp של 32 תהליכונים שבהם כל תהליכון מבצע ענף `branch_ids[t]`:
    בארכיטקטורת SIMT, ענפים שונים בתוך אותו Warp מתבצעים בטור (`num_distinct_branches` מחזורים).
    החזר את יעילות הביצוע `1.0 / len(set(branch_ids))`.
    """
    # TODO 2: Validate non-empty branch_ids and return SIMT execution efficiency
    raise NotImplementedError("TODO 2: Implement warp_simt_efficiency")


def count_global_mem_transactions(
    byte_addresses: list[int],
    cache_line_bytes: int = 128,
) -> int:
    """
    סימולציית Coalescing ב-Global Memory (HBM/L2):
    כל תהליכון ב-Warp מבקש כתובת בית `addr`. בקר הזיכרון מאחד בקשות הנופלות
    באותו Sector/Cache-line מיושר (`addr // cache_line_bytes`).
    החזר את מספר טרנזקציות הזיכרון הייחודיות שנדרשות!
    """
    # TODO 3: Count distinct aligned cache lines touched by byte_addresses
    raise NotImplementedError("TODO 3: Implement count_global_mem_transactions")


def count_smem_bank_replay(word_indices: list[int], num_banks: int = 32) -> int:
    """
    סימולציית Shared Memory Bank Conflicts עבור גישה של Warp לכתובות של מילים (4 בתים):
      - בנק של מילה `w` הוא `w % num_banks`.
      - אם כמה תהליכונים ניגשים לאותה `word_idx` בדיוק -> Broadcast בחומרה (נחשב גישה אחת, ללא קונפליקט!).
      - אם `K` מילים *שונות* נופלות לאותו בנק -> הבנק נדרש ל-`K` מחזורי Replay.
    החזר את מספר מחזורי הזיכרון הכולל של ה-Warp (`max` של מילים שונות על פני כל הבנקים, או 1 אם אין גישות).
    """
    # TODO 4: Group distinct word_indices by bank and return max distinct words per bank
    raise NotImplementedError("TODO 4: Implement count_smem_bank_replay")


def tensor_core_padded_dim(dim: int, alignment: int = 16) -> int:
    """
    עיגול כלפי מעלה של מימד לכפולה של `alignment` עבור יעילות Tensor Cores.
    """
    # TODO 5: Return smallest multiple of alignment >= dim
    raise NotImplementedError("TODO 5: Implement tensor_core_padded_dim")


def tensor_core_compute_efficiency(m: int, n: int, k: int, alignment: int = 16) -> float:
    """
    חישוב יחס ה-FLOPs האפקטיביים (מתוך החישוב המרופד ל-Tensor Core alignment):
    `(m * n * k) / (pad(m) * pad(n) * pad(k))`.
    """
    # TODO 6: Compute effective FLOP ratio after Tensor Core alignment padding
    raise NotImplementedError("TODO 6: Implement tensor_core_compute_efficiency")
