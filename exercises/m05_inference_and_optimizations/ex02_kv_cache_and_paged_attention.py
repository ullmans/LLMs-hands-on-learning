"""
תרגיל 05.2 — KV-Cache, PagedAttention (vLLM) ו-Continuous Batching Scheduler
===============================================================================

1. מטרת התרגיל והוראות ביצוע:
   ב-Inference אמיתי, בכל צעד Decode מייצרים טוקן אחד בלבד וצריך להימנע מחישוב
   מחדש של $K, V$ לכל הטוקנים הקודמים, וכן מפיצול זיכרון (Memory Fragmentation)
   של בקשות באורכים שונים.
   בתרגיל זה תממש:
   - `KVCache`: אגירת $K, V$ בשלב Prefill (`T > 1`) ועדכון O(1) בשלב Decode (`T = 1`),
     עם אימות שהתוצאה זהה לחישוב מלא ללא Cache!
   - `PagedKVCacheManager` + `paged_attention_decode`: ניהול מאגר בלוקים פיזיים (`block_size`),
     מיפוי `logical_block -> physical_block` (Block Table), וביצוע Decode Attention ישירות
     מתוך הבלוקים הלא-רציפים בזיכרון.
   - `ContinuousBatchingScheduler`: מתזמן ברמת האיטרציה (Iteration-level) שמכניס בקשות
     ממתינות ברגע שבקשה אחרת מסיימת (`eos` או `max_new_tokens`).

2. חומרי למידה ורענון מקדימים:
   - "Efficient Memory Management for Large Language Model Serving with PagedAttention" (Kwon et al., 2023 — vLLM).
   - "Orca: A Distributed Serving System for Transformer-Based Generative Models" (Yu et al., 2022 — Continuous Batching).
   - Prefix Caching / RadixAttention (SGLang).

3. חוזה מימדים / ממשק:
   - `KVCache(batch_size, num_kv_heads, max_seq_len, head_dim)`:
     `append(k_new: (B, H_kv, T_new, d_h), v_new: ...)` -> `(k_all, v_all)` באורך מצטבר `cur_len + T_new`.
   - `PagedKVCacheManager(num_blocks, block_size, num_kv_heads, head_dim)`:
     `k_pool, v_pool`: `(num_blocks, block_size, num_kv_heads, head_dim)`.

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m05_inference_and_optimizations/test_ex02_kv_cache_and_paged_attention.py`
   - שאלות לראיון:
     1) אילו שני סוגי בזבוז זיכרון (Internal & External Fragmentation) קיימים ב-KV-Cache סטטי, ואיך PagedAttention פותר אותם?
     2) איך PagedAttention מאפשר Prefix Caching (שיתוף System Prompt) ו-Copy-on-Write ב-Beam Search / Parallel Sampling?
     3) למה Continuous Batching מגדיל Throughput פי כמה לעומת Static Batching?
"""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import numpy as np


class KVCache:
    def __init__(self, batch_size: int, num_kv_heads: int, max_seq_len: int, head_dim: int) -> None:
        self.k_cache = np.zeros((batch_size, num_kv_heads, max_seq_len, head_dim), dtype=np.float64)
        self.v_cache = np.zeros((batch_size, num_kv_heads, max_seq_len, head_dim), dtype=np.float64)
        self.cur_len = 0

    def append(self, k_new: np.ndarray, v_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        הכנסת k_new, v_new בצורה (B, H_kv, T_new, d_h) לעמדות [cur_len : cur_len + T_new],
        עדכון cur_len, והחזרת (k_cache[:, :, :cur_len], v_cache[:, :, :cur_len]).
        """
        # TODO 1: Validate capacity, write slice, advance cur_len, and return active prefix
        raise NotImplementedError("TODO 1: Implement KVCache.append")


class PagedKVCacheManager:
    def __init__(self, num_blocks: int, block_size: int, num_kv_heads: int, head_dim: int) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        self.k_pool = np.zeros((num_blocks, block_size, num_kv_heads, head_dim), dtype=np.float64)
        self.v_pool = np.zeros((num_blocks, block_size, num_kv_heads, head_dim), dtype=np.float64)
        self.free_blocks: deque[int] = deque(range(num_blocks))
        self.block_tables: dict[int, list[int]] = {}
        self.seq_lens: dict[int, int] = {}

    def allocate_sequence(self, seq_id: int) -> None:
        self.block_tables[seq_id] = []
        self.seq_lens[seq_id] = 0

    def append_token(self, seq_id: int, k_tok: np.ndarray, v_tok: np.ndarray) -> None:
        """
        הוספת K/V של טוקן יחיד (`k_tok, v_tok: (num_kv_heads, head_dim)`) לבקשה `seq_id`.
        אם אין מקום בבלוק האחרון (או שאין בלוקים כלל), הקצה בלוק חדש מ-`self.free_blocks`
        (זרוק MemoryError אם אין בלוקים פנויים).
        """
        # TODO 2: Compute logical block & slot offset, allocate new physical block if needed, write token K/V
        raise NotImplementedError("TODO 2: Implement PagedKVCacheManager.append_token")

    def free_sequence(self, seq_id: int) -> None:
        """
        שחרור כל הבלוקים הפיזיים של `seq_id` חזרה ל-`self.free_blocks`.
        """
        # TODO 3: Return physical block IDs to free_blocks and delete seq metadata
        raise NotImplementedError("TODO 3: Implement PagedKVCacheManager.free_sequence")

    def attend_decode(self, seq_id: int, q_tok: np.ndarray) -> np.ndarray:
        """
        חישוב Attention עבור שאילתת decode יחידה `q_tok: (num_q_heads, head_dim)`
        ישירות מתוך הבלוקים הפיזיים ב-`k_pool, v_pool` לפי `self.block_tables[seq_id]`.
        תומך גם ב-GQA (`num_q_heads % num_kv_heads == 0`).
        Returns: (num_q_heads, head_dim)
        """
        # TODO 4: Gather active K/V slots across physical blocks (supporting GQA) and compute SDPA
        raise NotImplementedError("TODO 4: Implement PagedKVCacheManager.attend_decode")


@dataclass
class InferenceRequest:
    req_id: int
    prompt_len: int
    max_new_tokens: int
    generated_tokens: int = 0
    finished: bool = False


class ContinuousBatchingScheduler:
    def __init__(self, max_batch_size: int) -> None:
        self.max_batch_size = max_batch_size
        self.waiting: deque[InferenceRequest] = deque()
        self.running: list[InferenceRequest] = []
        self.completed: list[InferenceRequest] = []

    def add_request(self, req: InferenceRequest) -> None:
        self.waiting.append(req)

    def step(self, eos_ids: set[int] | None = None) -> list[int]:
        """
        צעד תזמון אחד (Iteration-level):
        1. מלא את `self.running` מתוך `self.waiting` עד `max_batch_size`.
        2. בצע צעד ייצור אחד לכל בקשה ב-`self.running`:
           - קדם `generated_tokens += 1`
           - אם `req.req_id in eos_ids` (מדמה פלט EOS) או `generated_tokens >= max_new_tokens`:
             סמן `finished = True`.
        3. העבר בקשות שהסתיימו ל-`self.completed` ופנה מקום לבקשות הבאות בצעד הבא.
        מחזיר: רשימת `req_id` שהשתתפו בצעד הנוכחי.
        """
        # TODO 5: Implement iteration-level continuous batching step
        raise NotImplementedError("TODO 5: Implement ContinuousBatchingScheduler.step")
