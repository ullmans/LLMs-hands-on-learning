r"""
תרגיל 06.1 — פעולות תקשורת מבוזרות (Collectives), Ring-AllReduce ומודל Alpha-Beta
========================================================================================

1. מטרת התרגיל והוראות ביצוע:
   כל אלגוריתם של אימון או הסקה מבוזרים בנוי מארבע פעולות תקשורת (Collectives):
   `AllGather`, `ReduceScatter`, `AllReduce` ו-`AllToAll`.
   במקום להתייחס אליהן כקופסה שחורה, תממש אותן כאן לוגית על רשימת Ranks (סימולציה
   דטרמיניסטית שרצה על CPU) ותמדוד את עלות התקשורת שלהן:
   - `all_gather(local_shards)`: כל Rank מתחיל עם פרוסה ומקבל את השרשור המלא.
   - `reduce_scatter(local_tensors)`: כל Rank מתחיל עם טנסור מלא, סוכם על פני Ranks,
     ומקבל רק את הפרוסה ה-`r`-ית (בגודל `1/P`).
   - `ring_all_reduce(local_tensors)`: מימוש Ring-AllReduce אמיתי בשני שלבים:
     שלב 1: `P - 1` צעדי טבעת של Reduce-Scatter.
     שלב 2: `P - 1` צעדי טבעת של All-Gather.
   - `all_to_all(send_chunks_per_rank)`: מטריצת החלפה כל-אל-כל (הבסיס ל-MoE Expert Parallelism).
   - `ring_all_reduce_cost`: חישוב זמן תקשורת במודל $\alpha$-$\beta$ (Latency + Bandwidth).

2. חומרי למידה ורענון מקדימים:
   - "Bringing HPC Techniques to Deep Learning" (Baidu / Gibiansky, 2017 — Ring-AllReduce).
   - "NCCL Collective Operations" (AllReduce = ReduceScatter + AllGather).
   - Hockney $\alpha$-$\beta$ communication cost model: $T = \alpha_{\text{msgs}} + \beta_{\text{bytes}}$.

3. חוזה מימדים / ממשק:
   - `local_shards`: רשימה באורך `P` (מספר ה-Ranks) של `np.ndarray`.
   - `ring_all_reduce(local_tensors)`: מחזיר רשימה באורך `P` שבה כל Rank מחזיק העתק זהה של הסכום.
   - `all_to_all(send_matrix)`: `send_matrix[src][dst]` עובר ל-`recv_matrix[dst][src]`.

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m06_distributed_and_systems/test_ex01_collectives_and_alpha_beta.py`
   - שאלות לראיון:
     1) למה Ring-AllReduce מעביר $2 \frac{P-1}{P} M$ בתים (ולא $P \cdot M$), וכך כמעט בלתי תלוי במספר ה-GPUs מבחינת רוחב פס?
     2) מדוע `AllReduce(x)` שקול מתמטית ל-`AllGather(ReduceScatter(x))`, ואיך ZeRO-2/3 מנצלים את הפיצול הזה?
     3) מה ההבדל בין חסימת תקשורת Latency-bound (הודעות קטנות, $\alpha$) ל-Bandwidth-bound (טנסורים גדולים, $\beta$)?
"""

from __future__ import annotations
import numpy as np


def all_gather(local_shards: list[np.ndarray], axis: int = 0) -> list[np.ndarray]:
    """
    כל Rank r מתחיל עם shard_r ומקבל את השרשור של כל הפרוסות לאורך `axis`.
    מחזיר רשימה באורך P שבה כל איבר הוא עותק עצמאי של הטנסור המאוחד.
    """
    # TODO 1: Concatenate all shards along `axis` and return a copy per rank
    raise NotImplementedError("TODO 1: Implement all_gather")


def reduce_scatter(local_tensors: list[np.ndarray], axis: int = 0) -> list[np.ndarray]:
    """
    כל Rank מחזיק טנסור מלא שניתן לחלקו שווה בשווה ל-P חלקים לאורך `axis`.
    הפעולה סוכמת איבר-באיבר על פני כל ה-Ranks ומחזירה לכל Rank r רק את חלק r.
    """
    # TODO 2: Validate divisibility by P, sum across ranks, and return rank r's chunk
    raise NotImplementedError("TODO 2: Implement reduce_scatter")


def ring_all_reduce(local_tensors: list[np.ndarray]) -> list[np.ndarray]:
    """
    מימוש Ring-AllReduce מפורש (עבור מערכים 1D/ND הניתנים לחלוקה ל-P בלוקים לאורך ציר 0):
      שלב 1 (P-1 צעדי טבעת): כל Rank שולח בלוק אחד לשכן (r + 1) % P וסוכם את מה שקיבל מ-(r - 1) % P.
      שלב 2 (P-1 צעדי טבעת): כל Rank מפיץ את הבלוק השלם שבידו בטבעת עד שלכולם יש את כל P הבלוקים.
    מחזיר רשימה באורך P של הטנסורים המסוכמים.
    """
    # TODO 3: Implement 2-phase ring reduce-scatter + ring all-gather across P ranks
    raise NotImplementedError("TODO 3: Implement ring_all_reduce")


def all_to_all(send_chunks_per_rank: list[list[np.ndarray]]) -> list[list[np.ndarray]]:
    """
    send_chunks_per_rank[src][dst] הוא הנתח ש-Rank `src` שולח ל-Rank `dst`.
    מחזיר recv_chunks_per_rank כך ש-recv[dst][src] == copy(send[src][dst]).
    """
    # TODO 4: Transpose communication matrix across ranks
    raise NotImplementedError("TODO 4: Implement all_to_all")


def ring_all_reduce_time(
    tensor_bytes: int,
    num_ranks: int,
    alpha_latency_sec: float,
    beta_sec_per_byte: float,
) -> float:
    """
    זמן תקשורת תיאורטי של Ring-AllReduce במודל alpha-beta:
      T = 2 * (P - 1) * alpha + 2 * ((P - 1) / P) * M * beta
    (למקרה P == 1 החזר 0.0).
    """
    # TODO 5: Implement alpha-beta cost formula for Ring-AllReduce
    raise NotImplementedError("TODO 5: Implement ring_all_reduce_time")
