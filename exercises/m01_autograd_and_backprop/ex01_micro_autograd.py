"""
תרגיל 01.1 — מנוע Autograd מאפס (Computational Graph & Reverse-Mode Autodiff)
================================================================================

1. מטרת התרגיל והוראות ביצוע:
   כדי להבין באמת מה PyTorch עושה כשקוראים ל-`loss.backward()`, תממש כאן מנוע
   Autograd טנסורי מינימלי מעל `np.ndarray`:
   - ייצוג גרף חישוב דינמי (`_prev`, `_backward`, `grad`).
   - סכימת גרדיאנטים ב-un-broadcasting (`unbroadcast`) כאשר פעולה קדימה הרחיבה מימדים.
   - פעולות בסיס: חיבור, חיסור, כפל איבר-באיבר, כפל מטריצות (`@`), `sum`, `relu`, `exp`, `log`.
   - מימוש `backward()` מלא: בניית מיון טופולוגי (Topological Sort) והזרמת הנגזרות
     בסדר הפוך, כולל צבירת גרדיאנטים (`+=`) עבור צמתים שמשמשים יותר מפעם אחת (fan-out).

2. חומרי למידה ורענון מקדימים:
   - Andrej Karpathy — "micrograd" (עקרונות גרף חישוב, Topological Sort וצבירת `+=`).
   - Reverse-Mode Automatic Differentiation (VJP — Vector-Jacobian Product).
   - Broadcasting gradients: למה סכימה על צירי ה-broadcast הופכת `A + b` (`(B, D) + (D,)`) ל-`db` בגודל `(D,)`.

3. חוזה מימדים (Shape Contract):
   - `Tensor(data)` עוטף `np.ndarray` מכל צורה (סקלר, וקטור, מטריצה, טנסור 3D).
   - `grad` תמיד באותו `shape` בדיוק כמו `data`.
   - `unbroadcast(grad, target_shape)` מחזיר מערך בדיוק בצורה `target_shape`.

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m01_autograd_and_backprop/test_ex01_micro_autograd.py`
   - שאלות לראיון:
     1) למה חובה לאתחל גרדיאנטים באפס (`zero_grad`) בין איטרציות, ולמה משתמשים ב-`+=` בתוך `_backward`?
     2) מה ההבדל בין Forward-mode ל-Reverse-mode autodiff, ולמה Deep Learning משתמש תמיד ב-Reverse-mode?
     3) מה קורה לזיכרון האקטיבציות כשבונים גרף חישוב עמוק, ואיך `torch.no_grad()` או Activation Checkpointing פותרים זאת?
"""

from __future__ import annotations
from typing import Callable
import numpy as np


def unbroadcast(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    """
    הקטנת גרדיאנט שנוצר מפעולה עם Broadcasting חזרה לצורה המקורית `target_shape`:
    - סכום על פני צירים עודפים משמאל (אם grad.ndim > len(target_shape)).
    - סכום (עם keepdims=True) על פני צירים שגודלם ב-target_shape היה 1.
    """
    # TODO 1: Sum out broadcasted axes so output shape equals target_shape
    raise NotImplementedError("TODO 1: Implement unbroadcast")


class Tensor:
    def __init__(
        self,
        data: np.ndarray | float | list,
        _children: tuple[Tensor, ...] = (),
        requires_grad: bool = True,
    ) -> None:
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = np.zeros_like(self.data, dtype=np.float64)
        self._backward: Callable[[], None] = lambda: None
        self._prev: set[Tensor] = set(_children)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def zero_grad(self) -> None:
        self.grad.fill(0.0)

    def __add__(self, other: Tensor | float) -> Tensor:
        other_t = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        # TODO 2: Forward add + backward VJP with unbroadcast for both operands
        raise NotImplementedError("TODO 2: Implement Tensor.__add__")

    def __mul__(self, other: Tensor | float) -> Tensor:
        other_t = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        # TODO 3: Forward elementwise mul + backward VJP with unbroadcast
        raise NotImplementedError("TODO 3: Implement Tensor.__mul__")

    def __neg__(self) -> Tensor:
        return self * -1.0

    def __sub__(self, other: Tensor | float) -> Tensor:
        return self + (-other if isinstance(other, Tensor) else -float(other))

    def __matmul__(self, other: Tensor) -> Tensor:
        """
        כפל מטריצות 2D/Batched (`self.data @ other.data`).
        שימו לב לטיפול מדויק בטרנספוזיציית שני הצירים האחרונים וב-unbroadcast במימדי ה-Batch!
        """
        # TODO 4: Forward matmul + backward VJP (dA = dC @ B^T, dB = A^T @ dC with unbroadcast)
        raise NotImplementedError("TODO 4: Implement Tensor.__matmul__")

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        # TODO 5: Forward sum + backward expanding grad back to self.shape
        raise NotImplementedError("TODO 5: Implement Tensor.sum")

    def relu(self) -> Tensor:
        # TODO 6: Forward ReLU + backward mask
        raise NotImplementedError("TODO 6: Implement Tensor.relu")

    def exp(self) -> Tensor:
        # TODO 7: Forward exp + backward
        raise NotImplementedError("TODO 7: Implement Tensor.exp")

    def log(self) -> Tensor:
        # TODO 8: Forward log + backward
        raise NotImplementedError("TODO 8: Implement Tensor.log")

    def backward(self) -> None:
        """
        הזרמת הגרדיאנט אחורה החל מצומת הפלט הסקלרי (אתחול `self.grad = 1.0`),
        בניית מיון טופולוגי של הגרף והרצת `_backward()` בסדר הפוך.
        """
        # TODO 9: Build topological order, set self.grad = ones_like, traverse reversed topo
        raise NotImplementedError("TODO 9: Implement Tensor.backward")
