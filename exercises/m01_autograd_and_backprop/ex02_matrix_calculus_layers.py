r"""
תרגיל 01.2 — חשבון דיפרנציאלי מטריציוני, שכבות ליבה, Embeddings ואתחול משקולות
====================================================================================

1. מטרת התרגיל והוראות ביצוע:
   ב-LLMs שכבות Linear ו-Embedding מופעלות על טנסורים תלת-מימדיים `(B, T, D)`.
   בתרגיל זה תכתוב ב-NumPy בלבד את המעבר קדימה ואחורה הידני עבור:
   - `LinearLayer`: תמיכה בקלט בעל מימד שרירותי `(..., D_in)`, גזירת `dX`, `dW`, `db`.
   - `EmbeddingLayer`: שליפה לפי אינדקסים `(B, T)` ובמעבר אחורה צבירת גרדיאנטים דלילה
     עבור אינדקסים חוזרים (`np.add.at` — טעות נפוצה היא להשתמש בהשמה רגילה שדורסת חזרות!).
   - `ResidualConnection`: חיבור דילוג `y = x + branch_out` להבנת חלוקת הגרדיאנטים.
   - פונקציות אתחול משקולות תקניות: `xavier_uniform`, `kaiming_normal`, ו-`residual_proj_init`
     (סקיילינג של $1/\sqrt{2 \cdot L}$ סגנון GPT-2 להטלות יציאה).

2. חומרי למידה ורענון מקדימים:
   - "The Matrix Calculus You Need For Deep Learning" (Parr & Howard).
   - CS231n Notes — Backpropagation for Linear/Matrix layers.
   - "Understanding the difficulty of training deep feedforward neural networks" (Glorot/Xavier, 2010).
   - "Delving Deep into Rectifiers" (He/Kaiming, 2015) & GPT-2 Paper (Radford et al., 2019 — residual scaling).

3. חוזה מימדים (Shape Contract):
   - `LinearLayer(in_features, out_features)`:
     `W: (in_features, out_features)`, `b: (out_features,)` (או `None`).
     `forward(x)`: `(..., in_features)` -> `(..., out_features)`
     `backward(dout)`: `(..., out_features)` -> `dx: (..., in_features)` ומאחסן `dW`, `db`.
   - `EmbeddingLayer(vocab_size, embed_dim)`:
     `W: (vocab_size, embed_dim)`
     `forward(ids)`: `(B, T)` -> `(B, T, embed_dim)`
     `backward(dout)`: `(B, T, embed_dim)` -> מאחסן `dW: (vocab_size, embed_dim)`.

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m01_autograd_and_backprop/test_ex02_matrix_calculus_layers.py`
   - שאלות לראיון:
     1) מדוע ב-`Embedding.backward` אי אפשר לעשות `dW[ids] += dout` ב-NumPy/PyTorch רגיל בלי scatter-add (`np.add.at`)?
     2) למה שכבות Residual מונעות Vanishing Gradients בטרנספורמר בעל 80+ שכבות?
     3) למה ב-GPT-2 מכפילים את סטיית התקן של מטריצות הפלט (`c_proj`) ב-$1/\sqrt{2L}$?
"""

from __future__ import annotations
import numpy as np


class LinearLayer:
    def __init__(self, in_features: int, out_features: int, bias: bool = True, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, 1.0 / np.sqrt(in_features), size=(in_features, out_features))
        self.b = np.zeros((out_features,), dtype=np.float64) if bias else None
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b) if self.b is not None else None
        self._x_cache: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        x: (..., in_features)
        Returns: (..., out_features)
        """
        # TODO 1: Cache x and compute x @ W (+ b if present)
        raise NotImplementedError("TODO 1: Implement LinearLayer.forward")

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """
        dout: (..., out_features)
        Sets self.dW, self.db (flattened over leading batch/seq dims) and returns dx: (..., in_features).
        """
        # TODO 2: Compute dW, db, and dx using cached x
        raise NotImplementedError("TODO 2: Implement LinearLayer.backward")


class EmbeddingLayer:
    def __init__(self, vocab_size: int, embed_dim: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, 0.02, size=(vocab_size, embed_dim))
        self.dW = np.zeros_like(self.W)
        self._ids_cache: np.ndarray | None = None

    def forward(self, token_ids: np.ndarray) -> np.ndarray:
        """
        token_ids: (B, T) integers
        Returns: (B, T, embed_dim)
        """
        # TODO 3: Cache token_ids and return gathered embeddings
        raise NotImplementedError("TODO 3: Implement EmbeddingLayer.forward")

    def backward(self, dout: np.ndarray) -> None:
        """
        dout: (B, T, embed_dim)
        Accumulates gradients into self.dW correctly even when token_ids has repeated IDs.
        """
        # TODO 4: Reset/accumulate sparse gradients into self.dW using np.add.at
        raise NotImplementedError("TODO 4: Implement EmbeddingLayer.backward")


def xavier_uniform(fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    """
    אתחול Glorot/Xavier אחיד: U[-limit, limit] כאשר limit = sqrt(6 / (fan_in + fan_out)).
    """
    # TODO 5: Implement Xavier uniform initialization
    raise NotImplementedError("TODO 5: Implement xavier_uniform")


def kaiming_normal(fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    """
    אתחול He/Kaiming נורמלי (עבור ReLU): N(0, std^2) כאשר std = sqrt(2 / fan_in).
    """
    # TODO 6: Implement Kaiming normal initialization
    raise NotImplementedError("TODO 6: Implement kaiming_normal")


def residual_proj_init(
    fan_in: int,
    fan_out: int,
    num_layers: int,
    rng: np.random.Generator,
    base_std: float = 0.02,
) -> np.ndarray:
    """
    אתחול מטריצת יציאה של Residual block (כגון W_o או down_proj) עם סקיילינג GPT-2:
    std = base_std / sqrt(2 * num_layers)
    """
    # TODO 7: Implement scaled residual projection initialization
    raise NotImplementedError("TODO 7: Implement residual_proj_init")
