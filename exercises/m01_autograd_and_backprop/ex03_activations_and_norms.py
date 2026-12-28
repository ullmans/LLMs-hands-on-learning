"""
תרגיל 01.3 — פונקציות אקטיבציה (GELU, SiLU, SwiGLU) ונורמליזציות (LayerNorm, RMSNorm, QK-Norm)
==================================================================================================

1. מטרת התרגיל והוראות ביצוע:
   ב-LLMs מודרניים (Llama, Gemma, Qwen, DeepSeek) משתמשים ב-RMSNorm במקום LayerNorm
   וב-SwiGLU במקום ReLU/GELU קלאסי, ולעתים מוסיפים QK-Norm לייצוב Attention logits.
   בתרגיל זה תממש `forward` ו-`backward` ידניים לחלוטין ב-NumPy עבור:
   - `gelu_tanh` (קירוב tanh הסטנדרטי: `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`).
   - `silu` (`x * sigmoid(x)`).
   - `SwiGLU` (שלוש הטלות לינאריות: `down(silu(gate(x)) * up(x))`).
   - `LayerNorm` (נורמליזציה לפי ממוצע ושונות + `gamma`, `beta`, כולל נגזרת צולבת מדויקת).
   - `RMSNorm` (ללא ממוצע וללא `beta` — חוסך חישוב ושומר על אינוואריאנטיות סקיילינג).

2. חומרי למידה ורענון מקדימים:
   - "GLU Variants Improve Transformer" (Shazeer, 2020 — SwiGLU).
   - "Root Mean Square Layer Normalization" (Zhang & Sennrich, 2019 — RMSNorm).
   - "On Layer Normalization in the Transformer Architecture" (Xiong et al., 2020 — Pre-LN vs Post-LN).
   - "Scaling Vision Transformers to 22 Billion Parameters" (Dehghani et al., 2023 — QK-Norm).

3. חוזה מימדים (Shape Contract):
   - `gelu_tanh_forward/backward`: `(...,)` -> `(...,)`
   - `silu_forward/backward`: `(...,)` -> `(...,)`
   - `SwiGLU(d_model, d_ff)`: `(B, T, d_model)` -> `(B, T, d_model)`
   - `LayerNorm(d_model)`: `(..., d_model)` -> `(..., d_model)` עם `gamma, beta: (d_model,)`
   - `RMSNorm(d_model)`: `(..., d_model)` -> `(..., d_model)` עם `gamma: (d_model,)`

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m01_autograd_and_backprop/test_ex03_activations_and_norms.py`
   - שאלות לראיון:
     1) למה ב-SwiGLU (שלוש מטריצות במקום שתיים) נהוג להקטין את `d_ff` מ-`4 * D` ל-`~8/3 * D`?
     2) למה ב-`LayerNorm` וב-`RMSNorm` הנגזרת של איבר אחד $x_i$ תלויה גם בשאר האיברים $x_j$ בווקטור?
     3) מה היתרון של Pre-Norm על Post-Norm באימון, ומתי מוסיפים QK-Norm?
"""

from __future__ import annotations
import numpy as np


def gelu_tanh_forward(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    GELU (tanh approximation). Returns (output, cache_x).
    """
    # TODO 1: Implement GELU tanh forward
    raise NotImplementedError("TODO 1: Implement gelu_tanh_forward")


def gelu_tanh_backward(dout: np.ndarray, cache_x: np.ndarray) -> np.ndarray:
    """
    Exact derivative of GELU tanh approximation multiplied by dout.
    """
    # TODO 2: Implement GELU tanh backward
    raise NotImplementedError("TODO 2: Implement gelu_tanh_backward")


def silu_forward(x: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """
    SiLU / Swish: x * sigmoid(x). Returns (output, (x, sigmoid_x)).
    """
    # TODO 3: Implement numerically stable SiLU forward
    raise NotImplementedError("TODO 3: Implement silu_forward")


def silu_backward(dout: np.ndarray, cache: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """
    Backward of SiLU: d/dx [x * sig(x)] = sig(x) + x * sig(x) * (1 - sig(x)).
    """
    # TODO 4: Implement SiLU backward
    raise NotImplementedError("TODO 4: Implement silu_backward")


class SwiGLU:
    def __init__(self, d_model: int, d_ff: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(d_model)
        self.W_gate = rng.normal(0.0, scale, size=(d_model, d_ff))
        self.W_up = rng.normal(0.0, scale, size=(d_model, d_ff))
        self.W_down = rng.normal(0.0, 1.0 / np.sqrt(d_ff), size=(d_ff, d_model))

        self.dW_gate = np.zeros_like(self.W_gate)
        self.dW_up = np.zeros_like(self.W_up)
        self.dW_down = np.zeros_like(self.W_down)
        self._cache: dict | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        SwiGLU(x) = (silu(x @ W_gate) * (x @ W_up)) @ W_down
        """
        # TODO 5: Implement SwiGLU forward and cache intermediates for backward
        raise NotImplementedError("TODO 5: Implement SwiGLU.forward")

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """
        Compute dW_down, dW_up, dW_gate and return dx.
        """
        # TODO 6: Implement SwiGLU backward
        raise NotImplementedError("TODO 6: Implement SwiGLU.backward")


class LayerNorm:
    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        self.eps = eps
        self.gamma = np.ones((d_model,), dtype=np.float64)
        self.beta = np.zeros((d_model,), dtype=np.float64)
        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta = np.zeros_like(self.beta)
        self._cache: tuple | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Normalize over last dimension (-1): y = gamma * (x - mean) / std + beta
        """
        # TODO 7: Implement LayerNorm forward
        raise NotImplementedError("TODO 7: Implement LayerNorm.forward")

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """
        Compute dgamma, dbeta (summed over all leading dims) and return dx.
        """
        # TODO 8: Implement LayerNorm backward
        raise NotImplementedError("TODO 8: Implement LayerNorm.backward")


class RMSNorm:
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        self.eps = eps
        self.gamma = np.ones((d_model,), dtype=np.float64)
        self.dgamma = np.zeros_like(self.gamma)
        self._cache: tuple | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        RMSNorm(x) = gamma * x / sqrt(mean(x^2, axis=-1, keepdims=True) + eps)
        """
        # TODO 9: Implement RMSNorm forward
        raise NotImplementedError("TODO 9: Implement RMSNorm.forward")

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """
        Compute dgamma and return dx.
        """
        # TODO 10: Implement RMSNorm backward
        raise NotImplementedError("TODO 10: Implement RMSNorm.backward")
