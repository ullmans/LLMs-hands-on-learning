r"""
תרגיל 05.4 — קוונטיזציה (INT8 / Group-wise INT4 / STE) ו-PEFT (LoRA & DoRA)
=================================================================================

1. מטרת התרגיל והוראות ביצוע:
   קוונטיזציה מאפשרת להריץ מודלים ענקיים על פחות זיכרון (ולא פעם מהר יותר ב-Decode),
   ו-LoRA/DoRA מאפשרים Fine-Tuning ב-1% מהזיכרון.
   בתרגיל זה תממש:
   - `quantize_absmax_int8` & `dequantize_absmax_int8`: קוונטיזציה סימטרית לטווח `[-127, 127]`.
   - `quantize_groupwise_uint4` & `dequantize_groupwise_uint4`: קוונטיזציה א-סימטרית לפי קבוצות
     (`group_size`) לטווח `[0, 15]` (סגנון GPTQ/AWQ).
   - `STELinear`: שימוש ב-**Straight-Through Estimator** (Custom `torch.autograd.Function`
     שמעגל קדימה ומעביר גרדיאנט כזהות אחורה עבור Quantization-Aware Training).
   - `LoRALinear` & `DoRALinear`: מימוש שכבות אדפטציה דלות-דרגה כולל אתחול תקין (`B=0`),
     אימות שמשקל הבסיס קפוא (`requires_grad=False`), ופונקציית `merge_weights()`.

2. חומרי למידה ורענון מקדימים:
   - "LLM.int8()" (Dettmers et al., 2022) & "SmoothQuant" / "AWQ" (Activation Outliers).
   - "LoRA: Low-Rank Adaptation of Large Language Models" (Hu et al., 2021).
   - "DoRA: Weight-Decomposed Low-Rank Adaptation" (Liu et al., 2024).
   - Straight-Through Estimator (Bengio et al., 2013).

3. חוזה מימדים (Shape Contract):
   - `quantize_absmax_int8(w: (Out, In))` -> `(w_q: int8 (Out, In), scale: (Out, 1))`
   - `quantize_groupwise_uint4(w: (Out, In), group_size)`:
     `In % group_size == 0` -> `(w_q: uint8 (Out, G, group_size) in [0, 15], scales: (Out, G, 1), zeros: (Out, G, 1))`
   - `LoRALinear(in_features, out_features, r, alpha)`: `x: (..., in_features)` -> `(..., out_features)`
   - `DoRALinear(in_features, out_features, r, alpha)`: `x: (..., in_features)` -> `(..., out_features)`

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m05_inference_and_optimizations/test_ex04_quantization_and_peft.py`
   - שאלות לראיון:
     1) למה ב-LoRA מאתחלים את $A$ בהפצה נורמלית ואת $B$ באפסים (ולא שניהם באפס או שניהם ברעש)?
     2) למה קוונטיזציה א-סימטרית לפי קבוצות (Group-wise INT4) מקטינה דרמטית את שגיאת ה-Outliers?
     3) מה מוסיף DoRA מעבר ל-LoRA (פירוק לגודל $m$ וכיוון $V/\|V\|$), ולמה זה מקרב את התנהגות האימון ל-Full Fine-Tuning?
"""

from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_absmax_int8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Per-row symmetric INT8 quantization:
      scale = max(|w|, axis=-1, keepdims=True) / 127.0  (handle zero row safely -> scale=1.0)
      w_q = clip(round(w / scale), -127, 127).astype(np.int8)
    Returns (w_q, scale).
    """
    # TODO 1: Implement per-row symmetric absmax INT8 quantization
    raise NotImplementedError("TODO 1: Implement quantize_absmax_int8")


def dequantize_absmax_int8(w_q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """
    Dequantize INT8 back to float64.
    """
    # TODO 2: Implement absmax INT8 dequantization
    raise NotImplementedError("TODO 2: Implement dequantize_absmax_int8")


def quantize_groupwise_uint4(
    w: np.ndarray,
    group_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Group-wise asymmetric 4-bit quantization (range [0, 15]):
    Reshape w (Out, In) -> (Out, G, group_size) where G = In // group_size.
    Per group:
      w_min = min(w_g, axis=-1, keepdims=True)
      w_max = max(w_g, axis=-1, keepdims=True)
      scale = (w_max - w_min) / 15.0  (if w_max == w_min -> scale = 1.0)
      zero  = w_min
      q = clip(round((w_g - zero) / scale), 0, 15).astype(np.uint8)
    Returns: (q, scale, zero)
    """
    # TODO 3: Implement group-wise asymmetric UINT4 quantization
    raise NotImplementedError("TODO 3: Implement quantize_groupwise_uint4")


def dequantize_groupwise_uint4(
    q: np.ndarray,
    scale: np.ndarray,
    zero: np.ndarray,
) -> np.ndarray:
    """
    Dequantize (Out, G, group_size) back to float64 (Out, G * group_size).
    """
    # TODO 4: Implement group-wise UINT4 dequantization
    raise NotImplementedError("TODO 4: Implement dequantize_groupwise_uint4")


class STERound(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        # TODO 5: Return torch.round(x)
        raise NotImplementedError("TODO 5: Implement STERound.forward")

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        # TODO 6: Pass gradient straight through unchanged (identity)
        raise NotImplementedError("TODO 6: Implement STERound.backward")


class LoRALinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, r: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        self.base.weight.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r

        # Note: A is (r, in_features), B is (out_features, r) so delta_W = B @ A has shape (out_features, in_features)
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        If merged: return self.base(x)
        Else: return self.base(x) + self.scaling * ((x @ lora_A.T) @ lora_B.T)
        """
        # TODO 7: Implement LoRALinear.forward
        raise NotImplementedError("TODO 7: Implement LoRALinear.forward")

    @torch.no_grad()
    def merge_weights(self) -> None:
        """
        Merge `scaling * (lora_B @ lora_A)` into `self.base.weight` and set `self.merged = True`.
        """
        # TODO 8: Implement weight merging for zero inference overhead
        raise NotImplementedError("TODO 8: Implement LoRALinear.merge_weights")


class DoRALinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, r: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        self.base.weight.requires_grad_(False)
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # Magnitude vector m initialized to row-norms (each output neuron's input weight vector norm)
        self.m = nn.Parameter(self.base.weight.detach().norm(p=2, dim=1, keepdim=True).squeeze(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        DoRA forward:
          W_adapted = self.base.weight + self.scaling * (self.lora_B @ self.lora_A)  # (out, in)
          row_norms = W_adapted.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)
          W_effective = (self.m.unsqueeze(1) / row_norms) * W_adapted
          return F.linear(x, W_effective)
        """
        # TODO 9: Implement DoRALinear.forward
        raise NotImplementedError("TODO 9: Implement DoRALinear.forward")
