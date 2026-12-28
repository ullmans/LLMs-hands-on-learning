"""
תרגיל 02.2 — MHA, MQA, Grouped-Query Attention (GQA) ו-Multi-Head Latent Attention (MLA)
========================================================================================

1. מטרת התרגיל והוראות ביצוע:
   במודלים מודרניים צוואר הבקבוק בהסקה הוא גודל ה-KV-Cache. לשם כך התפתחו GQA
   (Llama-2/3, Qwen, Mistral) ו-MLA (DeepSeek-V2/V3).
   בתרגיל זה תממש:
   - `GroupedQueryAttention` (ב-NumPy עם `forward` ו-`backward` ידניים):
     כולל פיצול ראשים, שידור ראשי KV לקבוצות ראשי Q, וצמצום הגרדיאנטים חזרה (`sum` על פני ראשי הקבוצה) ב-`backward`!
   - `MultiHeadLatentAttention` (ב-PyTorch `nn.Module`):
     דחיסת $K, V$ לווקטור לטנטי צר `c_kv` (`d_c << H * d_h`), ושחזורם דרך מטריצות `W_uk, W_uv` (ללא חומר עזר או ספריות חיצוניות).

2. חומרי למידה ורענון מקדימים:
   - "Fast Transformer Decoding: One Write-Head is All You Need" (Shazeer, 2019 — MQA).
   - "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints" (Ainslie et al., 2023).
   - "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model" (2024 — סעיף 2.1 על MLA ו-KV Low-Rank Joint Compression).

3. חוזה מימדים (Shape Contract):
   - `GroupedQueryAttention(d_model, num_q_heads, num_kv_heads)`:
     `x: (B, T, d_model)` -> `out: (B, T, d_model)`
     `backward(dout)`: `(B, T, d_model)` -> `dx: (B, T, d_model)` + גרדיאנטים `dW_q, dW_k, dW_v, dW_o`.
   - `MultiHeadLatentAttention(d_model, num_heads, kv_latent_dim, head_dim)`:
     `x: (B, T, d_model)` -> `(out: (B, T, d_model), c_kv: (B, T, kv_latent_dim))`

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m02_attention_and_transformer/test_ex02_mha_mqa_gqa_mla.py`
   - שאלות לראיון:
     1) מה הקשר המספרי בין MHA, MQA ו-GQA מבחינת פרמטרי ההטלה וגודל ה-KV-Cache?
     2) במעבר אחורה של GQA, למה הגרדיאנט של כל ראש KV הוא הסכום על פני כל ראשי ה-Q בקבוצה שלו?
     3) איך טריק "מיזוג המשקולות" (Weight Absorption: $W_Q^T W_{UK}$) ב-MLA מאפשר לשמור ב-KV-Cache רק את `c_kv` בלי לשחזר את $K$ המלא בזמן Decode?
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn


class GroupedQueryAttention:
    """
    Causal Grouped-Query Attention implemented manually in NumPy (forward + backward).
    Note: When num_kv_heads == num_q_heads this is MHA; when num_kv_heads == 1 this is MQA.
    """

    def __init__(self, d_model: int, num_q_heads: int, num_kv_heads: int, seed: int = 0) -> None:
        if d_model % num_q_heads != 0 or num_q_heads % num_kv_heads != 0:
            raise ValueError("Invalid head dimensions for GQA.")
        self.d_model = d_model
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_q_heads
        self.kv_dim = num_kv_heads * self.head_dim
        self.group_size = num_q_heads // num_kv_heads

        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(d_model)
        self.W_q = rng.normal(0.0, scale, size=(d_model, d_model))
        self.W_k = rng.normal(0.0, scale, size=(d_model, self.kv_dim))
        self.W_v = rng.normal(0.0, scale, size=(d_model, self.kv_dim))
        self.W_o = rng.normal(0.0, scale, size=(d_model, d_model))

        self.dW_q = np.zeros_like(self.W_q)
        self.dW_k = np.zeros_like(self.W_k)
        self.dW_v = np.zeros_like(self.W_v)
        self.dW_o = np.zeros_like(self.W_o)
        self._cache: dict | None = None

    def forward(self, x: np.ndarray, causal: bool = True) -> np.ndarray:
        """
        x: (B, T, d_model)
        Returns: (B, T, d_model)
        """
        # TODO 1: Project Q/K/V, split heads, repeat KV across groups, run SDPA, merge heads, project O
        raise NotImplementedError("TODO 1: Implement GroupedQueryAttention.forward")

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """
        dout: (B, T, d_model)
        Computes dW_o, dW_q, dW_k, dW_v and returns dx: (B, T, d_model).
        Remember to sum dK_rep and dV_rep across each Q-head group back to (B, H_kv, T, head_dim)!
        """
        # TODO 2: Implement full manual backward pass for GQA
        raise NotImplementedError("TODO 2: Implement GroupedQueryAttention.backward")


class MultiHeadLatentAttention(nn.Module):
    """
    Simplified DeepSeek-style Multi-Head Latent Attention (MLA) in PyTorch:
    Compresses input hidden states into a low-rank latent c_kv of dim `kv_latent_dim`,
    then up-projects to per-head K and V. Only c_kv needs to be cached at inference!
    """

    def __init__(self, d_model: int, num_heads: int, kv_latent_dim: int, head_dim: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.kv_latent_dim = kv_latent_dim
        self.head_dim = head_dim

        self.w_q = nn.Linear(d_model, num_heads * head_dim, bias=False)
        self.w_dkv = nn.Linear(d_model, kv_latent_dim, bias=False)
        self.kv_norm = nn.RMSNorm(kv_latent_dim) if hasattr(nn, "RMSNorm") else nn.LayerNorm(kv_latent_dim)
        self.w_uk = nn.Linear(kv_latent_dim, num_heads * head_dim, bias=False)
        self.w_uv = nn.Linear(kv_latent_dim, num_heads * head_dim, bias=False)
        self.w_o = nn.Linear(num_heads * head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, causal: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, T, d_model)
        Returns:
          out:  (B, T, d_model)
          c_kv: (B, T, kv_latent_dim) — the compressed latent vector cached for decoding
        """
        # TODO 3: Compute Q, compressed c_kv = kv_norm(w_dkv(x)), up-project K/V, run attention, return (out, c_kv)
        raise NotImplementedError("TODO 3: Implement MultiHeadLatentAttention.forward")
