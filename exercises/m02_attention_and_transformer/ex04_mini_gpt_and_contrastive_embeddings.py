"""
תרגיל 02.4 — בניית Mini-Llama שלם, אימון Overfit, ו-Contrastive Embeddings (InfoNCE)
========================================================================================

1. מטרת התרגיל והוראות ביצוע:
   הגיע הזמן לחבר את כל החתיכות למודל שפה מודרני אמיתי ב-PyTorch (ללא `nn.Transformer`
   וללא `F.scaled_dot_product_attention` — אתה בונה את הבלוקים והקשב בעצמך!),
   ובנוסף לממש **Dense Embeddings + Contrastive InfoNCE Loss** (הבסיס לכל מודלי Retrieval / RAG / CLIP):
   - `LlamaBlock`: Pre-RMSNorm + Causal Attention with RoPE + Residual + Pre-RMSNorm + SwiGLU + Residual.
   - `MiniLlamaLM`: Token Embedding + N שכבות `LlamaBlock` + Final RMSNorm + Tied/Untied LM Head.
   - `train_overfit_step`: הרצת צעד אימון מלא על רצף טקסט קצר כדי לוודא שהמודל מסוגל להוריד Loss קרוב ל-0.
   - `contrastive_infonce_loss`: נרמול L2 של Embedding שאילתה ומסמך, חישוב Cosine Similarity Matrix `(B, B)`,
     חלוקה ב-`temperature`, וחישוב Cross-Entropy סימטרי מול האלכסון הראשי (In-batch Negatives).

2. חומרי למידה ורענון מקדימים:
   - "LLaMA: Open and Efficient Foundation Language Models" (Touvron et al., 2023).
   - "Learning Transferable Visual Models From Natural Language Supervision" (Radford et al., 2021 — CLIP / InfoNCE).
   - "Text Embeddings by Weakly-Supervised Contrastive Pre-training" (Wang et al., 2022 — E5 / In-batch negatives).

3. חוזה מימדים (Shape Contract):
   - `MiniLlamaLM(vocab_size, d_model, num_heads, d_ff, num_layers, max_seq_len)`:
     `forward(input_ids: (B, T))` -> `logits: (B, T, vocab_size)`
   - `contrastive_infonce_loss(query_emb: (B, D), doc_emb: (B, D), temperature: float)`:
     מחזיר `(loss: scalar Tensor, acc: float)` כאשר `acc` הוא שיעור הזיהוי הנכון של הזוג החיובי.

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m02_attention_and_transformer/test_ex04_mini_gpt_and_contrastive_embeddings.py`
   - שאלות לראיון:
     1) למה Pre-Norm מאפשר ל-Gradients לזרום בצורה נקייה מהשכבה האחרונה לראשונה, ומה עלול לקרות ב-Post-Norm בלי Warmup?
     2) ב-InfoNCE עם In-batch Negatives, מה קורה כשמגדילים את Batch Size מ-64 ל-8192? ומה התפקיד של `temperature` ($\tau$)?
     3) איך מפיקים Embedding למשפט מתוך Transformer (CLS token vs Mean Pooling vs Last-Token Pooling במודל Causal)?
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNormTorch(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO 1: Implement RMSNorm in PyTorch
        raise NotImplementedError("TODO 1: Implement RMSNormTorch.forward")


class SwiGLUMlpTorch(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO 2: Implement SwiGLU MLP forward
        raise NotImplementedError("TODO 2: Implement SwiGLUMlpTorch.forward")


class CausalSelfAttentionRoPE(nn.Module):
    def __init__(self, d_model: int, num_heads: int, max_seq_len: int) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        # Register RoPE cos/sin buffers (max_seq_len, head_dim // 2)
        theta = 10000.0 ** (-2.0 * torch.arange(0, self.head_dim // 2, dtype=torch.float32) / self.head_dim)
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        angles = torch.outer(pos, theta)
        self.register_buffer("cos", torch.cos(angles), persistent=False)
        self.register_buffer("sin", torch.sin(angles), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, d_model)
        Must compute manual Q@K^T / sqrt(d_h) + causal mask -> softmax -> @ V (no F.scaled_dot_product_attention).
        """
        # TODO 3: Project Q/K/V, split heads, apply RoPE to Q and K, compute causal attention, merge heads, project O
        raise NotImplementedError("TODO 3: Implement CausalSelfAttentionRoPE.forward")


class LlamaBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, max_seq_len: int) -> None:
        super().__init__()
        self.attn_norm = RMSNormTorch(d_model)
        self.attn = CausalSelfAttentionRoPE(d_model, num_heads, max_seq_len)
        self.mlp_norm = RMSNormTorch(d_model)
        self.mlp = SwiGLUMlpTorch(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO 4: Implement Pre-Norm residual block
        raise NotImplementedError("TODO 4: Implement LlamaBlock.forward")


class MiniLlamaLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        max_seq_len: int,
        tie_weights: bool = True,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([LlamaBlock(d_model, num_heads, d_ff, max_seq_len) for _ in range(num_layers)])
        self.norm = RMSNormTorch(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        input_ids: (B, T) long tensor
        Returns logits: (B, T, vocab_size)
        """
        # TODO 5: Embed tokens, pass through blocks + final norm, project to logits
        raise NotImplementedError("TODO 5: Implement MiniLlamaLM.forward")


def contrastive_infonce_loss(
    query_emb: torch.Tensor,
    doc_emb: torch.Tensor,
    temperature: float = 0.07,
) -> tuple[torch.Tensor, float]:
    """
    Symmetric Contrastive InfoNCE Loss (CLIP / Bi-Encoder retrieval style):
    1. L2-normalize query_emb (B, D) and doc_emb (B, D).
    2. Compute logits = (q_norm @ d_norm.T) / temperature  -> shape (B, B).
    3. Labels are arange(B) (i-th query matches i-th document).
    4. Loss = 0.5 * (CE(logits, labels) + CE(logits.T, labels)).
    5. Accuracy = fraction of queries whose argmax similarity is on the diagonal.
    """
    # TODO 6: Implement L2 normalization, scaled similarity matrix, symmetric InfoNCE loss, and diagonal accuracy
    raise NotImplementedError("TODO 6: Implement contrastive_infonce_loss")
