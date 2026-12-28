r"""
תרגיל 07.1 — Hugging Face Ecosystem לעומק: Tokenizers, Chat Templates, Left/Right Padding ו-KV-Cache
====================================================================================================

1. מטרת התרגיל והוראות ביצוע:
   עבודה שוטפת עם `transformers` ו-`tokenizers` של Hugging Face היא חובה לכל מפתח AI,
   אך רוב המפתחים נופלים במלכודות של `apply_chat_template`, `padding_side`, `position_ids`,
   וניהול ידני של `past_key_values`.
   בתרגיל זה תשתמש בספריות Hugging Face (`LlamaConfig`, `PreTrainedTokenizerFast`, `tokenizers`)
   מקומית על CPU (ללא צורך בהורדת משקולות מהרשת) כדי לממש:
   - `build_hf_fast_tokenizer`: בניית `PreTrainedTokenizerFast` מאפס (עטיפת `tokenizers.Tokenizer`)
     והגדרת `chat_template` (Jinja2) אמיתי של Hugging Face.
   - `apply_hf_chat_template_and_mask`: שימוש ב-`tokenizer.apply_chat_template` ובניית
     `(input_ids, labels)` מאומנים רק על תגובות ה-`assistant` (מיסוך `-100`).
   - `prepare_right_padded_sft_batch`: ריפוד ימני (Right Padding) לאימון SFT עם `attention_mask`
     ומיסוך `-100` ב-`labels` על טוקני הריפוד.
   - `prepare_left_padded_gen_batch`: ריפוד שמאלי (Left Padding) להסקת Batch עם חישוב מדויק
     של `position_ids` כך שמשפט קצר ומרוד יקבל את *אותם logits בדיוק* כמו משפט ללא ריפוד!
   - `hf_incremental_generate_greedy`: לולאת Greedy Generation ידנית מול ממשק HF (`use_cache=True`
     ו-`past_key_values`, Prefill + Decode צעד-אחר-צעד) והשוואה לפלט מלא.

2. חומרי למידה ורענון מקדימים:
   - Hugging Face `transformers` Docs: `PreTrainedTokenizerFast`, `apply_chat_template`, `LlamaConfig`, `past_key_values`.
   - Hugging Face `tokenizers` Docs: `WordLevel` / `BPE` / `PreTrainedTokenizerFast`.
   - Padding Side in LLMs: למה Training משתמש ב-Right Padding ו-Batch Generation ב-Left Padding + `position_ids`.

3. חוזה מימדים (Shape Contract):
   - `prepare_right_padded_sft_batch(sequences, pad_id)`:
     מחזיר `(input_ids: (B, T_max), attention_mask: (B, T_max), labels: (B, T_max))`
   - `prepare_left_padded_gen_batch(sequences, pad_id)`:
     מחזיר `(input_ids: (B, T_max), attention_mask: (B, T_max), position_ids: (B, T_max))`
   - `hf_incremental_generate_greedy(model, input_ids, max_new_tokens)`:
     `input_ids: (B, T)` -> `(B, T + max_new_tokens)`

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m07_ai_ecosystem_and_tooling/test_ex01_huggingface_transformers_and_chat.py`
   - שאלות לראיון:
     1) מה קורה אם מריצים `model.generate` על Batch של פרומפטים באורכים שונים עם **Right Padding** במקום **Left Padding**?
     2) למה כשמוסיפים Left Padding חייבים לספק גם `position_ids` מותאמים (ולא `0..T-1`) עבור RoPE?
     3) איך `apply_chat_template(..., add_generation_prompt=True)` שונה בזמן אימון (`SFT`) לעומת בזמן הסקה (`Inference`)?
"""

from __future__ import annotations
from dataclasses import dataclass
import math
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaConfig, PreTrainedTokenizerFast


@dataclass
class CausalLMOutputWithPast:
    logits: torch.Tensor
    past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None


class HFLlamaAttention(nn.Module):
    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def _apply_rope(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, d_h), position_ids: (B, T)
        d_h = x.shape[-1]
        half = d_h // 2
        theta = 10000.0 ** (-2.0 * torch.arange(0, half, dtype=x.dtype, device=x.device) / d_h)
        angles = position_ids.unsqueeze(-1).to(x.dtype) * theta  # (B, T, half)
        cos = torch.cos(angles).unsqueeze(1)
        sin = torch.sin(angles).unsqueeze(1)
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = self._apply_rope(q, position_ids)
        k = self._apply_rope(k, position_ids)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_cache = (k, v) if use_cache else None

        k_rep = k.repeat_interleave(self.num_groups, dim=1)
        v_rep = v.repeat_interleave(self.num_groups, dim=1)
        T_k = k_rep.shape[2]

        scores = (q @ k_rep.transpose(-1, -2)) / math.sqrt(self.head_dim)
        # Causal mask when T > 1
        if T > 1:
            causal = torch.triu(torch.full((T, T_k), float("-inf"), device=x.device), diagonal=T_k - T + 1)
            scores = scores + causal.unsqueeze(0).unsqueeze(0)
        if attention_mask is not None:
            # attention_mask: (B, T_k) with 1=keep, 0=pad
            pad_mask = (1.0 - attention_mask.to(scores.dtype)) * (-1e9)
            scores = scores + pad_mask[:, None, None, :]

        probs = F.softmax(scores, dim=-1)
        out = (probs @ v_rep).transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(out), new_cache


class HFLlamaForCausalLM(nn.Module):
    """
    Lightweight HF-interface CausalLM driven directly by `transformers.LlamaConfig`
    (runs identically across all PyTorch versions without CUDA/FP8 custom_op dependencies).
    """

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([HFLlamaAttention(config) for _ in range(config.num_hidden_layers)])
        self.norm = nn.LayerNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
        use_cache: bool = False,
    ) -> CausalLMOutputWithPast:
        B, T = input_ids.shape
        past_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0
        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + T, device=input_ids.device).unsqueeze(0).expand(B, T)

        h = self.embed_tokens(input_ids)
        new_caches = []
        for idx, layer in enumerate(self.layers):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            attn_out, layer_cache = layer(h, attention_mask, position_ids, past_kv=layer_past, use_cache=use_cache)
            h = h + attn_out
            if use_cache:
                new_caches.append(layer_cache)

        logits = self.lm_head(self.norm(h))
        return CausalLMOutputWithPast(logits=logits, past_key_values=tuple(new_caches) if use_cache else None)


CHATML_JINJA_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


def build_hf_fast_tokenizer(vocab_words: list[str]) -> PreTrainedTokenizerFast:
    """
    בניית `PreTrainedTokenizerFast` אמיתי של Hugging Face:
      1. צור מילון `{token: id}` הכולל את הטוקנים המיוחדים:
         `"<|pad|>"`, `"<|unk|>"`, `"<|im_start|>"`, `"<|im_end|>"`, `"\n"`,
         ואחריהם את כל המילים ב-`vocab_words`.
      2. עטוף עם `Tokenizer(WordLevel(vocab=..., unk_token="<|unk|>"))` ו-`Whitespace()` pre_tokenizer.
      3. עטוף ב-`PreTrainedTokenizerFast(tokenizer_object=..., pad_token="<|pad|>", unk_token="<|unk|>")`
         וקבע `fast_tok.chat_template = CHATML_JINJA_TEMPLATE`.
    """
    # TODO 1: Build Hugging Face WordLevel Tokenizer wrapped in PreTrainedTokenizerFast with chat_template
    raise NotImplementedError("TODO 1: Implement build_hf_fast_tokenizer")


def build_tiny_hf_llama(
    vocab_size: int = 128,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
) -> HFLlamaForCausalLM:
    """
    יצירת `LlamaConfig` של Hugging Face והרכבת `HFLlamaForCausalLM(config)` עם GQA.
    """
    # TODO 2: Construct LlamaConfig and return HFLlamaForCausalLM(config)
    raise NotImplementedError("TODO 2: Implement build_tiny_hf_llama")


def prepare_right_padded_sft_batch(
    sequences: list[list[int]],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    ריפוד ימני (Right Padding) עבור אימון SFT:
      - input_ids: מרופד מימין ב-`pad_token_id` עד לאורך המקסימלי `T_max`.
      - attention_mask: 1 לטוקנים אמיתיים, 0 לריפוד.
      - labels: זהה ל-input_ids, אך כל מיקומי הריפוד מקבלים `-100` (ignore_index).
    Returns: (input_ids, attention_mask, labels) as torch.long tensors of shape (B, T_max).
    """
    # TODO 3: Build right-padded input_ids, attention_mask, and -100 masked labels
    raise NotImplementedError("TODO 3: Implement prepare_right_padded_sft_batch")


def prepare_left_padded_gen_batch(
    sequences: list[list[int]],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    ריפוד שמאלי (Left Padding) עבור הסקת Batch (Generation):
      - input_ids: מרופד משמאל ב-`pad_token_id`.
      - attention_mask: 0 משמאל (בריפוד), 1 בטוקנים האמיתיים מימין.
      - position_ids: `attention_mask.cumsum(-1) - 1`, ומקומות ריפוד מוחלפים ב-0
        (כך שהטוקן האמיתי הראשון בכל שורה מתחיל ב-position_id = 0!).
    Returns: (input_ids, attention_mask, position_ids) as torch.long tensors of shape (B, T_max).
    """
    # TODO 4: Build left-padded input_ids, attention_mask, and RoPE-safe position_ids
    raise NotImplementedError("TODO 4: Implement prepare_left_padded_gen_batch")


@torch.no_grad()
def hf_incremental_generate_greedy(
    model: HFLlamaForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
) -> torch.Tensor:
    """
    לולאת Greedy Generation ידנית מול ממשק `use_cache=True` ו-`past_key_values`:
      1. שלב Prefill: העבר את `input_ids` כולו עם `use_cache=True` וקבל `logits` ו-`past_key_values`.
      2. בחר `next_token = argmax(logits[:, -1, :], dim=-1, keepdim=True)`.
      3. שלב Decode (`max_new_tokens - 1` פעמים): העבר *רק* את `next_token` (`shape (B, 1)`)
         יחד עם `past_key_values=past_key_values, use_cache=True`.
    Returns: full sequence `(B, T + max_new_tokens)`.
    """
    # TODO 5: Implement manual prefill + KV-cached decode loop
    raise NotImplementedError("TODO 5: Implement hf_incremental_generate_greedy")


def apply_hf_chat_template_and_mask(
    tokenizer: PreTrainedTokenizerFast,
    messages: list[dict[str, str]],
) -> tuple[list[int], list[int]]:
    """
    שימוש ב-`tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=False)`
    וקידוד עם `tokenizer.encode(..., add_special_tokens=False)`:
      - החזר `(input_ids, labels)` כך שרק הטוקנים השייכים לתוכן ה-`assistant`
        (כולל `<|im_end|>`) אינם ממוסכים, וכל טוקני `system`/`user` וכותרת `<|im_start|>assistant`
        מקבלים `-100` ב-`labels`!
    """
    # TODO 6: Use tokenizer.apply_chat_template & encode to produce (input_ids, masked_labels)
    raise NotImplementedError("TODO 6: Implement apply_hf_chat_template_and_mask")
