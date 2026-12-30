"""
תרגיל 00.2 — חשבונאות פרמטרים, זיכרון אקטיבציות, KV-Cache, FLOPs, Roofline ו-Chinchilla
==========================================================================================

1. מטרת התרגיל והוראות ביצוע:
   מהנדס LLM בכיר חייב לדעת לחשב בראש (back-of-the-envelope) כמה זיכרון מודל צורך
   באימון ובהסקה, למה שלב ה-Prefill מוגבל חישוב (Compute-Bound) ושלב ה-Decode מוגבל
   רוחב-פס זיכרון (Memory-Bandwidth-Bound), וכמה דאטה צריך לאימון לפי תקציב FLOPs.
   בתרגיל זה תממש מחשבונים מדויקים ל:
   - ספירת פרמטרים במודל מודרני (SwiGLU + GQA + Tied/Untied Embeddings).
   - חישוב זיכרון אימון מינימלי (Weights + Gradients + AdamW States in FP32/BF16).
   - חישוב גודל KV-Cache לטוקן ולבאץ' (והאפקט של GQA).
   - חישוב FLOPs לאימון (`6 * N * D` קירוב מול חישוב מדויק) ו-Arithmetic Intensity.
   - מודל Roofline (השוואה מול Knee Point של החומרה) וחישוב MFU.
   - הקצאת משאבים אופטימלית לפי חוקי סקיילינג של Chinchilla.

2. חומרי למידה ורענון מקדימים:
   - "Training Compute-Optimal Large Language Models" (Hoffmann et al., 2022 — Chinchilla).
   - "Roofline: An Insightful Visual Performance Model" (Williams et al., 2009).
   - "Transformer Math 101" (EleutherAI blog) / "Reducing Activation Recomputation in Large Transformer Models" (Korthikanti et al., 2022).
   - "PaLM: Scaling Language Modeling with Pathways" — הגדרת MFU (Model FLOPs Utilization).

3. חוזה מימדים / ממשק (Interface Contract):
   - מחלקת `LlamaModelConfig` מגדירה ארכיטקטורת LLM תקנית.
   - כל פונקציה מחזירה מספרים מדויקים בבתים (`bytes`), מספר פרמטרים (`int`), או `float` (FLOPs/byte, MFU).

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m00_foundations/test_ex02_memory_flops_roofline.py`
   - שאלות לראיון:
     1) מודל 7B ב-BF16: כמה זיכרון תופסים המשקולות בלבד? וכמה תופס אימון Mixed-Precision עם AdamW (לפני אקטיבציות)?
     2) למה בהסקת טקסט ארוך עם Batch Size = 1 ה-GPU מנוצל רק ב-1%–5% מה-TFLOPS שלו?
     3) איך GQA (לדוגמה 8 ראשי KV במקום 32) משנה את ה-KV-Cache ואת ה-Arithmetic Intensity ב-Decode?
     4) מה זה Chinchilla optimal tokens-per-parameter ratio, ולמה מודלים מודרניים (כמו Llama-3) מאומנים הרבה מעבר ליחס הזה ("over-training")?
"""

from __future__ import annotations
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class LlamaModelConfig:
    vocab_size: int
    hidden_size: int          # D
    intermediate_size: int    # D_ff (SwiGLU inner dim)
    num_layers: int           # L
    num_q_heads: int          # H_q
    num_kv_heads: int         # H_kv
    tie_word_embeddings: bool = False

    @property
    def head_dim(self) -> int:
        assert self.hidden_size % self.num_q_heads == 0
        return self.hidden_size // self.num_q_heads


def count_parameters(cfg: LlamaModelConfig) -> int:
    """
    חישוב מספר הפרמטרים המדויק של מודל Llama-style (ללא bias בשכבות Linear):
    - Token embedding: V * D
    - Per layer (L פעמים):
      - Attention: Q (D * D), K (D * H_kv * d_h), V (D * H_kv * d_h), O (D * D)
      - SwiGLU MLP: gate_proj (D * D_ff), up_proj (D * D_ff), down_proj (D_ff * D)
      - 2 x RMSNorm weights: 2 * D
    - Final RMSNorm: D
    - LM Head: 0 אם tie_word_embeddings=True, אחרת V * D
    """
    # TODO 1: Compute exact parameter count

    # embedding parameters
    num_token_embedding_params = cfg.vocab_size * cfg.hidden_size

    # attention parameters
    num_q_params = cfg.hidden_size ** 2 
    num_k_params = cfg.hidden_size * cfg.num_kv_heads * cfg.head_dim
    num_v_params = cfg.hidden_size * cfg.num_kv_heads * cfg.head_dim
    num_O_params = cfg.hidden_size ** 2

    num_atten_params = num_q_params + num_k_params + num_v_params + num_O_params

    # MLP parameters
    num_gate_prog_params = cfg.hidden_size * cfg.intermediate_size
    num_up_proj_params = cfg.hidden_size * cfg.intermediate_size
    num_down_proj_params = cfg.hidden_size * cfg.intermediate_size

    num_mlp_params = num_gate_prog_params + num_up_proj_params + num_down_proj_params

    # norm layer
    rmsnorm_params = cfg.hidden_size

    final_rmsnorm_params = cfg.hidden_size

    lm_head_params = 0 if cfg.tie_word_embeddings else cfg.hidden_size * cfg.vocab_size

    all_params = num_token_embedding_params + \
                cfg.num_layers * (num_atten_params + num_mlp_params + 2 * rmsnorm_params) + \
                final_rmsnorm_params + \
                lm_head_params

    return all_params


def training_static_memory_bytes(num_params: int, mixed_precision_adamw: bool = True) -> int:
    """
    חישוב הזיכרון הסטטי באימון (לפני אקטיבציות):
    - אם mixed_precision_adamw=True (סגנון BF16/FP16 + AdamW):
      - משקולות ב-BF16: 2 bytes/param
      - גרדיאנטים ב-BF16: 2 bytes/param
      - AdamW FP32 master weights + m + v: 4 + 4 + 4 = 12 bytes/param
      סה"כ: 16 bytes/param.
    - אם mixed_precision_adamw=False (Pure FP32 + AdamW):
      - משקולות (4) + גרדיאנטים (4) + m (4) + v (4) = 16 bytes/param (גם כן 16! שים לב למה ב-FP32 אין צורך בעותק master נפרד).
    """
    # TODO 2: Return exact static training memory in bytes
    return int(16 * num_params) #it's 16 anyway.
    

def kv_cache_bytes(
    cfg: LlamaModelConfig,
    batch_size: int,
    seq_len: int,
    bytes_per_element: int = 2,
    ) -> int:
    """
    גודל ה-KV-Cache בבתים עבור batch נתון באורך רצף seq_len:
    2 (עבור K וגם V) * num_layers * batch_size * seq_len * num_kv_heads * head_dim * bytes_per_element.
    """
    # TODO 3: Compute KV-cache memory footprint in bytes
    return 2 * cfg.num_layers * batch_size * seq_len * cfg.num_kv_heads * cfg.head_dim * bytes_per_element


def training_flops_approx(num_params: int, num_tokens: int) -> float:
    """
    כלל האצבע הסטנדרטי לחישוב FLOPs של אימון Transformer צפוף:
    C = 6 * N * D (כאשר 2*N*D עבור Forward ו-4*N*D עבור Backward כולל weight & activation grads).
    """
    # TODO 4: Return 6 * N * D as float
    return float(6 * num_params * num_tokens)


def arithmetic_intensity(flops: float, bytes_moved: float) -> float:
    """
    Arithmetic Intensity (FLOPs / Byte).
    """
    # TODO 5: Compute flops / bytes_moved (raise ValueError if bytes_moved <= 0)
    
    if bytes_moved <= 0:
        raise ValueError("there are not any bytes moved")

    return flops / bytes_moved
    

def is_compute_bound(
    flops: float,
    bytes_moved: float,
    peak_flops_per_sec: float,
    hbm_bandwidth_bytes_per_sec: float,
) -> bool:
    """
    קביעה לפי מודל ה-Roofline האם הפעולה היא Compute-Bound (True) או Memory-Bandwidth-Bound (False).
    השווה את ה-Arithmetic Intensity מול ה-Ridge/Knee Point של החומרה (peak_flops / bandwidth).
    """
    # TODO 6: Compare arithmetic intensity against hardware ridge point

    return True if (flops / bytes_moved) > (peak_flops_per_sec / hbm_bandwidth_bytes_per_sec) else False


def compute_mfu(
    num_params: int,
    tokens_per_sec: float,
    peak_hardware_flops_per_sec: float,
) -> float:
    """
    חישוב Model FLOPs Utilization (MFU) באימון:
    (6 * num_params * tokens_per_sec) / peak_hardware_flops_per_sec.
    """
    # TODO 7: Compute MFU ratio

    return (6 * num_params * tokens_per_sec) / peak_hardware_flops_per_sec


def chinchilla_optimal_split(compute_budget_flops: float, tokens_per_param: float = 20.0) -> tuple[float, float]:
    """
    בהינתן תקציב חישוב C (ב-FLOPs) ויחס טוקנים לפרמטר k (ברירת מחדל Chinchilla: ~20 טוקנים לפרמטר):
    מתוך המשוואה C = 6 * N * D וגם D = k * N, מצא את (N_opt, D_opt).
    """
    # TODO 8: Solve for (N_opt, D_opt) analytically


    # c = 6nd = 6nkn -> n = sqrt(c/6k)
    n = math.sqrt(compute_budget_flops / (6*tokens_per_param))

    d = n * tokens_per_param
    
    return (float(n), float(d))