r"""
תרגיל 03.3 — Linear Attention, צורה רקורנטית vs מקבילית, ו-Gated Delta Rule (גשר ל-SSM/Mamba)
====================================================================================================

1. מטרת התרגיל והוראות ביצוע:
   אחת המגמות החמות כיום היא ארכיטקטורות לינאריות והיברידיות (כגון Mamba-2, Gated DeltaNet,
   Qwen-Next/Jamba) שמחליפות את הסיבוכיות הריבועית $O(T^2)$ של Softmax Attention בזיכרון
   מצב קבוע (Recurrent State $S_t \in \mathbb{R}^{d_k \times d_v}$).
   בתרגיל זה תממש ותוכיח שקילות בין שני מצבי החישוב:
   - `linear_attention_parallel`: חישוב מקבילי בצורת מטריצת Attention מסווכת ($\phi(Q)\phi(K)^T \odot M_{\text{causal}}$)
     כאשר $\phi(x) = \text{ELU}(x) + 1 > 0$.
   - `linear_attention_recurrent`: חישוב צעד-אחר-צעד (O(T) בזמן ו-O(1) בזיכרון להסקת טוקן!) עם
     מצב חוזר $S_t = S_{t-1} + \phi(k_t) v_t^T$ ונרמול $z_t = z_{t-1} + \phi(k_t)$.
   - `gated_delta_step`: צעד עדכון מודרני בסגנון **Gated Delta Rule** (שדעוך $\alpha$ + תיקון שגיאת זיכרון $\beta$).

2. חומרי למידה ורענון מקדימים:
   - "Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention" (Katharopoulos et al., 2020).
   - "Gated Delta Networks: Improving Mamba2 with Delta Rule" (Yang et al., 2024).
   - הדואליות בין Matrix Form (Chunk/Parallel Training) ל-Recurrent State Form (Constant-Memory Inference).

3. חוזה מימדים (Shape Contract):
   - `q, k, v`: `(B, H, T, D)`
   - `linear_attention_parallel(q, k, v)` -> `(B, H, T, D)`
   - `linear_attention_recurrent(q, k, v)` -> `(B, H, T, D)` (זהה לחלוטין למקבילי!)
   - `gated_delta_step(state, k_t, v_t, alpha_t, beta_t)`:
     `state: (B, H, D, D)`, `k_t: (B, H, D)`, `v_t: (B, H, D)`, `alpha_t, beta_t: (B, H, 1)` -> `new_state: (B, H, D, D)`

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m03_moe_and_modern_arch/test_ex03_linear_attention_and_ssm.py`
   - שאלות לראיון:
     1) למה אסור להפעיל את הטריק האסוציאטיבי $(QK^T)V = Q(K^TV)$ ב-Softmax Attention רגיל, ומתי זה כן עובד?
     2) מה המגבלה של Linear Attention קלאסי (בלי Gate/Decay ובלי Delta Rule) בזיכרון לטווח ארוך (Associative Recall)?
     3) למה ב-Gated DeltaNet מחסרים תחילה את החיזוי הקיים $S k_t$ מהערך $v_t$ לפני העדכון?
"""

from __future__ import annotations
import numpy as np


def elu_plus_one(x: np.ndarray) -> np.ndarray:
    """
    Feature map phi(x) = elu(x) + 1 = x + 1 for x > 0, else exp(x).
    Always strictly positive.
    """
    # TODO 1: Implement phi(x) = np.where(x > 0, x + 1.0, np.exp(x))
    raise NotImplementedError("TODO 1: Implement elu_plus_one")


def linear_attention_parallel(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Parallel O(T^2 * D) causal linear attention:
      Q' = phi(q), K' = phi(k)
      A = tril(Q' @ K'^T)
      numerator = A @ v
      denominator = A.sum(axis=-1, keepdims=True) + eps
      return numerator / denominator
    """
    # TODO 2: Implement parallel causal linear attention
    raise NotImplementedError("TODO 2: Implement linear_attention_parallel")


def linear_attention_recurrent(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Recurrent O(T * D^2) causal linear attention with constant-size state S:
      For t = 0 .. T-1:
        S = S + einsum('bhd,bhe->bhde', k'_t, v_t)
        z = z + k'_t
        num_t = einsum('bhd,bhde->bhe', q'_t, S)
        den_t = sum(q'_t * z, axis=-1, keepdims=True) + eps
        out_t = num_t / den_t
    """
    # TODO 3: Implement recurrent causal linear attention
    raise NotImplementedError("TODO 3: Implement linear_attention_recurrent")


def gated_delta_step(
    state: np.ndarray,
    k_t: np.ndarray,
    v_t: np.ndarray,
    alpha_t: np.ndarray,
    beta_t: np.ndarray,
) -> np.ndarray:
    """
    Single recurrent step of Gated Delta Rule (associative memory update):
      1. Decay previous state: S_decayed = alpha_t[..., None] * state
      2. Predict current value from memory: v_pred = einsum('bhde,bhd->bhe', S_decayed, k_t)
      3. Error signal: err = v_t - v_pred
      4. Delta update: S_new = S_decayed + beta_t[..., None] * einsum('bhd,bhe->bhde', k_t, err)
    Shapes:
      state:   (B, H, D, D)
      k_t,v_t: (B, H, D)
      alpha_t, beta_t: (B, H, 1)
    """
    # TODO 4: Implement Gated Delta Rule state update
    raise NotImplementedError("TODO 4: Implement gated_delta_step")
