"""
תרגיל 04.3 — Post-Training Alignment: SFT, DPO, GRPO (DeepSeek-R1) ומדדי הערכה (PPL & pass@k)
==================================================================================================

1. מטרת התרגיל והוראות ביצוע:
   שלב ה-Post-Training הוא המקום שבו מודל בסיס הופך לעוזר מדויק ולמודל חשיבה (Reasoning).
   בתרגיל זה תממש ב-PyTorch את שלושת ה-objectives המרכזיים בתעשייה כיום:
   - `sft_masked_loss`: חישוב Loss ב-Supervised Fine-Tuning רק על טוקני התשובה (מיסוך הפרומפט ב-`-100`).
   - `sequence_logprobs`: סיכום log-probabilities של רצף תשובה (אבן הבניין ל-DPO ו-RL).
   - `dpo_loss`: פונקציית ההפסד של Direct Preference Optimization (`chosen` vs `rejected` מול מודל ייחוס).
   - `grpo_loss`: **Group Relative Policy Optimization** (מנוע האימון של DeepSeek-R1):
     נרמול פרסים בקבוצה ללא Critic, יחס הסתברויות קצוץ (PPO-clip) + הערכת KL (k3 estimator).
   - `compute_perplexity` ו-`unbiased_pass_at_k`: מדדי הערכה סטנדרטיים.

2. חומרי למידה ורענון מקדימים:
   - "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (Rafailov et al., 2023).
   - "DeepSeekMath: Pushing the Limits of Mathematical Reasoning" (Shao et al., 2024 — GRPO).
   - "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" (2025).
   - "Evaluating Large Language Models Trained on Code" (Chen et al., 2021 — Unbiased `pass@k`).

3. חוזה מימדים (Shape Contract):
   - `sft_masked_loss(logits: (B, T, V), labels: (B, T), ignore_index=-100)` -> סקלר Tensor
   - `sequence_logprobs(logits: (B, T, V), labels: (B, T), ignore_index=-100)` -> `(B,)`
   - `dpo_loss(...)`: קלטים בצורה `(B,)` -> `(loss: scalar Tensor, chosen_rewards: (B,), rejected_rewards: (B,))`
   - `grpo_loss(log_probs, old_log_probs, ref_log_probs, rewards, action_mask, ...)`:
     `log_probs, old_log_probs, ref_log_probs, action_mask`: `(B, G, T)`
     `rewards`: `(B, G)` -> סקלר Tensor

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m04_training_and_post_training/test_ex03_post_training_sft_dpo_grpo.py`
   - שאלות לראיון:
     1) למה ב-DPO אין צורך ב-Reward Model נפרד וב-RL loop (PPO), ומה קורה כש-`beta` קטן מדי או גדול מדי?
     2) איך GRPO חוסך ~50% מזיכרון האימון לעומת PPO (למה לא צריך Value/Critic Model), ומתי זה עלול להיכשל (למשל כשכל `G` הדגימות שגויות)?
     3) למה ב-`pass@k` לא מחשבים פשוט `1` אם לפחות דגימה אחת מ-`k` הצליחה על `k` דגימות בלבד, אלא דוגמים `n >= k` ומשתמשים בנוסחה הקומבינטורית?
"""

from __future__ import annotations
import math
import torch
import torch.nn.functional as F


def sft_masked_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """
    Next-token Causal SFT loss:
    Shift logits to [:, :-1, :] and labels to [:, 1:], then compute Cross-Entropy
    ignoring `ignore_index` (prompt / padding tokens).
    """
    # TODO 1: Shift logits and labels and compute masked cross-entropy
    raise NotImplementedError("TODO 1: Implement sft_masked_loss")


def sequence_logprobs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """
    חישוב סכום ה-log-probabilities של טוקני היעד התקפים בכל דוגמה בבאץ'.
    Shift logits[:, :-1] and labels[:, 1:], mask out ignore_index, and sum along T.
    Returns shape (B,).
    """
    # TODO 2: Gather log_softmax probs at shifted valid target IDs and sum per sequence
    raise NotImplementedError("TODO 2: Implement sequence_logprobs")


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    DPO loss:
      pi_logratios = policy_chosen_logps - policy_rejected_logps
      ref_logratios = ref_chosen_logps - ref_rejected_logps
      logits = pi_logratios - ref_logratios
      loss = -F.logsigmoid(beta * logits).mean()
      chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps).detach()
      rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps).detach()
    Returns: (loss, chosen_rewards, rejected_rewards)
    """
    # TODO 3: Implement DPO loss and implicit reward diagnostics
    raise NotImplementedError("TODO 3: Implement dpo_loss")


def grpo_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    rewards: torch.Tensor,
    action_mask: torch.Tensor,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> torch.Tensor:
    """
    Group Relative Policy Optimization (GRPO) objective:
      1. Group-normalize rewards over group dimension G (dim=-1):
         adv = (rewards - mean) / (std + 1e-8)   -> shape (B, G, 1)
         (Note: if std == 0, adv should be 0 via eps division!)
      2. Ratio = exp(log_probs - old_log_probs)
      3. Clipped surrogate per token:
         surr1 = ratio * adv
         surr2 = clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv
         pg_obj = min(surr1, surr2)
      4. Non-negative KL estimator (k3):
         delta = ref_log_probs - log_probs
         kl = exp(delta) - delta - 1.0
      5. Token objective = -(pg_obj - kl_beta * kl)
      6. Masked average over valid tokens (`action_mask`):
         sum(token_loss * action_mask) / action_mask.sum().clamp(min=1.0)
    """
    # TODO 4: Implement GRPO loss over grouped completions
    raise NotImplementedError("TODO 4: Implement grpo_loss")


def compute_perplexity(avg_nll: float) -> float:
    """
    Perplexity = exp(avg_nll).
    """
    # TODO 5: Return math.exp(avg_nll)
    raise NotImplementedError("TODO 5: Implement compute_perplexity")


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """
    Unbiased estimator of pass@k given n total samples, c correct samples, and budget k:
      1.0 if (n - c) < k else 1.0 - comb(n - c, k) / comb(n, k).
    """
    # TODO 6: Implement unbiased pass@k using math.comb (validate 0 <= c <= n and 1 <= k <= n)
    raise NotImplementedError("TODO 6: Implement unbiased_pass_at_k")
