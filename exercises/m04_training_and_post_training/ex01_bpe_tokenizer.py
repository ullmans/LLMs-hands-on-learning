"""
תרגיל 04.1 — בניית Byte-Level BPE Tokenizer מאפס
==================================================

1. מטרת התרגיל והוראות ביצוע:
   טוקניזציה קובעת את אורך הרצפים, את גודל מטריצות ה-Embedding וה-LM Head,
   ואפילו באגים עדינים של רווחים/שפות/קוד.
   בתרגיל זה תממש Byte-Level Byte-Pair Encoding (סגנון GPT-2 / Llama-3):
   - אתחול אוצר המילים הבסיסי מ-256 בתים (`0..255`).
   - `train(text, vocab_size)`: ספירת זוגות סמוכים ומיזוג איטרטיבי של הזוג השכיח ביותר
     עד להגעה ל-`vocab_size`.
   - `encode(text)` ו-`decode(ids)`: קידוד לפי סדר המיזוגים שנלמד ושחזור מדויק של טקסט UTF-8
     (כולל `errors="replace"` במקרה של בתים לא תקינים חלקיים).
   - `register_special_tokens` & `encode_with_special`: טיפול ב-`<|endoftext|>` / `<|im_start|>`.

2. חומרי למידה ורענון מקדימים:
   - "Neural Machine Translation of Rare Words with Subword Units" (Sennrich et al., 2016).
   - "Language Models are Unsupervised Multitask Learners" (GPT-2, Radford et al., 2019 — Byte-level BPE).
   - Andrej Karpathy — "Let's build the GPT Tokenizer" (minbpe).

3. חוזה מימדים / ממשק:
   - `vocab_size >= 256`.
   - `decode(encode(s)) == s` לכל מחרוזת Unicode חוקית (Round-trip lossless!).

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m04_training_and_post_training/test_ex01_bpe_tokenizer.py`
   - שאלות לראיון:
     1) למה GPT-2/Llama עברו ל-Byte-level BPE במקום Character-level BPE (איך זה פותר `<unk>`)?
     2) למה במודלים מודרניים (Llama-3: 128k, Qwen: 151k) הגדילו מאוד את גודל אוצר המילים לעומת 32k? מה הטרייד-אוף בזיכרון מול מהירות Inference?
     3) למה ב-`encode` חובה למזג זוגות לפי *סדר היצירה שלהם באימון* (lowest merge index) ולא לפי שכיחות מקומית בטקסט הקלט?
"""

from __future__ import annotations
import re


class ByteBPETokenizer:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {idx: bytes([idx]) for idx in range(256)}
        self.special_tokens: dict[str, int] = {}
        self.inverse_special_tokens: dict[int, str] = {}

    def train(self, text: str, vocab_size: int) -> None:
        """
        אימון מיזוגי BPE החל מ-256 בתים עד להשלמת `vocab_size` טוקנים.
        עדכן את `self.merges` ואת `self.vocab`.
        """
        # TODO 1: Validate vocab_size >= 256, count adjacent pairs, merge most frequent pair iteratively
        raise NotImplementedError("TODO 1: Implement ByteBPETokenizer.train")

    def encode(self, text: str) -> list[int]:
        """
        קידוד מחרוזת לרשימת token IDs לפי `self.merges` (מהמיזוג המוקדם ביותר למאוחר).
        """
        # TODO 2: Convert UTF-8 bytes to initial IDs and iteratively apply earliest learned merge
        raise NotImplementedError("TODO 2: Implement ByteBPETokenizer.encode")

    def decode(self, ids: list[int]) -> str:
        """
        פענוח רשימת IDs חזרה למחרוזת (תומך גם ב-special tokens).
        """
        # TODO 3: Concatenate token bytes (and special token UTF-8 bytes) and decode with errors="replace"
        raise NotImplementedError("TODO 3: Implement ByteBPETokenizer.decode")

    def register_special_tokens(self, special_tokens: dict[str, int]) -> None:
        self.special_tokens = dict(special_tokens)
        self.inverse_special_tokens = {v: k for k, v in special_tokens.items()}

    def encode_with_special(self, text: str) -> list[int]:
        """
        פיצול הטקסט סביב `self.special_tokens` וקידוד הטקסט הרגיל בין לבין עם `self.encode`.
        """
        # TODO 4: Split text on registered special tokens (re.escape) and encode segments
        raise NotImplementedError("TODO 4: Implement ByteBPETokenizer.encode_with_special")
