"""
תרגיל 07.2 — SafeTensors, פיצול Checkpoints (Sharding), PyTorch Profiler ו-torch.compile
==================================================================================================

1. מטרת התרגיל והוראות ביצוע:
   בעבודה מעשית עם מודלים גדולים לא שומרים `pickle` (`.pt`/`.bin`), אלא עובדים עם
   `safetensors`, מפצלים משקולות ל-shards עם `index.json`, ומאתרים צווארי בקבוק
   עם `torch.profiler` ו-`torch.inference_mode()`.
   בתרגיל זה תממש:
   - `save_and_inspect_safetensors`: שמירת `state_dict` לפורמט `safetensors` וקריאת מטא-דאטה
     (שמות, צורות, dtypes) ישירות מה-header באמצעות `safe_open` **בלי לטעון את כל הטנסורים לזיכרון**!
   - `save_sharded_safetensors` & `load_sharded_safetensors`: פיצול `state_dict` לכמה קבצי
     `.safetensors` לפי תקרת בתים מקסימלית (`max_shard_bytes`) + כתיבת `model.safetensors.index.json`
     תקני (כמו Hugging Face Hub), וטעינה סלקטיבית/מלאה מתוכו.
   - `profile_model_cpu`: הרצת `torch.profiler.profile` על מודל PyTorch והחזרת רשימת
     הפעולות הכבדות ביותר (לפי `cpu_time_total`).

2. חומרי למידה ורענון מקדימים:
   - `safetensors` documentation (Hugging Face) — Memory-mapped zero-copy loading & security vs `pickle`.
   - Hugging Face Sharded Checkpoints (`model.safetensors.index.json` format: `metadata` + `weight_map`).
   - PyTorch Profiler (`torch.profiler.profile`, `ProfilerActivity.CPU`) & `torch.inference_mode()` vs `torch.no_grad()`.

3. חוזה מימדים / ממשק:
   - `save_and_inspect_safetensors(state_dict, path)` -> `dict[str, tuple[tuple[int, ...], str]]` (שם -> `(shape, dtype_str)`).
   - `save_sharded_safetensors(state_dict, output_dir, max_shard_bytes)` -> נתיב לקובץ `model.safetensors.index.json`.
   - `profile_model_cpu(fn, top_k=5)` -> רשימת טאפלים `(op_name, total_cpu_time_us)` ממוינת מהגבוה לנמוך.

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m07_ai_ecosystem_and_tooling/test_ex02_safetensors_profiling_and_compile.py`
   - שאלות לראיון:
     1) למה תעשיית ה-AI עברה מ-`.pt`/`.bin` (`pickle`) ל-`.safetensors`? (שתי סיבות: אבטחה וביצועים/mmap!)
     2) מה ההבדל בין `torch.no_grad()` ל-`torch.inference_mode()`?
     3) מה זה Graph Break ב-`torch.compile`, ואיך בודקים אם מודל מתקמפל נקי (`fullgraph=True`)?
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Callable
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def save_and_inspect_safetensors(
    state_dict: dict[str, torch.Tensor],
    file_path: str | Path,
) -> dict[str, tuple[tuple[int, ...], str]]:
    """
    1. שמור את `state_dict` ל-`file_path` באמצעות `safetensors.torch.save_file`.
    2. פתח את הקובץ לקריאת מטא-דאטה בלבד עם `safe_open(file_path, framework="pt", device="cpu")`
       והשתמש ב-`f.keys()` וב-`f.get_slice(k)` כדי לשלוף `(tuple(sl.get_shape()), str(sl.get_dtype()))`
       מבלי לטעון את הטנסורים עצמם ל-RAM!
    """
    # TODO 1: Save safetensors file and inspect shapes/dtypes via safe_open.get_slice
    raise NotImplementedError("TODO 1: Implement save_and_inspect_safetensors")


def save_sharded_safetensors(
    state_dict: dict[str, torch.Tensor],
    output_dir: str | Path,
    max_shard_bytes: int,
) -> Path:
    """
    פיצול `state_dict` לקבצי `.safetensors` כך שכל shard לא יחרוג מ-`max_shard_bytes`
    (אם טנסור בודד גדול בעצמו מ-`max_shard_bytes`, הוא מקבל shard משל עצמו):
      - שמות הקבצים: `model-00001-of-0000N.safetensors` וכו'.
      - צור קובץ `model.safetensors.index.json` במבנה התקני של Hugging Face:
        {"metadata": {"total_size": total_bytes}, "weight_map": {tensor_name: shard_filename, ...}}
    מחזיר: Path ל-`model.safetensors.index.json`.
    """
    # TODO 2: Partition state_dict into size-bounded shards, write safetensors files + index.json
    raise NotImplementedError("TODO 2: Implement save_sharded_safetensors")


def load_sharded_safetensors(index_path: str | Path) -> dict[str, torch.Tensor]:
    """
    קריאת `model.safetensors.index.json` וטעינת כל השארדים ל-`state_dict` מאוחד.
    """
    # TODO 3: Read weight_map from index.json and load unique shard files with load_file
    raise NotImplementedError("TODO 3: Implement load_sharded_safetensors")


def profile_model_cpu(fn: Callable[[], None], top_k: int = 5) -> list[tuple[str, float]]:
    """
    הרצת `fn()` תחת `torch.profiler.profile(activities=[ProfilerActivity.CPU])`
    והחזרת `top_k` הפעולות הכבדות ביותר כרשימת `(evt.key, float(evt.cpu_time_total))`
    ממוינת בסדר יורד לפי `cpu_time_total`.
    """
    # TODO 4: Run fn under torch.profiler.profile and return top_k sorted CPU events
    raise NotImplementedError("TODO 4: Implement profile_model_cpu")
