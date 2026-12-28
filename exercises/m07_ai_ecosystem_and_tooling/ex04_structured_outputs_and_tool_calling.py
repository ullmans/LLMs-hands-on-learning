"""
תרגיל 07.4 — Structured Outputs (Constrained Decoding), Pydantic Tool-Calling ו-Agent Loop
================================================================================================

1. מטרת התרגיל והוראות ביצוע:
   ביישומי AI מודרניים (Agents, Function Calling, Extraction), מודל שפה חייב להחזיר
   JSON תקני ומאומת לפי סכמה, ולהפעיל כלים בצורה אמינה.
   בתרגיל זה תממש את הצד ההנדסי שמאחורי הקלעים של Structured Outputs & Agents:
   - `EnumConstrainedLogitsProcessor`: מנגנון Constrained Decoding (בסגנון `transformers.LogitsProcessor`
     / vLLM / Outlines) שמוודא ברמת הלוג'יטים (על ידי מיסוך ב-`-inf`) שרק רצפי טוקנים
     חוקיים מרשימה מותרת (`allowed_sequences`) יכולים להיבחר בכל צעד דגימה!
   - `ToolRegistry` + `pydantic` Schema Validation: רישום כלים פונקציונליים עם Pydantic,
     ייצור סכמת JSON ל-LLM, וולידציה של קריאת כלי (כולל החזרת שגיאה מובנית ל-LLM לתיקון עצמי).
   - `run_agent_tool_loop`: לולאת Agent דטרמיניסטית (`LLM -> tool_call -> execute -> tool_result -> final_answer`)
     עם הגבלת `max_steps` וטיפול בשגיאות כלי/JSON בלי לקרוס.

2. חומרי למידה ורענון מקדימים:
   - Hugging Face `LogitsProcessor` API & Finite-State-Machine (FSM) Constrained Decoding (Outlines / XGrammar).
   - Pydantic v2 (`BaseModel`, `model_json_schema`, `model_validate`, `ValidationError`).
   - OpenAI / Anthropic Tool-Calling & ReAct Agent loop patterns.

3. חוזה מימדים / ממשק:
   - `EnumConstrainedLogitsProcessor(allowed_sequences)`: `__call__(generated_prefix, logits: (V,)) -> masked_logits: (V,)`
   - `ToolRegistry.execute_tool_call(name, raw_args_json)` -> מחזיר מחרוזת תוצאה או הודעת שגיאת ולידציה.

4. הישג נדרש ובדוק את עצמך לראיון:
   - הרץ: `pytest tests/m07_ai_ecosystem_and_tooling/test_ex04_structured_outputs_and_tool_calling.py`
   - שאלות לראיון:
     1) מה ההבדל בין Prompting לקבלת JSON, Retry-on-validation-error, לבין **Constrained Decoding** ברמת ה-Logits?
     2) למה סינון לוג'יטים (FSM/Grammar mask) ב-Structured Outputs עלול לפגוע לעתים באיכות ה-"Reasoning" אם לא נותנים למודל שדה `thinking`/`reasoning` *לפני* שדה התשובה הסופית?
     3) איך מבטיחים אבטחה ואמינות ב-Agent Tool Loop (שגיאות סכמה, לולאות אינסופיות, הרשאות)?
"""

from __future__ import annotations
import json
from typing import Any, Callable
import numpy as np
from pydantic import BaseModel, ValidationError


class EnumConstrainedLogitsProcessor:
    """
    LogitsProcessor שמכריח את המודל לייצר אך ורק אחד מהרצפים המותרים ב-`allowed_sequences`.
    בכל צעד: בדוק אילו רצפים מתאימים ל-`prefix` שנוצר עד כה, אסוף את הטוקנים הבאים
    האפשריים מתוכם, ואפס ל-`-np.inf` את כל שאר הטוקנים ב-`logits`!
    """

    def __init__(self, allowed_sequences: list[list[int]]) -> None:
        if not allowed_sequences:
            raise ValueError("allowed_sequences must not be empty")
        self.allowed_sequences = allowed_sequences

    def __call__(self, generated_prefix: list[int], logits: np.ndarray) -> np.ndarray:
        """
        generated_prefix: tokens generated so far (since constraint started)
        logits: 1D array of shape (vocab_size,)
        Returns: masked copy of logits where disallowed next tokens are set to -np.inf.
        """
        # TODO 1: Find matching prefixes in allowed_sequences, collect valid next token IDs, mask all others to -np.inf
        raise NotImplementedError("TODO 1: Implement EnumConstrainedLogitsProcessor.__call__")


class ToolSpec:
    def __init__(self, name: str, description: str, args_model: type[BaseModel], fn: Callable[[BaseModel], Any]) -> None:
        self.name = name
        self.description = description
        self.args_model = args_model
        self.fn = fn

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, name: str, description: str, args_model: type[BaseModel], fn: Callable[[BaseModel], Any]) -> None:
        self._tools[name] = ToolSpec(name, description, args_model, fn)

    def get_schemas(self) -> list[dict[str, Any]]:
        return [t.to_openai_schema() for t in self._tools.values()]

    def execute_tool_call(self, name: str, raw_arguments: str | dict[str, Any]) -> dict[str, Any]:
        """
        אימות והרצת קריאת כלי:
        1. אם `name` לא קיים ברישום -> החזר `{"ok": False, "error": f"Unknown tool: {name}"}`.
        2. אם `raw_arguments` הוא str -> בצע `json.loads` (תפוס `JSONDecodeError` והחזר `{"ok": False, "error": ...}`).
        3. אמת עם `tool.args_model.model_validate(args_dict)` (תפוס `ValidationError` והחזר `{"ok": False, "error": ...}`).
        4. הרץ `result = tool.fn(validated_args)` והחזר `{"ok": True, "result": result}`.
        """
        # TODO 2: Validate tool name, JSON parsing, Pydantic schema validation, and execute safely
        raise NotImplementedError("TODO 2: Implement ToolRegistry.execute_tool_call")


def run_agent_tool_loop(
    user_prompt: str,
    llm_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]],
    registry: ToolRegistry,
    max_steps: int = 5,
) -> tuple[str, list[dict[str, Any]]]:
    """
    לולאת Agent Tool-Calling:
      הודעת פתיחה: `messages = [{"role": "user", "content": user_prompt}]`.
      בכל צעד (עד `max_steps`):
        1. קרא ל-`resp = llm_fn(messages, registry.get_schemas())`.
        2. אם `"tool_call"` אינו ב-`resp` (או שהוא `None`):
           הוסף `{"role": "assistant", "content": resp["content"]}` והחזר `(resp["content"], messages)`.
        3. אם יש `tool_call = resp["tool_call"]` (`{"id": ..., "name": ..., "arguments": ...}`):
           הוסף הודעת assistant עם `tool_call`, הרץ `registry.execute_tool_call(...)`,
           והוסף הודעת `{"role": "tool", "tool_call_id": tool_call["id"], "name": tool_call["name"], "content": json.dumps(tool_res)}`.
      אם הגענו ל-`max_steps` בלי תשובה סופית, זרוק `RuntimeError("Max steps exceeded")`.
    """
    # TODO 3: Implement multi-turn agent tool execution loop with max_steps guard
    raise NotImplementedError("TODO 3: Implement run_agent_tool_loop")
