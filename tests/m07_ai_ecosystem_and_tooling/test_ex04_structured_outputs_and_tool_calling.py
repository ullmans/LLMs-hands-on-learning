import json
import numpy as np
import pytest
from pydantic import BaseModel, Field

from exercises.m07_ai_ecosystem_and_tooling.ex04_structured_outputs_and_tool_calling import (
    EnumConstrainedLogitsProcessor,
    ToolRegistry,
    run_agent_tool_loop,
)


def test_constrained_decoding_logits_processor():
    # Allowed answers: [1, 2] ("yes") or [1, 3, 4] ("no!")
    proc = EnumConstrainedLogitsProcessor(allowed_sequences=[[1, 2], [1, 3, 4]])
    logits = np.array([5.0, 1.0, 2.0, 3.0, 4.0, 9.0])

    # Step 0: prefix=[] -> only token 1 is allowed
    m0 = proc([], logits)
    assert np.isfinite(m0[1]) and np.all(np.isneginf(np.delete(m0, 1)))

    # Step 1: prefix=[1] -> only tokens 2 and 3 are allowed
    m1 = proc([1], logits)
    assert np.isfinite(m1[2]) and np.isfinite(m1[3])
    for idx in (0, 1, 4, 5):
        assert np.isneginf(m1[idx]), f"Disallowed token {idx} was not masked"

    # Step 2: prefix=[1, 3] -> only token 4 is allowed
    m2 = proc([1, 3], logits)
    assert np.isfinite(m2[4]) and np.all(np.isneginf(np.delete(m2, 4)))


def test_tool_registry_and_agent_loop_with_validation_recovery():
    class AddArgs(BaseModel):
        a: int = Field(..., description="First integer")
        b: int = Field(..., description="Second integer")

    reg = ToolRegistry()
    reg.register("add", "Add two integers", AddArgs, lambda args: args.a + args.b)

    schemas = reg.get_schemas()
    assert schemas[0]["function"]["name"] == "add"

    # Bad JSON & bad schema handling
    bad_json = reg.execute_tool_call("add", "{not valid json")
    assert bad_json["ok"] is False
    bad_schema = reg.execute_tool_call("add", '{"a": "oops"}')
    assert bad_schema["ok"] is False

    # Simulated LLM that makes a validation error on turn 1, recovers on turn 2, answers on turn 3
    turn = {"i": 0}

    def mock_llm(messages, tool_schemas):
        turn["i"] += 1
        if turn["i"] == 1:
            return {"tool_call": {"id": "call_1", "name": "add", "arguments": '{"a": 3}'}}  # missing b!
        if turn["i"] == 2:
            # Verify previous tool error was fed back
            last_tool_msg = json.loads(messages[-1]["content"])
            assert last_tool_msg["ok"] is False
            return {"tool_call": {"id": "call_2", "name": "add", "arguments": '{"a": 3, "b": 4}'}}
        last_tool_msg = json.loads(messages[-1]["content"])
        assert last_tool_msg == {"ok": True, "result": 7}
        return {"content": "The answer is 7."}

    final_answer, history = run_agent_tool_loop("What is 3 + 4?", mock_llm, reg, max_steps=5)
    assert final_answer == "The answer is 7."
    assert any(m["role"] == "tool" for m in history)

    with pytest.raises(RuntimeError):
        run_agent_tool_loop(
            "Loop forever",
            lambda msgs, sc: {"tool_call": {"id": "x", "name": "add", "arguments": '{"a":1,"b":2}'}},
            reg,
            max_steps=2,
        )
