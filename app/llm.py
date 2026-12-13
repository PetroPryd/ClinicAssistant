import json
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import anthropic

from app.config import CLAUDE_EFFORT, CLAUDE_MODEL

MAX_TOOL_ROUNDS = 6  # safety limit so a confused model can't loop forever


@dataclass
class ToolCall:
    name: str
    input: dict[str, Any]
    output: dict[str, Any]


@dataclass
class LLMResult:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)


@lru_cache(maxsize=1)
def get_client() -> anthropic.Anthropic:
    return anthropic.Anthropic()


def _text_of(response: anthropic.types.Message) -> str:
    return "".join(block.text for block in response.content if block.type == "text").strip()


def complete(
    system: str,
    user_message: str,
    tools: list[dict[str, Any]] | None = None,
    run_tool: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    max_tokens: int = 2048,
) -> LLMResult:
    """Ask Claude. If it calls tools, run them and send the results back until it answers."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_message}]
    tool_calls: list[ToolCall] = []

    request: dict[str, Any] = {
        "model": CLAUDE_MODEL,
        "max_tokens": max_tokens,
        "system": system,
        "output_config": {"effort": CLAUDE_EFFORT},
    }
    if tools:
        request["tools"] = tools

    for _ in range(MAX_TOOL_ROUNDS):
        response = get_client().messages.create(messages=messages, **request)

        if response.stop_reason != "tool_use":
            return LLMResult(text=_text_of(response), tool_calls=tool_calls)

        # Claude asked for tools. Keep its whole message (thinking + tool_use blocks) in the
        # history unchanged, then answer every tool_use block with a matching tool_result.
        messages.append({"role": "assistant", "content": response.content})
        results = []
        for block in response.content:
            if block.type == "tool_use":
                output = run_tool(block.name, block.input)
                tool_calls.append(ToolCall(name=block.name, input=block.input, output=output))
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,  # links the result to the request
                    "content": json.dumps(output, ensure_ascii=False),
                })
        messages.append({"role": "user", "content": results})

    raise RuntimeError(f"No final answer after {MAX_TOOL_ROUNDS} tool rounds")
