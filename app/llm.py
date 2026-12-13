from functools import lru_cache

import anthropic

from app.config import CLAUDE_EFFORT, CLAUDE_MODEL


@lru_cache(maxsize=1)
def get_client() -> anthropic.Anthropic:
    return anthropic.Anthropic()


def complete(system: str, user_message: str, max_tokens: int = 2048) -> str:
    response = get_client().messages.create(
        model=CLAUDE_MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user_message}],
        output_config={"effort": CLAUDE_EFFORT},
    )
    return "".join(block.text for block in response.content if block.type == "text").strip()