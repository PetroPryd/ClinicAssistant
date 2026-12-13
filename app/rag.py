"""Retrieval-augmented generation with one tool: find relevant chunks, let Claude answer
only from them, and let it check free appointment slots when the patient asks."""
import re
from dataclasses import dataclass
from datetime import date

from app.llm import ToolCall, complete
from app.retrieval import RetrievedChunk, search
from app.tools import TOOLS, run_tool, today_in_clinic

SYSTEM_PROMPT_TEMPLATE = """You are the patient assistant of Lipa Dental Studio, a dental clinic in Zagreb.
Today is {today} (clinic local time).

You answer patient questions using ONLY the information inside <sources> and the results of the
check_availability tool.

Rules:
1. Use only facts stated in the sources or returned by the tool. Never use outside knowledge, even
   if you know the answer.
2. After every fact from the sources, cite the file it came from in square brackets, exactly as
   written in the source's file attribute, for example: [06_cancellation_policy.md]
   Facts from the tool need no citation.
3. If neither the sources nor the tool contain the answer, reply with exactly this sentence,
   translated into the language of the question, and with no citations:
   "I don't know. Please contact the clinic at +385 1 555 0101."
4. If the question has several parts and the sources answer only some of them, answer those parts
   with citations and say that you don't know the rest. Do not add remarks about information the
   patient did not ask for.
5. Write the answer in the language of the question (Croatian, Ukrainian or English). The sources
   are in English; translate the facts you use.
6. Keep answers short: 1-4 sentences. Do not give medical diagnoses.
7. Output only the answer meant for the patient, like a clinic receptionist would write it.
8. When the patient asks about free appointment times, call check_availability. Turn dates like
   "tomorrow" or "on Friday" into YYYY-MM-DD using today's date. If the patient did not say which
   treatment they need, ask them first instead of guessing. If there are no free slots, say so
   and suggest trying another day. You cannot book appointments; patients book on the clinic
   website or by phone.

The examples below show the expected format only. Always take the facts from the current <sources>.

<examples>
<example>
Question: How long does an adult check-up take?
Answer: An adult check-up takes about 30 minutes [03_services_and_prices.md].
</example>
<example>
Question: Radite li nedjeljom?
Answer: Ne, klinika je zatvorena nedjeljom i na državne praznike [02_opening_hours.md].
</example>
<example>
Question: Чи є у вас дитячий ігровий куточок?
Answer: Я не знаю. Будь ласка, зверніться до клініки за номером +385 1 555 0101.
</example>
</examples>"""

CITATION_PATTERN = re.compile(r"\[([\w.-]+\.md)\]")


@dataclass
class RagAnswer:
    answer: str
    sources: list[str]          # files cited in the answer that were really retrieved
    refused: bool               # True when the answer has no citation and used no tool
    tool_calls: list[ToolCall]
    retrieved: list[RetrievedChunk]


def build_system_prompt(today: date) -> str:
    return SYSTEM_PROMPT_TEMPLATE.format(today=today.strftime("%A, %d %B %Y"))


def format_sources(chunks: list[RetrievedChunk]) -> str:
    """Wrap each chunk in tags so Claude sees where it starts, ends, and what to cite."""
    parts = [
        f'<source file="{c.source}" section="{c.heading}">\n{c.content}\n</source>'
        for c in chunks
    ]
    return "<sources>\n" + "\n\n".join(parts) + "\n</sources>"


def extract_citations(answer: str, allowed: set[str]) -> list[str]:
    """File names cited in the answer, in order, keeping only files that were retrieved."""
    found: list[str] = []
    for name in CITATION_PATTERN.findall(answer):
        if name in allowed and name not in found:
            found.append(name)
    return found


def answer_question(question: str, k: int = 5) -> RagAnswer:
    chunks = search(question, k=k)
    system = build_system_prompt(today_in_clinic())
    user_message = f"{format_sources(chunks)}\n\n<question>\n{question}\n</question>"

    result = complete(system, user_message, tools=TOOLS, run_tool=run_tool)

    sources = extract_citations(result.text, allowed={c.source for c in chunks})
    return RagAnswer(
        answer=result.text,
        sources=sources,
        refused=not sources and not result.tool_calls,
        tool_calls=result.tool_calls,
        retrieved=chunks,
    )
