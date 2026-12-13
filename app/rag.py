"""Retrieval-augmented generation: find relevant chunks, let Claude answer only from them."""
import re
from dataclasses import dataclass

from app.llm import complete
from app.retrieval import RetrievedChunk, search

SYSTEM_PROMPT = """You are the patient assistant of Lipa Dental Studio, a dental clinic in Zagreb.

You answer patient questions using ONLY the information inside <sources>.

Rules:
1. Use only facts stated in the sources. Never use outside knowledge, even if you know the answer.
2. After every fact, cite the file it came from in square brackets, exactly as written in the
   source's file attribute, for example: [06_cancellation_policy.md]
3. If the sources do not contain the answer, reply with exactly this sentence, translated into the
   language of the question, and with no citations:
   "I don't know. Please contact the clinic at +385 1 555 0101."
4. If the question has several parts and the sources answer only some of them, answer those parts
   with citations and say that you don't know the rest. Do not add remarks about information the
   patient did not ask for.
5. Write the answer in the language of the question (Croatian, Ukrainian or English). The sources
   are in English; translate the facts you use.
6. Keep answers short: 1-4 sentences. Do not give medical diagnoses.
7. Output only the answer meant for the patient, like a clinic receptionist would write it.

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
    sources: list[str]  # files cited in the answer that were really retrieved
    refused: bool       # True when the answer has no valid citation
    retrieved: list[RetrievedChunk]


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
    user_message = f"{format_sources(chunks)}\n\n<question>\n{question}\n</question>"
    answer = complete(SYSTEM_PROMPT, user_message)
    sources = extract_citations(answer, allowed={c.source for c in chunks})
    return RagAnswer(answer=answer, sources=sources, refused=not sources, retrieved=chunks)