# Clinic Assistant

A multilingual RAG + agent chatbot that answers patient questions about a dental clinic **only from the clinic's own documents**, cites the source file for every fact, says *"I don't know, please contact the clinic"* when the documents don't cover a question, answers in the language of the question (Croatian, Ukrainian, English), and checks free appointment slots through a tool.

Companion project to [DentistClinic](https://github.com/PetroPryd/DentistClinic), a booking website for dental clinics. The clinic in the documents (*Lipa Dental Studio*) is fictional.

**Status:** working prototype. Retrieval, grounded answers, refusals, the availability tool, unit tests and an evaluation set all work. The availability tool is a stub with realistic rules but invented free slots; connecting it to the DentistClinic Web API is the next step.

## Example

**Request:** `POST /ask`

```json
{"question": "Чи можна оплатити лікування частинами?"}
```

**Response** (shortened):

```json
{
  "answer": "Так, для планів лікування понад 500 EUR можна сплачувати частинами: до 12 безвідсоткових платежів кредитною карткою. Домовитися про розстрочку потрібно до початку лікування. [07_insurance_and_payment.md]",
  "sources": ["07_insurance_and_payment.md"],
  "refused": false,
  "tool_calls": [],
  "retrieved": [
    {"source": "07_insurance_and_payment.md", "heading": "Paying in instalments", "distance": 0.207}
  ]
}
```

## Architecture

```mermaid
flowchart LR
    D[clinic_docs/*.md] -->|ingest: chunk by heading + embed| DB[(PostgreSQL + pgvector)]
    Q[Question<br/>HR / UK / EN] --> API[FastAPI /ask]
    API -->|embed question<br/>multilingual-e5-base| DB
    DB -->|top 5 chunks<br/>cosine distance| P[Prompt: rules + sources + question]
    P --> C[Claude Haiku 5.5]
    C -->|tool_use| T[check_availability]
    T -->|tool_result| C
    C --> V[Citation check]
    V --> R[answer, sources, refused, tool_calls]
```

1. **Ingestion** splits each document at `##` headings, embeds every chunk with `intfloat/multilingual-e5-base` and stores it in PostgreSQL with pgvector (HNSW index, cosine distance).
2. **Retrieval** embeds the question and fetches the 5 closest chunks. The documents are in English; Croatian and Ukrainian questions find them through cross-lingual embeddings.
3. **Generation:** Claude gets the chunks in `<source>` tags and a system prompt with strict rules (answer only from sources, cite every fact, fixed refusal sentence, reply in the question's language) plus few-shot examples.
4. **Tool use:** for availability questions Claude calls `check_availability(date, procedure)`; the agent loop runs the tool and sends the result back until Claude answers.
5. **Citation check:** a citation is accepted only if that file was actually retrieved. An answer with no valid citation and no tool call is flagged `refused`.

## Stack

Python 3.12 · FastAPI · PostgreSQL 18 + pgvector (Docker) · sentence-transformers · Claude API (tool calling) · pytest · Conda

## Run it

Requirements: Docker Desktop, Miniforge/Conda, a Claude API key.

```bash
cp .env.example .env                     # set POSTGRES_PASSWORD and ANTHROPIC_API_KEY
conda env create -f environment.yml
conda activate clinic-assistant

docker compose up -d                     # PostgreSQL + pgvector on port 5436
python -m app.ingest                     # chunk, embed and store clinic_docs/
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000/docs and try `POST /ask`.

```bash
pytest -v                                          # 23 unit tests (no DB, no API calls)
python -m evaluation.run_eval --retrieval-only     # retrieval metrics (free)
python -m evaluation.run_eval --label my-run       # full evaluation (uses Claude)
```

## Evaluation

29 questions in `evaluation/questions.json`: 19 answerable (2 need two documents), 6 that the documents can't answer, 4 availability questions; spread across English, Croatian and Ukrainian.

### Results (claude-haiku-5-5, effort medium, heading chunks, k=5)

| Metric | Result |
|---|---|
| Retrieval hit@1 | 19/19 (100%) |
| Refusal accuracy | 29/29 (100%) |
| – correct refusals (unanswerable) | 6/6 |
| – false refusals (answerable) | 0/23 |
| Cited correct file | 19/19 (100%) |
| Language match | 29/29 (100%) |
| Tool called correctly | 4/4 (100%) |

The first full run scored 18/19 on citations: the evaluation exposed a fact duplicated in two documents (the child check-up price). After removing the duplicate, it reached 19/19. Every run is saved with its configuration in `evaluation/results/`.

### Chunking experiment (retrieval only)

| Chunking | Chunks | hit@1 | hit@5 |
|---|---|---|---|
| **One chunk per `##` section (used)** | 41 | **100%** | 100% |
| Fixed 40 words, overlap 10 | 54 | 100% | 100% |
| Fixed 80 words, overlap 20 | 28 | 95% | 100% |
| Fixed 150 words, overlap 30 | 17 | 84% | 100% |

Bigger chunks mix topics into one vector, which hurts top-1 precision. Heading chunks match the best fixed size and keep every fact whole, so Claude never gets half-sentences.

## Design decisions

- **pgvector instead of a separate vector database:** one service fewer, plain SQL, and chunk text and vector live in the same row. A dedicated vector DB pays off at millions of vectors, not dozens.
- **Refusals from the prompt, not from a distance threshold:** in testing, an unanswerable question ("free Wi-Fi in the waiting room?") was *closer* to a chunk ("Waitlist") than a correct Ukrainian match was to its answer. Cross-lingual matches are naturally farther away, so no threshold separates them. The grounded prompt handles it, and the evaluation measures it.
- **Few-shot examples over negative rules:** "never comment on the language" didn't stop Haiku from commenting on its language; three short examples of the expected output did.
- **Tool for availability, documents for policies:** free slots change constantly and need computation (relative dates, opening hours, staff schedules); prices and rules are stable text.
- **One LLM file:** all provider-specific code is in `app/llm.py`, so switching provider means rewriting one file.

## Known limitations

- Single-turn: no conversation history, so a follow-up answer to "Which treatment do you need?" starts a new conversation.
- A question with two topics produces one embedding between them; the best chunk for each topic is not guaranteed to be retrieved.
- `refused` is a heuristic (no valid citation and no tool call); a clarifying question with no citation would be flagged too.
- The metric checks that the expected files are cited, not that every citation is correct.
- The evaluation set is small and written by the same author as the documents; real patient messages are messier.

## What I'd add for production

- **Logging:** one structured log line per request (question, retrieved chunk ids, tool calls, tokens, latency) for debugging and for growing the evaluation set from real questions.
- **Cost:** token usage per request, prompt caching for the fixed system prompt, and a router that skips retrieval for pure availability questions.
- **Rate limits and resilience:** per-user rate limiting, retries with backoff on API errors, a timeout and a friendly fallback answer.
- **Human handoff:** when the assistant refuses or the patient asks for a person, pass the conversation to clinic staff, for example through an Infobip messaging channel.
- **Real data:** `check_availability` calling the DentistClinic Web API; conversation history; GDPR-compliant storage.
- **CI:** GitHub Actions running `pytest` on every push; a Dockerfile for the API.

## Project structure

```
app/            config, db, chunking, embeddings, ingest, retrieval, llm, tools, rag, main (FastAPI)
clinic_docs/    the clinic's knowledge base (9 Markdown files)
evaluation/     questions.json, run_eval.py, results/
tests/          unit tests (pytest)
db/init/        SQL run on first database start (enables pgvector)
scripts/        check_db.py: checks the database connection and pgvector
```
