# Document Intelligence API

AI-powered document intelligence system: ingestion with structure
recovery ("loop engineering"), hierarchical + hybrid retrieval, and
validated, citation-grounded answers.

## Architecture

```
                        INGESTION (one-time, per document)
PDF upload (POST /documents)
        |
        v
POST /documents/{id}/process
        |
        v
PDFParser ............ PyMuPDF typography + embedded TOC (bookmarks)
        |              (optional Docling observability, off by default)
        v
IngestionPipeline .... decision tree:
        |               1. embedded TOC, if structurally valid
        |               2. typography reconstruction + recovery loop
        |                  (validation failures retry with CHANGED
        |                   parameters; a no-change retry is forbidden)
        |               3. FALLBACK -> document routed to hybrid
        |                  BM25 + vector retrieval later
        v
DocumentChunker ...... hierarchical chunks with breadcrumb section
        |             paths, or flat sliding windows for fallback docs
        v
EmbeddingsClient ..... one batched embedding request per document,
        |             persisted as pgvector vectors on Section rows
        v
status: uploaded -> processing -> ready | failed

                        QUESTION ANSWERING (per question)
POST /documents/{id}/ask
        |
        v
DocumentQAWorkflow ... closed loop:
        |
        |  retrieve -> generate -> validate --(fail)--> change something
        |                ^                            and retry:
        |                |   * narrow into a subsection (hierarchy)
        |                |   * widen to the parent section
        |                |   * switch to hybrid BM25 + vector search
        |                |   * switch generation model (contract violations)
        |                |   A retry that changes nothing is forbidden.
        |                |
        +-- accept: cited, grounded answer
        +-- exhausted: honest "insufficient evidence" answer
```

Retrieval strategy selection mirrors the ingestion decision tree:

* Document has a reliable outline -> **hierarchical** retrieval
  (LLM section router picks a starting breadcrumb, hybrid scoring
  ranks inside that scope).
* No exploitable hierarchy -> **hybrid** BM25 + vector search over
  flat windows.

Answers follow a typed contract (`AnswerContract`): the model must
return structured citations (source id + verbatim quote) plus an
explicit `insufficient_evidence` flag. The deterministic
`AnswerValidator` checks every quote against its source; fabricated
quotes are penalized, unsupported claims rejected.

Every decision is observable in the API responses — outline tree,
recovery attempts on ingestion; per-attempt method/scope/model/
validation score/decision reason on QA — and rendered in the UI.

## Multi-turn conversations

QA threads are durable (`rag_conversations`, JSONB messages). Each
`ask` call can carry a `conversation_id`; prior turns of the same
document are fed back into the generation prompt (last
`CONVERSATION_HISTORY_TURNS` turns, each truncated) so follow-up
questions like *"what about page 3?"* resolve correctly. History is
scoped per document — reusing a thread across documents never leaks
cross-document context. Stored assistant messages keep their citation
summaries and attempt counts, so the UI can replay any past thread
with full grounding chips (`GET /conversations?document_id=...`,
`GET /conversations/{id}`).

## LLM provider

Chat models default to **OpenRouter free-tier** models (`:free` ids,
verified for structured JSON output); embeddings use any provider
with an embeddings API (OpenRouter serves none). Set `LLM_API_KEY`
and, if different, `EMBEDDING_API_KEY`. Any litellm-supported model
id works — see `.env.example`.

## Database schema: Alembic migrations

Schema evolution runs through versioned Alembic migrations applied on
application startup (`app/db/postgres/migrations.py`) — no
`create_all`. For databases created before Alembic was introduced:
`alembic stamp 0001` once, then normal upgrades apply.

```bash
.venv\Scripts\python.exe -m alembic upgrade head     # apply pending
.venv\Scripts\python.exe -m alembic revision ...    # create new
```

## Production hardening

* Correlation-ID middleware (`X-Request-ID` echoed on every response)
* Structured access log with per-request duration
* Security headers (nosniff / frame-deny / referrer policy)
* Sliding-window rate limiting on credential endpoints
  (`AUTH_RATE_LIMIT_*` settings), honoring `X-Forwarded-For`
* gzip compression; tuned asyncpg pool with `pre_ping`

## Setup

```bash
# 1. Infrastructure (PostgreSQL + pgvector, pgAdmin)
docker compose up -d

# 2. Environment
Copy .env.example to .env and fill in values.
Generate a JWT secret:
    python -c "import secrets; print(secrets.token_urlsafe(48))"

# 3. Dependencies
uv sync --extra dev          # core + test tooling
uv sync --extra docling      # optional deep-conversion backend

# 4. Run
uvicorn app.app:app --reload
# Swagger UI: http://localhost:8000/docs
```

## Testing the ingestion pipeline end-to-end

1. `docker compose up -d` and start the API.
2. In Swagger UI (`/docs`): create an account (`/auth/register`),
   log in (`/auth/login`, authorize with the access token).
3. `POST /documents` with a PDF file -> returns `{ id, status: "uploaded" }`.
4. `POST /documents/{id}/process` -> returns the full ingestion report:

   * `outline_source`: `existing` | `typography` | `fallback`
   * `used_embedded_toc_branch`: whether the PDF's own TOC was trusted
   * `validation`: structural validation score and machine-readable issues
   * `recovery_attempts`: each retry with the parameters that changed
   * `chunking.strategy`: `hierarchical` | `flat`
   * `chunking.previews`: first chunks with their breadcrumb paths

5. `GET /documents` shows persisted status transitions
   (`uploaded -> processing -> ready/failed`).

6. `POST /documents/{id}/ask` with `{"question": "..."}` -> grounded
   answer with citations, confidence, and the full attempt log:

   * `citations`: source id, verbatim quote, breadcrumb, page range
   * `insufficient_evidence`: honest "I don't know" when the evidence
     does not support an answer
   * `attempts`: every retrieve -> generate -> validate pass with the
     concrete change made before each retry

   The workspace UI exposes steps 4-6 (Process / Ask buttons).

### Unit tests

```bash
.venv\Scripts\python.exe -m pytest -q
```

The suite covers: bookmark extraction/sanitization, the three-branch
outline decision tree, the no-op-retry recovery invariant,
hierarchical and flat chunking invariants, the DB-free processing
core, retrieval scoring primitives (BM25/cosine/RRF), scope
navigation, both retrievers, prompt assembly incl. multi-turn history
rules, the answer validator's grounding checks, the answer retry
planner (including the no-op-retry invariant), the end-to-end QA loop
with faked LLM seams, conversation schema mapping with malformed-row
degradation, the rate limiter, and the ASGI middlewares.

## Current limitations (by design, next steps)

* Retrieval is in-process brute force over one document's chunks;
  at real volume the vector leg should move into pgvector index
  queries and BM25 into Postgres full-text search.
* Rate limiting is per-process; behind multiple replicas it should
  move to a shared store (Redis) — `SlidingWindowRateLimiter`'s
  interface is deliberately narrow for that swap.
* Processing runs inline in the request; large corpora will want a
  background worker (same service, moved out of the request path).
