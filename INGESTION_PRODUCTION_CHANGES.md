# Production-grade ingestion update

This update keeps the existing architecture and hardens the ingestion boundary before retrieval is touched.

## Guarantees

1. PDF size and signature are validated before parsing.
2. Text extraction reports page/text quality metrics.
3. Optional Docling is observational and cannot silently break the core PyMuPDF path unless strict mode is enabled.
4. Embedded PDF bookmarks are preferred when valid.
5. Typography reconstruction remains the next branch, followed by the existing recovery loop.
6. Recovery retries must change reconstruction parameters; otherwise the planner falls back.
7. Chunking records source/chunk metrics and never treats an empty chunk set as a successful ingestion.
8. Remote embeddings are bounded into batches, preserve input order, validate response cardinality and vector dimensions, and retry transient provider failures.
9. Local embeddings have no dependency on retrieval code, avoiding a retrieval -> embedding architectural coupling/circular-import risk.
10. Document processing claims `PROCESSING` atomically, preventing concurrent processing races.
11. The API ingestion report exposes extraction and chunking metrics.

## Files changed

- `app/core/settings.py`
- `app/services/documents/document_service.py`
- `app/services/documents/document_processing_service.py`
- `app/repositories/document_repository.py`
- `app/services/ingestion/schemas.py`
- `app/services/ingestion/chunk_schemas.py`
- `app/services/ingestion/pdf_parser.py`
- `app/services/ingestion/document_chunker.py`
- `app/providers/embeddings/client.py`
- `app/providers/embeddings/local.py`
- `app/schemas/ingestion.py`
- `app/api/routers/document_router.py`
- `tests/ingestion/test_ingestion_pipeline.py`

## Verification performed

- Python bytecode compilation: passed.
- Ingestion-focused tests: 4 passed.

The actual Mason Franks PDF was not present in the uploaded project archive, so its real extraction/structure quality still needs to be verified in your running environment.

## Required environment additions

All new settings have safe defaults, so no `.env` change is strictly required:

- `INGESTION_DOCLING_STRICT=false`
- `INGESTION_MIN_TEXT_CHARS=32`
- `INGESTION_MIN_NON_EMPTY_PAGE_RATIO=0.10`
- `INGESTION_EMBEDDING_BATCH_SIZE=64`

For the demo, keep the local embedding provider if you want zero external embedding dependency. For production semantic quality, switch to a real embedding model and ensure its dimension exactly matches the PostgreSQL/pgvector column.
