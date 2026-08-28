"""Cross-cutting constants shared by modules that must not import
`app.core.settings` at class-definition time (e.g. SQLAlchemy models,
whose columns are built when the module is imported -- often before
a `.env` file is guaranteed to be loaded, such as during test
collection).

Keep this module free of any I/O or settings dependency.
"""

# Dimensionality of the embedding vectors stored in `sections.embedding`.
# Must match whatever `EMBEDDING_MODEL` (see `app.core.settings`) actually
# returns; `EmbeddingsClient` validates this at runtime and raises
# `EmbeddingError` on mismatch rather than silently truncating vectors.
EMBEDDING_DIMENSIONS = 1536
