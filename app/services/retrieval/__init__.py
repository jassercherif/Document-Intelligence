"""Retrieval package: turns a question + a document's chunks into a
ranked, scoped list of evidence chunks.

Two strategies, chosen by whether the document has a reliable
hierarchy (see `app.services.ingestion.schemas.OutlineSource`):

    * Hierarchical -- an LLM section router picks a starting
      breadcrumb from the document's table of contents, then the
      hybrid ranker scores only the chunks under that breadcrumb.
    * Hybrid -- BM25 (keyword) + vector cosine similarity, fused
      with Reciprocal Rank Fusion, over the whole document.

Every piece here is pure/DB-free (`IndexedChunk` in, `RetrievedChunk`
out); the only I/O is embedding the query text and, for hierarchical
routing, one LLM call. `RetrievalService` is the façade that wires
strategy selection to these pure components.
"""
