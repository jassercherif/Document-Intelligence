import os

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_DB", "test")
os.environ.setdefault("POSTGRES_HOST", "localhost")
os.environ.setdefault("SECRET_KEY", "test-secret")

import pymupdf
import pytest

from app.providers.embeddings.local import LocalEmbeddingsClient
from app.services.ingestion.document_chunker import DocumentChunker
from app.services.ingestion.pipeline import IngestionPipeline
from app.services.ingestion.pdf_parser import PDFParser
from app.services.ingestion.schemas import OutlineSource


def make_pdf(pages: list[str], toc=None) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=12)
    if toc:
        doc.set_toc(toc)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.mark.asyncio
async def test_parser_returns_quality_metrics():
    pdf = make_pdf(["Introduction to the document.", "Second page with content."])
    parsed = await PDFParser().parse(pdf, "test.pdf")

    assert parsed.page_count == 2
    assert parsed.has_text is True
    assert parsed.text_stats.non_empty_page_count == 2
    assert parsed.text_stats.character_count > 0
    assert parsed.text_stats.word_count > 0
    assert parsed.parser_name == "pymupdf"


def test_local_embeddings_do_not_depend_on_retrieval():
    client = LocalEmbeddingsClient(dimensions=64)
    import asyncio
    vectors = asyncio.run(client.embed(["AI engineer hiring guide", "AI engineer hiring guide"]))
    assert len(vectors) == 2
    assert len(vectors[0]) == 64
    assert vectors[0] == vectors[1]


@pytest.mark.asyncio
async def test_valid_embedded_toc_is_preferred():
    pdf = make_pdf(
        ["Careers\nAI engineering roles and skills.", "Hiring\nInterview process."],
        toc=[[1, "Careers", 1], [1, "Hiring", 2]],
    )
    parsed = await PDFParser().parse(pdf, "test.pdf")
    result = IngestionPipeline().reconstruct_outline(parsed)

    assert result.succeeded is True
    assert result.outline.source == OutlineSource.EXISTING
    assert [n.title for n in result.outline.nodes] == ["Careers", "Hiring"]


@pytest.mark.asyncio
async def test_document_without_outline_can_fall_back_to_flat_chunks():
    pdf = make_pdf(["This document has body text but no embedded outline. " * 40])
    parsed = await PDFParser().parse(pdf, "test.pdf")
    result = IngestionPipeline().reconstruct_outline(parsed)
    chunks = DocumentChunker().chunk(parsed, result)

    assert chunks.stats is not None
    assert chunks.stats.chunk_count > 0
    assert chunks.stats.strategy.value in {"hierarchical", "flat"}
    if not result.succeeded:
        assert chunks.stats.strategy.value == "flat"
