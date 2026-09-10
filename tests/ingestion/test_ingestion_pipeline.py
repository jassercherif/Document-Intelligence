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


# =============================================================================
# TOC leader-line filtering (text_filters)
# =============================================================================


def test_is_toc_leader_line_detects_leader_runs():
    from app.services.ingestion.text_filters import is_toc_leader_line

    assert is_toc_leader_line(".  .  .  .  .  .")
    assert is_toc_leader_line(".....")
    assert is_toc_leader_line("  . . . .  ")
    assert not is_toc_leader_line("1. About This Catalogue")
    assert not is_toc_leader_line("3.14")
    assert not is_toc_leader_line("The end...")


def test_strip_toc_leaders_removes_runs_attached_to_text():
    from app.services.ingestion.text_filters import strip_toc_leaders

    assert (
        strip_toc_leaders("1. About This Catalogue .  .  .  .  .")
        == "1. About This Catalogue"
    )
    assert strip_toc_leaders(".  .  .  .  4  Chapter") == "4  Chapter"
    assert strip_toc_leaders("3.14 remains intact") == "3.14 remains intact"
    assert strip_toc_leaders("No trailing dots") == "No trailing dots"


def test_leader_filter_is_not_vulnerable_to_backtracking():
    """Regression: ambiguous regexes exploded on long leader lines."""
    from app.services.ingestion.text_filters import (
        is_toc_leader_line,
        strip_toc_leaders,
    )

    long_line = ".  " * 5000

    assert is_toc_leader_line(long_line) is True
    assert strip_toc_leaders("Title " + long_line).startswith("Title")


# =============================================================================
# Page-respecting anchor resolution
# =============================================================================


def _pdf_with_toc_copy() -> bytes:
    """PDF whose TOC page repeats a chapter title before the body.

    Page 1 holds a table of contents (title copies + dot leaders);
    pages 2-3 hold the real headings and body text. The bookmarks
    point at the real pages -- anchoring must not be captured by the
    earlier TOC copies.
    """

    doc = pymupdf.open()

    page = doc.new_page()
    page.insert_text((72, 72), "Table of Contents", fontsize=14)
    page.insert_text((72, 120), "1. About This Catalogue", fontsize=11)
    page.insert_text((72, 140), ".  .  .  .  .  .  .  .  .", fontsize=11)
    page.insert_text((72, 160), "2. Executive Summary", fontsize=11)
    page.insert_text((72, 180), ".  .  .  .  .  .  .  .  .", fontsize=11)

    page = doc.new_page()
    page.insert_text((72, 72), "1. About This Catalogue", fontsize=16)
    page.insert_text((72, 120), "Body text of chapter one.", fontsize=10)

    page = doc.new_page()
    page.insert_text((72, 72), "2. Executive Summary", fontsize=16)
    page.insert_text((72, 120), "Body text of chapter two.", fontsize=10)
    page.insert_text(
        (72, 200),
        "See 1. About This Catalogue for the details.",
        fontsize=10,
    )

    doc.set_toc(
        [
            [1, "1. About This Catalogue", 2],
            [1, "2. Executive Summary", 3],
        ]
    )

    data = doc.tobytes()
    doc.close()
    return data


@pytest.mark.asyncio
async def test_anchor_ignores_toc_copy_and_cross_reference():
    pdf = _pdf_with_toc_copy()
    parsed = await PDFParser().parse(pdf, "toc-copy.pdf")

    result = IngestionPipeline().reconstruct_outline(parsed)
    assert result.succeeded is True

    chunks = DocumentChunker().chunk(parsed, result)

    assert chunks.stats.strategy.value == "hierarchical"
    assert chunks.stats.empty_section_count == 0

    # The chapter's own section must own its real body text -- not
    # the TOC copy (earlier page) nor the prose cross-reference
    # (later page).
    chapter_chunks = [
        chunk
        for chunk in chunks.chunks
        if "1. About This Catalogue" in chunk.section_path
    ]

    assert chapter_chunks, "chapter section missing"

    chapter_text = "\n".join(
        chunk.text for chunk in chapter_chunks
    )

    assert "Body text of chapter one." in chapter_text
    assert "See 1. About This Catalogue" not in chapter_text

    # TOC dot-leader noise never reaches the index.
    joined = "\n".join(chunk.text for chunk in chunks.chunks)
    assert ".  .  ." not in joined


@pytest.mark.asyncio
async def test_parsing_survives_info_level_logging():
    """Regression: reserved 'filename' key in log extras crashed parse."""
    import logging as _logging

    _logging.getLogger("documentai").setLevel(_logging.INFO)

    pdf = make_pdf(["Careers\nAI engineering roles and skills."])
    parsed = await PDFParser().parse(pdf, "logged.pdf")

    assert parsed.page_count == 1


# =============================================================================
# Outline enrichment (typography merged into an embedded outline)
# =============================================================================


def _pdf_with_shallow_bookmarks() -> bytes:
    """Bookmarks cover parts/chapters; body has numbered subsections."""

    doc = pymupdf.open()

    page = doc.new_page()
    page.insert_text((72, 72), "Part I", fontsize=20)

    page = doc.new_page()
    page.insert_text((72, 72), "1. Alpha", fontsize=16)
    page.insert_text((72, 120), "Alpha body text.", fontsize=10)
    page.insert_text((72, 160), "1.1 Details", fontsize=13)
    page.insert_text((72, 200), "Subsection body text.", fontsize=10)

    page = doc.new_page()
    page.insert_text((72, 72), "2. Beta", fontsize=16)
    page.insert_text((72, 120), "Beta body text.", fontsize=10)

    doc.set_toc(
        [
            [1, "Part I", 1],
            [2, "1. Alpha", 2],
            [2, "2. Beta", 3],
        ]
    )

    data = doc.tobytes()
    doc.close()
    return data


@pytest.mark.asyncio
async def test_pipeline_enriches_shallow_bookmarks():
    from app.services.ingestion.outline_enricher import (
        count_outline_nodes,
    )

    pdf = _pdf_with_shallow_bookmarks()
    parsed = await PDFParser().parse(pdf, "shallow.pdf")

    assert count_outline_nodes(parsed.existing_outline_nodes) == 3

    result = IngestionPipeline().reconstruct_outline(parsed)

    assert result.succeeded is True
    assert result.outline.is_valid is True

    # 3 bookmarked nodes + the typography-only "Details" subsection.
    assert count_outline_nodes(result.outline.nodes) == 4

    roots = result.outline.nodes
    alpha = roots[0].children[0]

    assert alpha.title == "1. Alpha"
    assert alpha.children[0].title == "Details"
    assert alpha.children[0].level == 3


@pytest.mark.asyncio
async def test_enrichment_never_mutates_its_inputs():
    from app.services.ingestion.outline_enricher import (
        OutlineEnricher,
        count_outline_nodes,
    )

    pdf = _pdf_with_shallow_bookmarks()
    parsed = await PDFParser().parse(pdf, "shallow.pdf")

    before = count_outline_nodes(parsed.existing_outline_nodes)

    OutlineEnricher().enrich(parsed, parsed.existing_outline_nodes)

    assert count_outline_nodes(parsed.existing_outline_nodes) == before
