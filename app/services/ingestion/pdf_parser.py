"""PDF parser for the document ingestion pipeline.

Responsibilities:
    - Validate PDF input.
    - Enforce page/file limits.
    - Extract low-level text/typography with PyMuPDF.
    - Extract the embedded table of contents (PDF bookmarks) when
      the document ships one.
    - Optionally run the Docling converter (settings-gated) for
      observability about labelled structural headings.
    - Convert everything into application-level ingestion schemas.

This module does NOT:
    - infer headings from typography
    - validate or repair outlines
    - chunk documents
    - generate embeddings
    - perform retrieval
    - call an LLM
"""

from __future__ import annotations

import asyncio
import io
import logging

import pymupdf

from app.core.settings import get_settings
from app.services.ingestion.exceptions import (
    DocumentPageLimitExceeded,
    DocumentParsingError,
)
from app.services.ingestion.schemas import (
    OutlineNode,
    OutlineSource,
    DocumentTextStats,
    ParsedDocument,
    ParsedPage,
    TextElement,
)

logger = logging.getLogger(
    "documentai.ingestion.pdf_parser"
)


class PDFParser:
    """Parse PDF bytes into the ingestion domain representation."""

    def __init__(
        self,
        converter: object | None = None,
    ) -> None:
        self.settings = get_settings()

        # Docling is imported lazily (see `_convert_with_docling`)
        # because it pulls heavy ML dependencies. `converter` allows
        # tests to inject a fake converter.
        self.converter = converter

    async def parse(
        self,
        content: bytes,
        filename: str = "document.pdf",
    ) -> ParsedDocument:
        """Parse a PDF without blocking the event loop.

        The actual work is CPU-bound; it is delegated to a worker
        thread via `parse_bytes`.

        Args:
            content:
                Raw PDF bytes.

            filename:
                Original document filename. Used by Docling
                to identify the document stream.

        Returns:
            ParsedDocument.

        Raises:
            DocumentPageLimitExceeded:
                If the PDF exceeds the configured page limit.

            DocumentParsingError:
                If parsing fails.
        """

        return await asyncio.to_thread(
            self.parse_bytes,
            content,
            filename,
        )

    def parse_bytes(
        self,
        content: bytes,
        filename: str = "document.pdf",
    ) -> ParsedDocument:
        """Synchronous parse entrypoint.

        Args:
            content:
                Raw PDF bytes.

            filename:
                Original document filename.

        Returns:
            ParsedDocument.

        Raises:
            DocumentPageLimitExceeded:
                If the PDF exceeds the configured page limit.

            DocumentParsingError:
                If parsing fails.
        """

        if not content:
            raise DocumentParsingError(
                "The PDF content is empty."
            )

        max_file_size = self.settings.INGESTION_MAX_FILE_SIZE
        if len(content) > max_file_size:
            raise DocumentParsingError(
                f"PDF exceeds the maximum allowed size ({max_file_size} bytes)."
            )

        if not self._looks_like_pdf(content):
            raise DocumentParsingError(
                "The provided content is not a PDF."
            )

        pdf_document = None

        try:
            # ----------------------------------------------------------
            # PyMuPDF
            # ----------------------------------------------------------

            pdf_document = pymupdf.open(
                stream=content,
                filetype="pdf",
            )

            self._validate_page_count(
                pdf_document
            )

            parsed_pages = self._extract_typography(
                pdf_document
            )

            existing_outline_nodes = (
                self._extract_existing_outline(
                    pdf_document
                )
            )

            page_count = len(parsed_pages)

            # ----------------------------------------------------------
            # Docling is optional observability, never a hidden critical dependency.
            # ----------------------------------------------------------

            if self.settings.INGESTION_ENABLE_DOCLING:
                try:
                    self._convert_with_docling(
                        content=content,
                        filename=filename,
                    )
                except Exception:
                    if self.settings.INGESTION_DOCLING_STRICT:
                        raise
                    logger.exception(
                        "Optional Docling conversion failed; continuing with PyMuPDF ingestion",
                        extra={"pdf_filename": filename},
                    )

            # ----------------------------------------------------------
            # Build application representation
            # ----------------------------------------------------------

            has_text = any(
                page.elements
                for page in parsed_pages
            )

            has_typography = any(
                element.font_size is not None
                for page in parsed_pages
                for element in page.elements
            )

            character_count = sum(
                len(element.text)
                for page in parsed_pages
                for element in page.elements
            )
            word_count = sum(
                len(element.text.split())
                for page in parsed_pages
                for element in page.elements
            )
            non_empty_page_count = sum(
                bool(page.elements)
                for page in parsed_pages
            )
            text_stats = DocumentTextStats(
                page_count=page_count,
                non_empty_page_count=non_empty_page_count,
                empty_page_count=page_count - non_empty_page_count,
                character_count=character_count,
                word_count=word_count,
            )

            if has_text and character_count < self.settings.INGESTION_MIN_TEXT_CHARS:
                raise DocumentParsingError(
                    "PDF contains too little extractable text to process reliably."
                )

            if (
                page_count > 0
                and text_stats.non_empty_page_ratio < self.settings.INGESTION_MIN_NON_EMPTY_PAGE_RATIO
            ):
                raise DocumentParsingError(
                    "PDF has insufficient text coverage across its pages; OCR may be required."
                )

            logger.info(
                "PDF parsed",
                extra={
                    "pdf_filename": filename,
                    "page_count": page_count,
                    "non_empty_pages": non_empty_page_count,
                    "character_count": character_count,
                    "word_count": word_count,
                    "embedded_outline_nodes": len(existing_outline_nodes),
                },
            )

            return ParsedDocument(
                pages=parsed_pages,
                page_count=page_count,
                has_text=has_text,
                has_typography=has_typography,
                text_stats=text_stats,
                parser_name="pymupdf",
                existing_outline_nodes=(
                    existing_outline_nodes
                ),
            )

        except DocumentPageLimitExceeded:
            raise

        except DocumentParsingError:
            raise

        except Exception as exc:
            logger.exception(
                "PDF parsing failed",
                extra={
                    "pdf_filename": filename,
                },
            )

            raise DocumentParsingError(
                f"Failed to parse the PDF document: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        finally:
            if pdf_document is not None:
                pdf_document.close()

    # ==================================================================
    # Validation
    # ==================================================================

    @staticmethod
    def _looks_like_pdf(
        content: bytes,
    ) -> bool:
        """Perform a cheap PDF signature check.

        This is not a replacement for actual PDF parsing.
        It simply avoids sending obviously invalid content
        into the parsing stack.
        """

        return content.startswith(b"%PDF-")

    def _validate_page_count(
        self,
        pdf_document: pymupdf.Document,
    ) -> None:
        """Validate the configured page limit."""

        page_count = len(pdf_document)

        max_pages = (
            self.settings.INGESTION_MAX_PAGES
        )

        if page_count > max_pages:
            raise DocumentPageLimitExceeded(
                f"Document contains {page_count} pages; "
                f"maximum allowed is {max_pages}."
            )

    # ==================================================================
    # Docling (optional)
    # ==================================================================

    def _convert_with_docling(
        self,
        content: bytes,
        filename: str,
    ):
        """Convert PDF bytes with Docling, lazily imported.

        Docling pulls heavy ML dependencies and is only used as an
        observability signal about labelled structural headings; the
        ingestion pipeline itself relies on PyMuPDF typography and
        embedded bookmarks. Import is therefore deferred until this
        method runs, and only when
        `settings.INGESTION_ENABLE_DOCLING` is enabled.
        """

        from docling.datamodel.base_models import (
            DocumentStream,
        )
        from docling.document_converter import (
            DocumentConverter,
        )

        converter = self.converter

        if converter is None:
            converter = DocumentConverter()

        stream = DocumentStream(
            name=filename,
            stream=io.BytesIO(content),
        )

        result = converter.convert(
            source=stream,
            max_num_pages=(
                self.settings.INGESTION_MAX_PAGES
            ),
            max_file_size=len(content),
        )

        docling_document = result.document

        structural_label_count = sum(
            1
            for item in docling_document.texts
            if str(getattr(item, "label", "")).lower()
            in {"title", "section_header"}
        )

        logger.info(
            "Docling conversion completed",
            extra={
                "pdf_filename": filename,
                "structural_labels": structural_label_count,
            },
        )

    # ==================================================================
    # Embedded table of contents (bookmarks)
    # ==================================================================

    def _extract_existing_outline(
        self,
        pdf_document: pymupdf.Document,
    ) -> list[OutlineNode]:
        """Extract the embedded outline (PDF bookmarks) if any.

        Bookmarks are the most authoritative structure signal a PDF
        can carry -- they are the document's own table of contents.
        They are returned as `OutlineNode` trees with
        `OutlineSource.EXISTING`; validation remains downstream.

        Sanitization applied here:

            * entries with empty titles or out-of-range pages are
              dropped (broken destinations are common in the wild);
            * level jumps (e.g. 1 -> 3) are clamped to
              parent_level + 1 so the tree stays connected. Raw
              jumps would otherwise be rejected later by the
              validator for a reason the source cannot fix.
        """

        toc = pdf_document.get_toc(simple=True)

        if not toc:
            return []

        page_count = len(pdf_document)

        roots: list[OutlineNode] = []
        stack: list[OutlineNode] = []
        dropped = 0

        for level, title, page_number in toc:
            cleaned_title = " ".join(
                str(title).split()
            )

            if not cleaned_title:
                dropped += 1

                continue

            if (
                not isinstance(level, int)
                or level < 1
            ):
                level = 1

            if (
                not isinstance(page_number, int)
                or page_number < 1
                or page_number > page_count
            ):
                dropped += 1

                continue

            parent = stack[-1] if stack else None

            if parent is not None:
                # Clamp depth jumps to keep the tree connected.
                level = min(
                    level,
                    parent.level + 1,
                )

            node = OutlineNode(
                title=cleaned_title,
                level=level,
                page_number=page_number,
                confidence=1.0,
                source=OutlineSource.EXISTING,
            )

            while (
                stack
                and stack[-1].level >= node.level
            ):
                stack.pop()

            if stack:
                stack[-1].children.append(node)

            else:
                roots.append(node)

            stack.append(node)

        logger.info(
            "Embedded outline extracted",
            extra={
                "bookmark_entries": len(toc),
                "root_nodes": len(roots),
                "dropped_entries": dropped,
            },
        )

        return roots

    # ==================================================================
    # PyMuPDF typography extraction
    # ==================================================================

    def _extract_typography(
        self,
        pdf_document: pymupdf.Document,
    ) -> list[ParsedPage]:
        """Extract text spans and typography metadata.

        PyMuPDF provides font characteristics such as:
            - font name
            - font size
            - bold/italic flags
            - bounding boxes
            - color
            - text position

        These are raw observations.

        TypographyAnalyzer will interpret them later.
        """

        pages: list[ParsedPage] = []

        for page_index, page in enumerate(
            pdf_document
        ):
            page_number = page_index + 1

            page_dict = page.get_text(
                "dict",
                flags=pymupdf.TEXTFLAGS_TEXT,
                sort=True,
            )

            elements: list[TextElement] = []

            for block in page_dict.get(
                "blocks",
                [],
            ):
                # Text blocks have type == 0.
                if block.get("type") != 0:
                    continue

                for line in block.get(
                    "lines",
                    [],
                ):
                    for span in line.get(
                        "spans",
                        [],
                    ):
                        element = (
                            self._span_to_text_element(
                                span=span,
                                page_number=page_number,
                            )
                        )

                        if element is None:
                            continue

                        elements.append(element)

            pages.append(
                ParsedPage(
                    page_number=page_number,
                    elements=elements,
                )
            )

        return pages

    @staticmethod
    def _span_to_text_element(
        span: dict,
        page_number: int,
    ) -> TextElement | None:
        """Convert a PyMuPDF text span into TextElement."""

        text = span.get("text")

        if not isinstance(text, str):
            return None

        text = text.strip()

        if not text:
            return None

        bbox = span.get("bbox")

        x: float | None = None
        y: float | None = None
        width: float | None = None
        height: float | None = None

        if (
            isinstance(bbox, (tuple, list))
            and len(bbox) == 4
        ):
            x0, y0, x1, y1 = bbox

            x = float(x0)
            y = float(y0)
            width = float(x1 - x0)
            height = float(y1 - y0)

        font_name = span.get("font")

        font_size = span.get("size")

        if font_size is not None:
            font_size = float(font_size)

        flags = span.get("flags")

        if flags is not None:
            flags = int(flags)

        return TextElement(
            text=text,
            page_number=page_number,
            font_name=(
                str(font_name)
                if font_name
                else None
            ),
            font_size=font_size,
            bold=PDFParser._is_bold(
                flags=flags,
                font_name=font_name,
            ),
            italic=PDFParser._is_italic(
                flags=flags,
            ),
            x=x,
            y=y,
            width=width,
            height=height,
            color=(
                int(span["color"])
                if span.get("color") is not None
                else None
            ),
            flags=flags,
        )

    # ==================================================================
    # Font flags
    # ==================================================================

    @staticmethod
    def _is_bold(
        flags: int | None,
        font_name: str | None,
    ) -> bool:
        """Determine whether a span is bold.

        PyMuPDF's font flags use bit 16 for bold.
        Font-name inspection is used as a fallback because some PDFs
        encode style information in the font name.
        """

        if flags is not None and flags & 16:
            return True

        if not font_name:
            return False

        normalized_name = font_name.lower()

        return any(
            token in normalized_name
            for token in (
                "bold",
                "black",
                "heavy",
                "demi",
            )
        )

    @staticmethod
    def _is_italic(
        flags: int | None,
    ) -> bool:
        """Determine whether a span is italic.

        PyMuPDF font flags use bit 2 for italic.
        """

        return (
            flags is not None
            and bool(flags & 2)
        )