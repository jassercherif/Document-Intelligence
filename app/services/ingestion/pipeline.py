"""Ingestion pipeline orchestrator.

Implements the outline-acquisition decision tree:

    PDFParser
       |
       v
    [embedded TOC / bookmarks?] --yes--> validate existing outline
       |                                       |
       no                              valid? --yes--> ACCEPT (source=EXISTING)
       |                                       |
       |                                      no (log + fall through)
       v                                       v
    TypographyAnalyzer  <---------------------+
       |                                       |
       v                                       |
    OutlineReconstructor                       | new ReconstructionParameters
       |                                       |
       v                                       |
    OutlineValidator                           |
       |                                       |
       v                                       |
    RecoveryPlanner  ---(RETRY)-----------------+
       |
       +--(ACCEPT)---> final DocumentOutline (is_valid=True)
       |
       +--(FALLBACK)-> final DocumentOutline (source=FALLBACK, is_valid=False)

The FALLBACK branch is intentionally an *output*, not an exception:
a document without a reliable hierarchy is a normal, expected
outcome. The retrieval layer is responsible for routing such
documents to BM25 + vector hybrid search instead of hierarchical
(table-of-contents-based) retrieval.

This module owns orchestration only. It holds no persistence
concerns -- callers (e.g. a document-processing service) decide what
to do with the `IngestionOutlineResult`.
"""

from __future__ import annotations

import logging

from app.services.ingestion.exceptions import DocumentParsingError
from app.services.ingestion.outline_enricher import (
    OutlineEnricher,
    count_outline_nodes,
)
from app.services.ingestion.outline_reconstructor import (
    OutlineReconstructor,
)
from app.services.ingestion.outline_validator import (
    OutlineValidator,
    OutlineValidatorConfig,
)
from app.services.ingestion.pdf_parser import PDFParser
from app.services.ingestion.recovery import (
    RecoveryPlanner,
    RecoveryPlannerConfig,
)
from app.services.ingestion.schemas import (
    DocumentOutline,
    IngestionAttempt,
    IngestionOutlineResult,
    OutlineSource,
    OutlineValidationResult,
    ParsedDocument,
    ReconstructionParameters,
    RecoveryActionType,
)
from app.services.ingestion.typography_analyzer import (
    TypographyAnalyzer,
)

logger = logging.getLogger("documentai.ingestion.pipeline")

# Starting point for the recovery loop. Matches the current class
# defaults of TypographyAnalyzer / OutlineReconstructor so first-pass
# behavior is unchanged from running the stages directly.
_DEFAULT_PARAMETERS = ReconstructionParameters(
    heading_candidate_threshold=(
        TypographyAnalyzer.HEADING_CANDIDATE_THRESHOLD
    ),
    max_level=OutlineReconstructor.MAX_LEVEL,
)


class IngestionPipeline:
    """Orchestrate PDF parsing and outline acquisition with recovery.

    Priority order:

        1. Embedded table of contents (bookmarks) when present and
           structurally valid -- the document's own hierarchy.
        2. Typography-based reconstruction with the recovery loop.
        3. FALLBACK placeholder (route to hybrid retrieval).
    """

    def __init__(
        self,
        pdf_parser: PDFParser | None = None,
        outline_validator: OutlineValidator | None = None,
        recovery_planner: RecoveryPlanner | None = None,
        validator_config: OutlineValidatorConfig | None = None,
        recovery_config: RecoveryPlannerConfig | None = None,
        initial_parameters: ReconstructionParameters = (
            _DEFAULT_PARAMETERS
        ),
        enable_typography_analysis: bool = True,
        enable_outline_enrichment: bool = True,
    ) -> None:
        self.pdf_parser = pdf_parser or PDFParser()

        self.outline_validator = outline_validator or OutlineValidator(
            config=validator_config
        )

        self.recovery_planner = recovery_planner or RecoveryPlanner(
            config=recovery_config
        )

        self.initial_parameters = initial_parameters

        # When False, documents without an embedded TOC fall back to
        # unstructured retrieval instead of running typography
        # reconstruction.
        self.enable_typography_analysis = (
            enable_typography_analysis
        )

        # When True (default), a *validated* embedded outline is
        # augmented with typography-derived headings the bookmarks
        # omitted (e.g. numbered subsections). The merged outline is
        # re-validated and only kept when strictly larger.
        self.enable_outline_enrichment = (
            enable_outline_enrichment
        )

        self.outline_enricher = OutlineEnricher()

    # ==================================================================
    # Public API
    # ==================================================================

    async def run(
        self,
        content: bytes,
        filename: str = "document.pdf",
    ) -> tuple[ParsedDocument, IngestionOutlineResult]:
        """Parse a PDF and reconstruct a validated outline.

        Args:
            content:
                Raw PDF bytes.

            filename:
                Original filename, forwarded to the parser.

        Returns:
            The parsed document together with the outline-recovery
            result. `IngestionOutlineResult.succeeded` indicates
            whether a hierarchical outline could be established;
            when False, the outline is a FALLBACK placeholder.

        Raises:
            DocumentPageLimitExceeded, DocumentParsingError:
                Propagated unchanged from `PDFParser`.
        """

        parsed_document = await self.pdf_parser.parse(
            content=content,
            filename=filename,
        )

        outline_result = self.reconstruct_outline(
            parsed_document
        )

        return parsed_document, outline_result

    def reconstruct_outline(
        self,
        parsed_document: ParsedDocument,
    ) -> IngestionOutlineResult:
        """Acquire the best available outline for the document.

        Split out from `run` so callers that already have a
        `ParsedDocument` (e.g. re-processing after a schema change)
        can skip PDF parsing entirely.
        """

        if not parsed_document.has_text:
            logger.info(
                "Document has no extractable text; "
                "skipping outline reconstruction."
            )

            return self._fallback_result(
                reason="Document has no extractable text.",
            )

        # ----------------------------------------------------------------
        # Priority 1: embedded table of contents (bookmarks).
        #
        # The document's own hierarchy is authoritative when it is
        # structurally sound. When it is not, we deliberately fall
        # through to typography reconstruction rather than retrying on
        # the existing outline: bookmarks cannot be "re-tuned", so any
        # retry against them would be a repetition.
        # ----------------------------------------------------------------

        if parsed_document.existing_outline_nodes:
            existing_result, existing_validation = (
                self._evaluate_existing_outline(
                    parsed_document
                )
            )

            if existing_result is not None:
                return existing_result

            logger.info(
                "Embedded outline rejected by validation; "
                "falling through to typography reconstruction."
            )

        else:
            existing_validation = None

        # ----------------------------------------------------------------
        # Priority 2: typography-based reconstruction loop.
        # ----------------------------------------------------------------

        if not self.enable_typography_analysis:
            return self._fallback_result(
                reason=(
                    "Typography analysis is disabled and the "
                    "document ships no valid embedded outline."
                ),
                existing_outline_validation=existing_validation,
            )

        parameters = self.initial_parameters
        attempts: list[IngestionAttempt] = []

        attempt_number = 0

        while True:
            attempt_number += 1

            outline, validation = self._attempt(
                parsed_document=parsed_document,
                parameters=parameters,
            )

            decision = self.recovery_planner.plan(
                validation=validation,
                current_parameters=parameters,
                attempt_number=attempt_number,
            )

            attempts.append(
                IngestionAttempt(
                    attempt_number=attempt_number,
                    parameters=parameters,
                    outline=outline,
                    validation=validation,
                    decision=decision,
                )
            )

            logger.info(
                "Ingestion attempt evaluated",
                extra={
                    "attempt_number": attempt_number,
                    "action": decision.action.value,
                    "validation_score": validation.score,
                    "is_valid": validation.is_valid,
                    "heading_candidate_threshold": (
                        parameters.heading_candidate_threshold
                    ),
                    "max_level": parameters.max_level,
                },
            )

            if decision.action == RecoveryActionType.ACCEPT:
                outline.is_valid = True

                return IngestionOutlineResult(
                    outline=outline,
                    validation=validation,
                    succeeded=True,
                    attempts=attempts,
                    existing_outline_validation=(
                        existing_validation
                    ),
                )

            if decision.action == RecoveryActionType.FALLBACK:
                fallback_outline = self._fallback_outline()

                return IngestionOutlineResult(
                    outline=fallback_outline,
                    validation=validation,
                    succeeded=False,
                    attempts=attempts,
                    existing_outline_validation=(
                        existing_validation
                    ),
                )

            # RETRY-style action: the planner guarantees
            # next_parameters differs from `parameters`.
            assert decision.next_parameters is not None, (
                "RecoveryPlanner returned a retry action without "
                "next_parameters; this violates the no-op-retry "
                "invariant."
            )

            parameters = decision.next_parameters

    # ==================================================================
    # Existing-outline branch
    # ==================================================================

    def _evaluate_existing_outline(
        self,
        parsed_document: ParsedDocument,
    ) -> tuple[
        IngestionOutlineResult | None,
        OutlineValidationResult,
    ]:
        """Validate the embedded outline.

        Returns:
            Tuple of (accepted result or None, validation that was
            performed). The validation is always returned so the
            caller can attach it to whichever final outcome the
            pipeline produces -- including diagnostics when the
            typography branch takes over after a rejected TOC.
        """

        outline = DocumentOutline(
            nodes=parsed_document.existing_outline_nodes,
            source=OutlineSource.EXISTING,
            confidence=1.0,
            is_valid=False,
        )

        validation = self.outline_validator.validate(outline)

        logger.info(
            "Existing outline validated",
            extra={
                "is_valid": validation.is_valid,
                "score": validation.score,
                "error_count": validation.error_count,
                "warning_count": validation.warning_count,
                "node_count": validation.checked_nodes,
            },
        )

        if not validation.is_valid:
            return None, validation

        # ----------------------------------------------------------------
        # Enrichment: the bookmarks may cover only part of the real
        # hierarchy (generators often skip subsections). Merge
        # typography-derived headings into the validated outline and
        # keep the merge only when it validates and is strictly
        # larger. Any failure keeps the embedded outline untouched.
        # ----------------------------------------------------------------

        if self.enable_outline_enrichment:
            enriched_nodes = self.outline_enricher.enrich(
                parsed_document,
                outline.nodes,
            )

            if enriched_nodes:
                enriched_outline = DocumentOutline(
                    nodes=enriched_nodes,
                    source=OutlineSource.EXISTING,
                    confidence=1.0,
                    is_valid=False,
                )

                enriched_validation = (
                    self.outline_validator.validate(
                        enriched_outline
                    )
                )

                if (
                    enriched_validation.is_valid
                    and count_outline_nodes(enriched_nodes)
                    > count_outline_nodes(outline.nodes)
                ):
                    enriched_outline.is_valid = True

                    logger.info(
                        "Embedded outline accepted after "
                        "typography enrichment",
                        extra={
                            "original_nodes": (
                                count_outline_nodes(
                                    outline.nodes
                                )
                            ),
                            "enriched_nodes": (
                                count_outline_nodes(
                                    enriched_nodes
                                )
                            ),
                            "score": enriched_validation.score,
                        },
                    )

                    return (
                        IngestionOutlineResult(
                            outline=enriched_outline,
                            validation=enriched_validation,
                            succeeded=True,
                            attempts=[],
                            existing_outline_validation=(
                                validation
                            ),
                        ),
                        validation,
                    )

                logger.info(
                    "Enriched outline rejected; keeping the "
                    "original embedded outline.",
                    extra={
                        "is_valid": (
                            enriched_validation.is_valid
                        ),
                        "score": enriched_validation.score,
                    },
                )

        outline.is_valid = True

        return (
            IngestionOutlineResult(
                outline=outline,
                validation=validation,
                succeeded=True,
                attempts=[],
                existing_outline_validation=validation,
            ),
            validation,
        )

    # ==================================================================
    # Internals
    # ==================================================================

    def _attempt(
        self,
        parsed_document: ParsedDocument,
        parameters: ReconstructionParameters,
    ) -> tuple[DocumentOutline, OutlineValidationResult]:
        """Run one typography → reconstruction → validation pass."""

        analyzer = TypographyAnalyzer(
            heading_candidate_threshold=(
                parameters.heading_candidate_threshold
            ),
        )

        analysis = analyzer.analyze(parsed_document)

        reconstructor = OutlineReconstructor(
            max_level=parameters.max_level,
        )

        outline = reconstructor.reconstruct(
            analysis.heading_candidates
        )

        validation = self.outline_validator.validate(outline)

        return outline, validation

    @staticmethod
    def _fallback_outline() -> DocumentOutline:
        """Build the placeholder outline returned on FALLBACK."""

        return DocumentOutline(
            nodes=[],
            source=OutlineSource.FALLBACK,
            confidence=0.0,
            is_valid=False,
        )

    def _fallback_result(
        self,
        reason: str,
        existing_outline_validation: OutlineValidationResult | None = None,
    ) -> IngestionOutlineResult:
        """Build a full FALLBACK result without running any attempt.

        Used when reconstruction cannot meaningfully be attempted at
        all (e.g. no extractable text).
        """

        validation = OutlineValidationResult(
            is_valid=False,
            score=0.0,
            issues=[],
            checked_nodes=0,
            max_depth=0,
            duplicate_count=0,
        )

        logger.warning(reason)

        return IngestionOutlineResult(
            outline=self._fallback_outline(),
            validation=validation,
            succeeded=False,
            attempts=[],
            existing_outline_validation=(
                existing_outline_validation
            ),
        )
