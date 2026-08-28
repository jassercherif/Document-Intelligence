"""Exceptions raised by the document ingestion pipeline."""


class IngestionError(Exception):
    """Base exception for document ingestion errors."""


class UnsupportedDocumentError(IngestionError):
    """Raised when the document format is not supported."""


class DocumentParsingError(IngestionError):
    """Raised when a document cannot be parsed."""


class DocumentTooLargeError(IngestionError):
    """Raised when a document exceeds the configured limits."""


class DocumentPageLimitExceeded(IngestionError):
    """Raised when a document contains too many pages."""