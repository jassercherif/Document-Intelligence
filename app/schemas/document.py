from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.models.document import DocumentStatus


class DocumentResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    id: UUID
    filename: str
    mime_type: str
    status: DocumentStatus
    created_at: datetime


class DocumentListResponse(BaseModel):

    items: list[DocumentResponse]
    total: int