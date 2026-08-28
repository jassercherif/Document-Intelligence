"""add documents.ingestion_report

Persists each document's observable ingestion report (outline source,
validation, recovery attempts, chunking stats) so the UI can show how
a document was structured long after the synchronous /process call.

Revision ID: 0003
Revises: 0002
Create Date: 2026-08-24
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0003"
down_revision: str = "0002"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("ingestion_report", JSONB(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("documents", "ingestion_report")
