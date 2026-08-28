"""add retrieval/thread performance indexes

Adoption path: databases created before Alembic (via create_all)
stamp 0001 and run this migration to pick up the hardening indexes.
Fresh installations get both via a normal 0001 -> 0002 sequence.

Revision ID: 0002
Revises: 0001
Create Date: 2026-08-24
"""

from __future__ import annotations

from alembic import op

revision: str = "0002"
down_revision: str = "0001"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # Serve per-document conversation filters (messages @> [...]).
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS ix_rag_conversations_messages
        ON rag_conversations USING gin (messages)
        """
    )

    # The QA read path fetches all chunks of one document in
    # reading order -- one composite index serves it.
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS ix_sections_document_chunk
        ON sections (document_id, chunk_index)
        """
    )


def downgrade() -> None:
    op.drop_index(
        "ix_sections_document_chunk", table_name="sections"
    )
    op.drop_index(
        "ix_rag_conversations_messages", table_name="rag_conversations"
    )
