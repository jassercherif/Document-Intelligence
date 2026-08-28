"""initial schema -- users, refresh tokens, documents, files,
sections (pgvector), rag conversations

Revision ID: 0001
Revises:
Create Date: 2026-08-24
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

from pgvector.sqlalchemy import Vector

from app.core.constants import EMBEDDING_DIMENSIONS

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # pgvector powers `sections.embedding`; the docker-compose image
    # ships the extension binaries but it must be enabled per database.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    # ------------------------------------------------------------------
    # users
    # ------------------------------------------------------------------
    op.create_table(
        "users",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("email", sa.String(255), nullable=False),
        sa.Column("password", sa.String(255), nullable=False),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index("ix_users_id", "users", ["id"])
    op.create_index("ix_users_email", "users", ["email"], unique=True)

    # ------------------------------------------------------------------
    # refresh_tokens
    # ------------------------------------------------------------------
    op.create_table(
        "refresh_tokens",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "user_id",
            UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("token_hash", sa.String(64), nullable=False),
        sa.Column("family_id", UUID(as_uuid=True), nullable=False),
        sa.Column(
            "expires_at", sa.DateTime(timezone=True), nullable=False
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("revoked_at", sa.DateTime(timezone=True)),
        sa.Column(
            "replaced_by_token_id",
            UUID(as_uuid=True),
            sa.ForeignKey(
                "refresh_tokens.id", ondelete="CASCADE"
            ),
        ),
        sa.Column("ip_address", sa.String(45)),
        sa.Column("user_agent", sa.String(255)),
    )
    op.create_index(
        "ix_refresh_tokens_user_id", "refresh_tokens", ["user_id"]
    )
    op.create_index(
        "ix_refresh_tokens_token_hash",
        "refresh_tokens",
        ["token_hash"],
        unique=True,
    )
    op.create_index(
        "ix_refresh_tokens_family_id", "refresh_tokens", ["family_id"]
    )

    # ------------------------------------------------------------------
    # documents
    # ------------------------------------------------------------------
    op.create_table(
        "documents",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("mime_type", sa.String(100), nullable=False),
        sa.Column("status", sa.String(50), nullable=False),
        sa.Column("checksum", sa.String(64), nullable=False),
        sa.Column(
            "user_id",
            UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index("ix_documents_status", "documents", ["status"])
    op.create_index(
        "ix_documents_checksum", "documents", ["checksum"], unique=True
    )
    op.create_index(
        "ix_documents_user_id", "documents", ["user_id"]
    )

    # ------------------------------------------------------------------
    # document_files (1:1 with documents)
    # ------------------------------------------------------------------
    op.create_table(
        "document_files",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "document_id",
            UUID(as_uuid=True),
            sa.ForeignKey(
                "documents.id", ondelete="CASCADE"
            ),
            nullable=False,
        ),
        sa.Column("content", sa.LargeBinary(), nullable=False),
    )
    op.create_index(
        "ix_document_files_document_id",
        "document_files",
        ["document_id"],
        unique=True,
    )

    # ------------------------------------------------------------------
    # sections (retrievable chunks with embeddings)
    # ------------------------------------------------------------------
    op.create_table(
        "sections",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "document_id",
            UUID(as_uuid=True),
            sa.ForeignKey(
                "documents.id", ondelete="CASCADE"
            ),
            nullable=False,
        ),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(20), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("page_start", sa.Integer(), nullable=False),
        sa.Column("page_end", sa.Integer(), nullable=False),
        sa.Column("section_path", JSONB(), nullable=False),
        sa.Column("heading_title", sa.String(500)),
        sa.Column("heading_level", sa.Integer()),
        sa.Column(
            "embedding",
            Vector(EMBEDDING_DIMENSIONS),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    # The retrieval read path is "all chunks of one document, in
    # reading order" -- serve it with one composite index.
    op.create_index(
        "ix_sections_document_chunk",
        "sections",
        ["document_id", "chunk_index"],
    )

    # ------------------------------------------------------------------
    # rag_conversations (durable QA threads / checkpoint state)
    # ------------------------------------------------------------------
    op.create_table(
        "rag_conversations",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "user_id",
            UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("title", sa.String(255)),
        sa.Column("messages", JSONB(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_rag_conversations_user_id",
        "rag_conversations",
        ["user_id"],
    )
    # Conversations are filtered per document through JSONB
    # containment (`messages @> ...`); GIN keeps that fast.
    op.create_index(
        "ix_rag_conversations_messages",
        "rag_conversations",
        ["messages"],
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_index(
        "ix_rag_conversations_messages", table_name="rag_conversations"
    )
    op.drop_index(
        "ix_rag_conversations_user_id", table_name="rag_conversations"
    )
    op.drop_table("rag_conversations")

    op.drop_index(
        "ix_sections_document_chunk", table_name="sections"
    )
    op.drop_table("sections")

    op.drop_index(
        "ix_document_files_document_id", table_name="document_files"
    )
    op.drop_table("document_files")

    op.drop_index("ix_documents_user_id", table_name="documents")
    op.drop_index("ix_documents_checksum", table_name="documents")
    op.drop_index("ix_documents_status", table_name="documents")
    op.drop_table("documents")

    op.drop_index(
        "ix_refresh_tokens_family_id", table_name="refresh_tokens"
    )
    op.drop_index(
        "ix_refresh_tokens_token_hash", table_name="refresh_tokens"
    )
    op.drop_index(
        "ix_refresh_tokens_user_id", table_name="refresh_tokens"
    )
    op.drop_table("refresh_tokens")

    op.drop_index("ix_users_email", table_name="users")
    op.drop_index("ix_users_id", table_name="users")
    op.drop_table("users")

    op.execute("DROP EXTENSION IF EXISTS vector")
