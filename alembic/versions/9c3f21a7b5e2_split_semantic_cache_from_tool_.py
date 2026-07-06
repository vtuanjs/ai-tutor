"""split semantic cache from tool_escalations

Revision ID: 9c3f21a7b5e2
Revises: 7a1c2e9f4b3d
Create Date: 2026-07-06 20:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
import sqlmodel


# revision identifiers, used by Alembic.
revision: str = "9c3f21a7b5e2"
down_revision: Union[str, Sequence[str], None] = "7a1c2e9f4b3d"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# nomic-embed-text's output dimension — must match storages.postgres.models.EMBEDDING_DIM.
EMBEDDING_DIM = 768


def upgrade() -> None:
    """`ToolEscalation` and `SemanticCache` reuse were sharing one table
    (`tool_escalations`), conflating an audit trail with a pure reply
    cache — a repeat question became a cache hit and silently stopped
    appearing in the audit trail, undercounting the "recurring gap" signal
    the promote/review workflow depends on. This splits the embedding cache
    out into its own `semantic_cache_entries` table; `tool_escalations`
    keeps every other column and goes back to being a plain audit trail.
    Existing embeddings aren't backfilled into the new table — they were
    keyed by escalation row, not by a stable cache identity, so there is no
    lossless migration path; the cache simply starts cold."""
    op.create_table(
        "semantic_cache_entries",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("namespace", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=True),
        sa.Column("source_ref", sqlmodel.sql.sqltypes.AutoString(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_semantic_cache_entries_namespace"),
        "semantic_cache_entries",
        ["namespace"],
        unique=False,
    )
    op.create_index(
        op.f("ix_semantic_cache_entries_source_ref"),
        "semantic_cache_entries",
        ["source_ref"],
        unique=False,
    )
    op.create_index(
        op.f("ix_semantic_cache_entries_created_at"),
        "semantic_cache_entries",
        ["created_at"],
        unique=False,
    )
    op.drop_column("tool_escalations", "embedding")


def downgrade() -> None:
    """Best-effort reverse: recreates `tool_escalations.embedding` as an
    empty column (no data to restore, per the upgrade note above) and drops
    the new table."""
    op.add_column("tool_escalations", sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=True))
    op.drop_index(op.f("ix_semantic_cache_entries_created_at"), table_name="semantic_cache_entries")
    op.drop_index(op.f("ix_semantic_cache_entries_source_ref"), table_name="semantic_cache_entries")
    op.drop_index(op.f("ix_semantic_cache_entries_namespace"), table_name="semantic_cache_entries")
    op.drop_table("semantic_cache_entries")
