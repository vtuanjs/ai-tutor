"""add tool + group exemplar tables

Revision ID: d3a1f2b9c4e7
Revises: e967e75f905c
Create Date: 2026-07-07 10:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
import sqlmodel


# revision identifiers, used by Alembic.
revision: str = "d3a1f2b9c4e7"
down_revision: Union[str, Sequence[str], None] = "e967e75f905c"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# all-MiniLM-L6-v2's output dimension — must match storages.postgres.models.EMBEDDING_DIM.
EMBEDDING_DIM = 384


def upgrade() -> None:
    """Exemplar retrieval indexes for the 2-layer router: many concrete
    example queries per group (Layer 1a) and per tool (Layer 2), each embedded
    on its own, so retrieval ranks a group/tool by MAX similarity across its
    exemplars — query↔example-query similarity is far stronger than
    query↔abstract-description, which is where single-`embedding`-column
    routing failed on short/low-signal queries. Kept in sync from the in-code
    taxonomy/registry by `just sync-tools`, so both start empty. The HNSW
    index on each `embedding` makes the cosine-distance ranking an indexed
    lookup rather than a full scan at the thousands-of-tools scale this is
    built for."""
    op.create_table(
        "ai_tool_group_exemplars",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("group_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("exemplar_text", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_ai_tool_group_exemplars_group_id"),
        "ai_tool_group_exemplars",
        ["group_id"],
        unique=False,
    )
    op.create_index(
        "ix_ai_tool_group_exemplars_embedding",
        "ai_tool_group_exemplars",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )

    op.create_table(
        "ai_tool_exemplars",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("tool_name", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("group_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("exemplar_text", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_ai_tool_exemplars_tool_name"),
        "ai_tool_exemplars",
        ["tool_name"],
        unique=False,
    )
    op.create_index(
        op.f("ix_ai_tool_exemplars_group_id"),
        "ai_tool_exemplars",
        ["group_id"],
        unique=False,
    )
    op.create_index(
        "ix_ai_tool_exemplars_embedding",
        "ai_tool_exemplars",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    op.drop_index("ix_ai_tool_exemplars_embedding", table_name="ai_tool_exemplars")
    op.drop_index(op.f("ix_ai_tool_exemplars_group_id"), table_name="ai_tool_exemplars")
    op.drop_index(op.f("ix_ai_tool_exemplars_tool_name"), table_name="ai_tool_exemplars")
    op.drop_table("ai_tool_exemplars")
    op.drop_index("ix_ai_tool_group_exemplars_embedding", table_name="ai_tool_group_exemplars")
    op.drop_index(op.f("ix_ai_tool_group_exemplars_group_id"), table_name="ai_tool_group_exemplars")
    op.drop_table("ai_tool_group_exemplars")
