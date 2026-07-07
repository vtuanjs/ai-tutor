"""add ai_tool_groups catalog

Revision ID: e967e75f905c
Revises: c7d2e9a41f88
Create Date: 2026-07-07 15:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
import sqlmodel


# revision identifiers, used by Alembic.
revision: str = "e967e75f905c"
down_revision: Union[str, Sequence[str], None] = "c7d2e9a41f88"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# all-MiniLM-L6-v2's output dimension — must match storages.postgres.models.EMBEDDING_DIM.
EMBEDDING_DIM = 384


def upgrade() -> None:
    """Layer-1 group catalog for the 2-layer routing architecture: one row
    per `ToolGroup` (description + embedding), so classifying a query into a
    domain can start as an embedding-ranked SQL query narrowing to a handful
    of candidates, before the LLM router confirms one of them. Kept in sync
    from the in-code `TOOL_GROUP_DESCRIPTIONS` by `just sync-tools`, so it
    starts empty. The HNSW index makes the cosine-distance `ORDER BY` an
    indexed lookup rather than a full scan."""
    op.create_table(
        "ai_tool_groups",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("group_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("description", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_ai_tool_groups_group_id"), "ai_tool_groups", ["group_id"], unique=True)
    op.create_index(
        "ix_ai_tool_groups_embedding",
        "ai_tool_groups",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    op.drop_index("ix_ai_tool_groups_embedding", table_name="ai_tool_groups")
    op.drop_index(op.f("ix_ai_tool_groups_group_id"), table_name="ai_tool_groups")
    op.drop_table("ai_tool_groups")
