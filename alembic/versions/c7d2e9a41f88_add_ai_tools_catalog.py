"""add ai_tools catalog

Revision ID: c7d2e9a41f88
Revises: b4e1c7a90f23
Create Date: 2026-07-07 09:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from pgvector.sqlalchemy import Vector
import sqlmodel


# revision identifiers, used by Alembic.
revision: str = "c7d2e9a41f88"
down_revision: Union[str, Sequence[str], None] = "b4e1c7a90f23"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# nomic-embed-text's output dimension — must match storages.postgres.models.EMBEDDING_DIM.
EMBEDDING_DIM = 768


def upgrade() -> None:
    """Layer-2 tool catalog for the 2-layer routing architecture: discovery
    metadata (description + embedding + group_id) for every raw tool, so tool
    selection becomes a `group_id`-filtered, embedding-ranked SQL query
    instead of binding every schema into the prompt. Kept in sync from the
    in-code `TOOL_REGISTRY` by `just sync-tools`, so it starts empty. The GIN
    index on `tool_metadata` is created ahead of the (deferred) multi-tenant
    ACL filters that will use it; the HNSW index makes the cosine-distance
    `ORDER BY` an indexed lookup rather than a full scan."""
    op.create_table(
        "ai_tools",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("name", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("group_id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("description", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("schema_json", sa.JSON(), nullable=False),
        sa.Column(
            "tool_metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_ai_tools_name"), "ai_tools", ["name"], unique=True)
    op.create_index(op.f("ix_ai_tools_group_id"), "ai_tools", ["group_id"], unique=False)
    op.create_index(
        "ix_ai_tools_embedding",
        "ai_tools",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.create_index(
        "ix_ai_tools_metadata",
        "ai_tools",
        ["tool_metadata"],
        unique=False,
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_index("ix_ai_tools_metadata", table_name="ai_tools")
    op.drop_index("ix_ai_tools_embedding", table_name="ai_tools")
    op.drop_index(op.f("ix_ai_tools_group_id"), table_name="ai_tools")
    op.drop_index(op.f("ix_ai_tools_name"), table_name="ai_tools")
    op.drop_table("ai_tools")
