"""add content hashes to ai_tools and ai_tool_groups

Revision ID: f0a3d2c519be
Revises: d3a1f2b9c4e7
Create Date: 2026-07-07 12:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "f0a3d2c519be"
down_revision: Union[str, Sequence[str], None] = "d3a1f2b9c4e7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Per-row change signals: `sync_tool_catalog` skips re-embedding a tool
    whose stored `ai_tools.content_hash` matches its in-code
    `ai_tutor.tools.catalog.tool_content_hash`, and a group whose
    `ai_tool_groups.catalog_hash` matches its `group_content_hash`. Server
    default '' so existing rows never match a real hash and get re-synced on the
    next run."""
    op.add_column(
        "ai_tools",
        sa.Column("content_hash", sa.String(), server_default=sa.text("''"), nullable=False),
    )
    op.add_column(
        "ai_tool_groups",
        sa.Column("catalog_hash", sa.String(), server_default=sa.text("''"), nullable=False),
    )


def downgrade() -> None:
    op.drop_column("ai_tool_groups", "catalog_hash")
    op.drop_column("ai_tools", "content_hash")
