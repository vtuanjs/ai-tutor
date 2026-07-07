"""add catalog_version to ai_tool_groups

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
    """Per-domain change signal: `sync_tool_catalog` skips re-embedding a
    domain whose stored `catalog_version` matches the in-code
    `ai_tutor.tools.CATALOG_VERSIONS`. Server default 0 so existing rows trail
    the code (version >= 1) and get re-synced on the next run."""
    op.add_column(
        "ai_tool_groups",
        sa.Column("catalog_version", sa.Integer(), server_default=sa.text("0"), nullable=False),
    )


def downgrade() -> None:
    op.drop_column("ai_tool_groups", "catalog_version")
