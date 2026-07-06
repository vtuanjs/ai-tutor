"""add admin roles and escalation review fields

Revision ID: b4e1c7a90f23
Revises: 9c3f21a7b5e2
Create Date: 2026-07-06 21:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "b4e1c7a90f23"
down_revision: Union[str, Sequence[str], None] = "9c3f21a7b5e2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Adds the account-role column (`users.type`) and the admin-review
    columns on `tool_escalations` (`source`/`name`/`status`). Stored as plain
    string columns (not native Postgres enums) to match the SQLModel models
    and keep the vocabulary growable without an enum-type migration. Server
    defaults backfill existing rows (`USER` / `ai_tutor` / `NEW`)."""
    op.add_column("users", sa.Column("type", sa.String(), nullable=False, server_default="USER"))
    op.add_column(
        "tool_escalations",
        sa.Column("source", sa.String(), nullable=False, server_default="ai_tutor"),
    )
    op.add_column("tool_escalations", sa.Column("name", sa.String(), nullable=True))
    op.add_column(
        "tool_escalations",
        sa.Column("status", sa.String(), nullable=False, server_default="NEW"),
    )
    op.create_index(
        op.f("ix_tool_escalations_source"), "tool_escalations", ["source"], unique=False
    )
    op.create_index(
        op.f("ix_tool_escalations_status"), "tool_escalations", ["status"], unique=False
    )
    op.create_unique_constraint("uq_tool_escalations_name", "tool_escalations", ["name"])


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint("uq_tool_escalations_name", "tool_escalations", type_="unique")
    op.drop_index(op.f("ix_tool_escalations_status"), table_name="tool_escalations")
    op.drop_index(op.f("ix_tool_escalations_source"), table_name="tool_escalations")
    op.drop_column("tool_escalations", "status")
    op.drop_column("tool_escalations", "name")
    op.drop_column("tool_escalations", "source")
    op.drop_column("users", "type")
