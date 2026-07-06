"""generalize tool_escalations reply storage

Revision ID: 7a1c2e9f4b3d
Revises: 61b2de1f1d62
Create Date: 2026-07-06 12:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel


# revision identifiers, used by Alembic.
revision: str = "7a1c2e9f4b3d"
down_revision: Union[str, Sequence[str], None] = "61b2de1f1d62"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Replace escalation-specific `steps`/`final_answer` columns with a
    generic `reply_schema`/`reply_payload` pair, so this table can back any
    `ai_gateway.cache.SemanticCache` use, not just the escalation tool
    group's. Existing rows are migrated in place — `reply_payload` gets
    `{"steps": ..., "final_answer": ...}`, the exact shape
    `EscalationOutput.model_dump(mode="json")` produces, and `reply_schema`
    is backfilled to `"EscalationOutput"` since every existing row came from
    that module."""
    op.add_column("tool_escalations", sa.Column("reply_schema", sa.String(), nullable=True))
    op.add_column("tool_escalations", sa.Column("reply_payload", sa.JSON(), nullable=True))
    op.execute("UPDATE tool_escalations SET reply_schema = 'EscalationOutput'")
    op.execute(
        "UPDATE tool_escalations SET reply_payload = "
        "json_build_object('steps', steps, 'final_answer', final_answer)"
    )
    op.alter_column("tool_escalations", "reply_schema", nullable=False)
    op.alter_column("tool_escalations", "reply_payload", nullable=False)
    op.drop_column("tool_escalations", "steps")
    op.drop_column("tool_escalations", "final_answer")


def downgrade() -> None:
    """Best-effort reverse: only round-trips rows whose `reply_payload`
    still has the `EscalationOutput` shape (`steps`/`final_answer`) — a row
    saved by some other future caller of the generic cache has no
    equivalent under the old schema and downgrades to empty/blank values."""
    op.add_column("tool_escalations", sa.Column("steps", sa.JSON(), nullable=True))
    op.add_column(
        "tool_escalations",
        sa.Column("final_answer", sqlmodel.sql.sqltypes.AutoString(), nullable=True),
    )
    op.execute("UPDATE tool_escalations SET steps = reply_payload -> 'steps'")
    op.execute("UPDATE tool_escalations SET final_answer = reply_payload ->> 'final_answer'")
    op.alter_column("tool_escalations", "steps", nullable=False)
    op.alter_column("tool_escalations", "final_answer", nullable=False)
    op.drop_column("tool_escalations", "reply_payload")
    op.drop_column("tool_escalations", "reply_schema")
