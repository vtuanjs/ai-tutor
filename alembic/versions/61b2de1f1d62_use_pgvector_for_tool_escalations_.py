"""use pgvector for tool_escalations.embedding

Revision ID: 61b2de1f1d62
Revises: 32befdcf9966
Create Date: 2026-07-06 13:30:00.000000

"""

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "61b2de1f1d62"
down_revision: Union[str, Sequence[str], None] = "32befdcf9966"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# nomic-embed-text's output dimension — must match storages.postgres.models.EMBEDDING_DIM.
EMBEDDING_DIM = 768


def upgrade() -> None:
    """Upgrade schema."""
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    # Existing values are a JSON-encoded float array (e.g. "[0.1, 0.2, ...]"),
    # which is also valid pgvector literal syntax, so a plain text cast
    # round-trip converts them without a manual row-by-row rewrite. Any row
    # inserted before an embedding model was configured has a NULL value,
    # which casts through to NULL either way.
    op.execute(
        f"ALTER TABLE tool_escalations "
        f"ALTER COLUMN embedding TYPE vector({EMBEDDING_DIM}) "
        f"USING embedding::text::vector({EMBEDDING_DIM})"
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.execute(
        "ALTER TABLE tool_escalations ALTER COLUMN embedding TYPE json USING embedding::text::json"
    )
    op.execute("DROP EXTENSION IF EXISTS vector")
