"""rename user hashed_password to password

Revision ID: 02d5f87db66b
Revises: 39b986fbae79
Create Date: 2026-07-04 12:36:50.024706

"""

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "02d5f87db66b"
down_revision: Union[str, Sequence[str], None] = "39b986fbae79"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.alter_column("users", "hashed_password", new_column_name="password")


def downgrade() -> None:
    """Downgrade schema."""
    op.alter_column("users", "password", new_column_name="hashed_password")
