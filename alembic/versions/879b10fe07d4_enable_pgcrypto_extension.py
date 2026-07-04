"""enable pgcrypto extension

Revision ID: 879b10fe07d4
Revises: 02d5f87db66b
Create Date: 2026-07-04 12:38:55.507832

"""

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "879b10fe07d4"
down_revision: Union[str, Sequence[str], None] = "02d5f87db66b"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # needed by db/seed/*.sql to hash seeded passwords with crypt()/gen_salt()
    op.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("DROP EXTENSION IF EXISTS pgcrypto")
