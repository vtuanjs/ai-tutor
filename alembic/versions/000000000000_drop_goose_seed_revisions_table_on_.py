"""drop goose seed revisions table on downgrade

Revision ID: 000000000000
Revises:
Create Date: 2026-07-05 22:56:08.415575

"""

from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
# Deliberately not a random hex id: this migration must sort first in
# `alembic/versions/` regardless of when it was authored, since it's the
# base of the chain (`down_revision=None`) and its downgrade must run last.
revision: str = "000000000000"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # No-op: goose_seed_revisions is goose's own tracking table (`just seed`),
    # not managed by Alembic — see `include_object` in alembic/env.py.
    pass


def downgrade() -> None:
    """Downgrade schema."""
    # A full `alembic downgrade base` should also clean up goose's tracking
    # table, since it's otherwise invisible to Alembic and would be left
    # behind as an orphan.
    op.execute('DROP TABLE IF EXISTS "goose_seed_revisions"')
