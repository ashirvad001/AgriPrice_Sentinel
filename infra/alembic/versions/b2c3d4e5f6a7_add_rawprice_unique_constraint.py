"""add_rawprice_unique_constraint

Revision ID: b2c3d4e5f6a7
Revises: a1b2c3d4e5f6
Create Date: 2026-04-19 01:25:00.000000

"""
from typing import Sequence, Union



# revision identifiers, used by Alembic.
revision: str = 'b2c3d4e5f6a7'
down_revision: Union[str, Sequence[str], None] = 'a1b2c3d4e5f6'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Retired. Never delete observations sharing a state, crop and day."""
    pass


def downgrade() -> None:
    # The successor handles both previously applied and skipped constraints.
    pass
