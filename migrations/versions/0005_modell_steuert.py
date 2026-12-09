"""Minutenraster: Markierung, wer den Raum gesteuert hat (Schalter „Modell steuert“ an = die
direkte Steuerung mit dem Modell, sonst der Blueprint).

Revision: 0005
"""

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("minuten", sa.Column("modell_steuert", sa.Boolean, nullable=True))


def downgrade() -> None:
    op.drop_column("minuten", "modell_steuert")
