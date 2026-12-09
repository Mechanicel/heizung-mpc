"""Protokoll des Reglers: jede Entscheidung der direkten Steuerung (Zustand, Kandidaten,
Wahl, vorhergesagter Verlauf), jeder ausgelöste Puls und jede Rückschaltung.

Revision: 0004
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "regler_protokoll",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.func.now()),
        sa.Column("raum", sa.Text, nullable=False),
        sa.Column("art", sa.Text, nullable=False),  # plan, puls, kontrolle, zurueck, fehler
        sa.Column("steuert", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("daten", JSONB, nullable=False),
    )
    op.create_index("regler_protokoll_raum_ts", "regler_protokoll", ["raum", "ts"])


def downgrade() -> None:
    op.drop_index("regler_protokoll_raum_ts", table_name="regler_protokoll")
    op.drop_table("regler_protokoll")
