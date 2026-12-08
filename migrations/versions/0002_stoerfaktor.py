"""Störfaktor je Raum und Minute (Störgrößen-Zustand des Raummodells).

Die Reihe verrät, wann jemand zuhause ist: Sie bleibt in der Datenbank (CLAUDE.md, Regel 1).

Revision: 0002
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

TS = sa.TIMESTAMP(timezone=True)
D = sa.Double


def upgrade() -> None:
    op.create_table(
        "stoerfaktor",
        sa.Column("raum", sa.Text, nullable=False),
        sa.Column("ts", TS, nullable=False),
        sa.Column("variante", sa.Text, nullable=False),
        # unbekannte Zusatzwärme auf die Raumluft in K/h, mit Standardabweichung
        sa.Column("gefiltert", D),  # nur aus Meldungen bis zu dieser Minute
        sa.Column("sd_gefiltert", D),
        sa.Column("geglaettet", D),  # aus allen Meldungen (für die Analyse)
        sa.Column("sd_geglaettet", D),
        sa.Column("a", D),  # Lieferung der Hausheizung laut Modell (0..1)
        sa.Column("lauf_id", sa.BigInteger),
        sa.PrimaryKeyConstraint("raum", "ts"),
    )


def downgrade() -> None:
    op.drop_table("stoerfaktor")
