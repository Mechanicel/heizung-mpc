"""Minutenraster: Öffnungsanteil je Minute. `offen_anteil` ist der Anteil der Minute, in dem
das Ventil offen war und das Thermostat heizte (0 … 1), `offen_ventil` die mittlere Öffnung in
dieser Zeit in Prozent – sekundengenau aus den Zeitstempeln der Rohmeldungen statt nur aus dem
Zustand zum Minutenbeginn (PLAN.md „Direkte Steuerung“, „Öffnungsanteil je Minute“).

Revision: 0006
"""

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("minuten", sa.Column("offen_anteil", sa.Float, nullable=True))
    op.add_column("minuten", sa.Column("offen_ventil", sa.Float, nullable=True))


def downgrade() -> None:
    op.drop_column("minuten", "offen_ventil")
    op.drop_column("minuten", "offen_anteil")
