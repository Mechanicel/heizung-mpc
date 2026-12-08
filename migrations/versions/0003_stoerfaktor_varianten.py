"""Störfaktor: mehrere Varianten nebeneinander (z. B. C2 und die Detektor-Reihe).

Der Primärschlüssel bekommt die Variante dazu.

Revision: 0003
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint("stoerfaktor_pkey", "stoerfaktor", type_="primary")
    op.create_primary_key("stoerfaktor_pkey", "stoerfaktor", ["variante", "raum", "ts"])


def downgrade() -> None:
    # nur möglich, wenn höchstens eine Variante in der Tabelle steht
    op.drop_constraint("stoerfaktor_pkey", "stoerfaktor", type_="primary")
    op.create_primary_key("stoerfaktor_pkey", "stoerfaktor", ["raum", "ts"])
