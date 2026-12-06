"""Grundschema: Rohdaten, Minutenraster, Modelle, Vorhersagen, Bewertungen, Läufe.

Revision: 0001
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TS = sa.TIMESTAMP(timezone=True)
D = sa.Double

# Spalten des Minutenrasters (wie die Aufbereitung sie erzeugt)
MINUTEN_ZAHLEN = (
    "fuehler", "kalibrierung", "fuehler_korr", "fuehler_alter_min", "feuchte",
    "lebenszeichen_alter_min", "soll", "ventil", "extern", "trv_lokal", "aussen",
    "bewoelkung", "sonnenhoehe", "sonne", "restwaerme", "nachheiz_faktor",
    "verlust_korrektur", "nachwaerme_erwartet", "feuchte_spanne",
)
MINUTEN_BOOL = (
    "fuehler_lebt", "thermostat_aus", "heizt", "fenster_offen", "lueften_vermutet",
    "nach_lueften", "hausheizung_pause_annahme", "kochen", "ausschluss", "fit_ok",
)
MINUTEN_TEXT = ("modus", "hvac_action", "ausschluss_grund")


def upgrade() -> None:
    op.create_table(
        "einstellungen",
        sa.Column("schluessel", sa.Text, primary_key=True),
        sa.Column("wert", JSONB, nullable=False),
        sa.Column("geaendert", TS, nullable=False, server_default=sa.func.now()),
    )
    op.create_table(
        "laeufe",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("art", sa.Text, nullable=False),
        sa.Column("start", TS, nullable=False, server_default=sa.func.now()),
        sa.Column("ende", TS),
        sa.Column("status", sa.Text, nullable=False),
        sa.Column("meldung", sa.Text),
        sa.Column("code_version", sa.Text),
        sa.Column("parameter", JSONB),
    )
    op.create_index("ix_laeufe_art_start", "laeufe", ["art", sa.text("start DESC")])

    op.create_table(
        "entitaeten",
        sa.Column("entity_id", sa.Text, primary_key=True),
        sa.Column("domain", sa.Text, nullable=False),
        sa.Column("raum", sa.Text),  # NULL = global (Außen, Wetter, Sonne)
        sa.Column("rolle", sa.Text, nullable=False),
        sa.Column("einheit", sa.Text),
        sa.Column("mit_attributen", sa.Boolean, nullable=False, server_default=sa.false()),
    )
    op.create_table(
        "rohwerte",
        sa.Column("entity_id", sa.Text, nullable=False),
        sa.Column("ts", TS, nullable=False),  # last_updated (ändert sich auch bei Attributen)
        sa.Column("last_changed", TS),
        sa.Column("wert_num", D),
        sa.Column("wert_text", sa.Text),
        sa.Column("attribute", JSONB),  # nur climate/weather/sun
        sa.Column("startwert", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.PrimaryKeyConstraint("entity_id", "ts"),
    )
    op.execute("CREATE INDEX ix_rohwerte_ts_brin ON rohwerte USING brin (ts)")
    op.create_table(
        "export_stand",
        sa.Column("entity_id", sa.Text, primary_key=True),
        sa.Column("geholt_bis", TS, nullable=False),
        sa.Column("aktualisiert", TS, nullable=False, server_default=sa.func.now()),
    )

    op.create_table(
        "minuten",
        sa.Column("raum", sa.Text, nullable=False),
        sa.Column("ts", TS, nullable=False),
        *[sa.Column(c, D) for c in MINUTEN_ZAHLEN],
        *[sa.Column(c, sa.Boolean) for c in MINUTEN_BOOL],
        *[sa.Column(c, sa.Text) for c in MINUTEN_TEXT],
        sa.Column("lauf_id", sa.BigInteger),
        sa.PrimaryKeyConstraint("raum", "ts"),
    )
    op.execute("CREATE INDEX ix_minuten_ts_brin ON minuten USING brin (ts)")

    op.create_table(
        "modelle",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("lauf_id", sa.BigInteger, sa.ForeignKey("laeufe.id")),
        sa.Column("raum", sa.Text, nullable=False),
        sa.Column("stufe", sa.Text, nullable=False),  # A, B, B2, B3, C, C2, D, E, final
        sa.Column("struktur", sa.Text, nullable=False),
        sa.Column("werte", JSONB, nullable=False),
        sa.Column("frei", JSONB),
        sa.Column("sigma", JSONB),
        sa.Column("korrelation", JSONB),
        sa.Column("am_rand", JSONB),
        sa.Column("ll", D),
        sa.Column("n_mess", sa.Integer),
        sa.Column("kalibrierung", JSONB),
        sa.Column("gemeinsam", JSONB),
        sa.Column("zusatz", JSONB),  # Stufen-spezifisches (Tests, Protokoll)
        sa.Column("train_von", TS),
        sa.Column("train_bis", TS),
        sa.Column("erstellt", TS, nullable=False, server_default=sa.func.now()),
        sa.Column("code_version", sa.Text),
        sa.Column("aktiv", sa.Boolean, nullable=False, server_default=sa.false()),
    )
    op.create_index("ix_modelle_raum_stufe", "modelle", ["raum", "stufe", "erstellt"])
    op.execute("CREATE UNIQUE INDEX ux_modelle_aktiv ON modelle (raum) "
               "WHERE aktiv AND stufe = 'final'")

    op.create_table(
        "vorhersagen",
        sa.Column("modell_id", sa.BigInteger, sa.ForeignKey("modelle.id"), nullable=False),
        sa.Column("raum", sa.Text, nullable=False),
        sa.Column("start", TS, nullable=False),
        sa.Column("horizont", sa.SmallInteger, nullable=False),
        sa.Column("auswahl", sa.Text, nullable=False),  # realistisch / bekannt
        sa.Column("wert", D),
        sa.Column("intervall_halb", D),
        sa.Column("puls", sa.Boolean),
        sa.Column("morgens", sa.Boolean),
        sa.Column("nach_lueften", sa.Boolean),
        sa.Column("aenderung", sa.Boolean),
        sa.Column("blueprint", D),
        sa.Column("bleibt", D),
        sa.Column("ist", D),
        sa.Column("soll", D),
        sa.PrimaryKeyConstraint("modell_id", "raum", "start", "horizont", "auswahl"),
    )
    op.create_table(
        "bewertungen",
        sa.Column("lauf_id", sa.BigInteger, sa.ForeignKey("laeufe.id")),
        sa.Column("modell_id", sa.BigInteger, sa.ForeignKey("modelle.id"), nullable=False),
        sa.Column("raum", sa.Text, nullable=False),  # Raum oder 'alle'
        sa.Column("zeitraum", sa.Text, nullable=False),  # 'Training' oder Testtag 'JJJJ-MM-TT'
        sa.Column("situation", sa.Text, nullable=False),
        sa.Column("auswahl", sa.Text, nullable=False),
        sa.Column("horizont", sa.SmallInteger, nullable=False),
        sa.Column("n", sa.Integer, nullable=False),
        sa.Column("band_02", D),
        sa.Column("mae", D),
        sa.Column("intervall_trifft", D),
        sa.Column("intervall_halb", D),
        sa.Column("bleibt_band", D),
        sa.Column("bleibt_mae", D),
        sa.Column("blueprint_band", D),
        sa.Column("blueprint_mae", D),
        sa.Column("erstellt", TS, nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("modell_id", "raum", "zeitraum", "situation", "auswahl",
                                "horizont"),
    )


def downgrade() -> None:
    for t in ("bewertungen", "vorhersagen", "modelle", "minuten", "export_stand", "rohwerte",
              "entitaeten", "laeufe", "einstellungen"):
        op.drop_table(t)
