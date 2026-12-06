import pytest

from heizung_mpc.konfig import DB, HA, UI, KonfigFehler, datenbank_url, lade_konfig

VOLL = {"HA_URL": "http://ha.example:8123/", "HA_TOKEN": "geheim", "POSTGRES_HOST": "127.0.0.1",
        "POSTGRES_PORT": "5432", "POSTGRES_DB": "heizung", "POSTGRES_USER": "nutzer",
        "POSTGRES_PASSWORD": "p@ss/wort", "UI_SESSION_SECRET": "abc"}


def test_alles_da() -> None:
    k = lade_konfig(HA + DB + UI, umgebung=VOLL)
    assert k.ha_url == "http://ha.example:8123"
    assert k.datenbank_url == "postgresql+psycopg://nutzer:p%40ss%2Fwort@127.0.0.1:5432/heizung"
    assert k.ui_host == "127.0.0.1" and k.ui_port == 8080 and k.parquet_archiv
    for geheim in ("geheim", "p@ss", "abc"):
        assert geheim not in repr(k)


def test_fehlende_werden_genannt_ohne_werte() -> None:
    u = dict(VOLL)
    del u["POSTGRES_PASSWORD"]
    del u["UI_SESSION_SECRET"]
    with pytest.raises(KonfigFehler) as e:
        lade_konfig(DB + UI, umgebung=u)
    text = str(e.value)
    assert "POSTGRES_PASSWORD" in text and "UI_SESSION_SECRET" in text
    assert "nutzer" not in text and "geheim" not in text


def test_database_url_hat_vorrang() -> None:
    u = {"DATABASE_URL": "postgresql://a:b@db:5432/x"}
    assert datenbank_url(u) == "postgresql+psycopg://a:b@db:5432/x"
    lade_konfig(DB, umgebung=u)  # keine POSTGRES_* nötig


def test_ha_aus_env_datei_token_verdeckt(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HA_URL", raising=False)
    monkeypatch.delenv("HA_TOKEN", raising=False)
    env = tmp_path / ".env"
    env.write_text("HA_URL=http://ha.example:8123/\nHA_TOKEN=geheim123\n", encoding="utf-8")
    k = lade_konfig(HA, env_datei=env)
    assert k.ha_url == "http://ha.example:8123" and k.ha_token == "geheim123"
    assert "geheim123" not in repr(k)


def test_fehlender_token(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HA_URL", raising=False)
    monkeypatch.delenv("HA_TOKEN", raising=False)
    env = tmp_path / ".env"
    env.write_text("HA_URL=http://ha.example:8123\n", encoding="utf-8")
    with pytest.raises(KonfigFehler, match="HA_TOKEN"):
        lade_konfig(HA, env_datei=env)


def test_nur_benoetigtes_wird_geprueft() -> None:
    k = lade_konfig((), umgebung={})
    assert k.datenbank_url == "" and k.tz == "Europe/Berlin"
