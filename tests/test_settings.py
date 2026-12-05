from pathlib import Path

import pytest

from heizung_mpc.settings import lade_ha_settings


def test_laedt_und_verdeckt_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HA_URL", raising=False)
    monkeypatch.delenv("HA_TOKEN", raising=False)
    env = tmp_path / ".env"
    env.write_text("HA_URL=http://ha.example:8123/\nHA_TOKEN=geheim123\n", encoding="utf-8")
    s = lade_ha_settings(env)
    assert s.url == "http://ha.example:8123"
    assert s.token == "geheim123"
    assert "geheim123" not in repr(s)


def test_fehlender_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HA_URL", raising=False)
    monkeypatch.delenv("HA_TOKEN", raising=False)
    env = tmp_path / ".env"
    env.write_text("HA_URL=http://ha.example:8123\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="HA_TOKEN"):
        lade_ha_settings(env)
