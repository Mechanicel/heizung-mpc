"""Anmeldeseite im Aussehen der neuen Oberfläche (reines HTML, ohne NiceGUI)."""

from __future__ import annotations

from html import escape

from .rahmen import ORDNER, schriften_css

# Ein Raum, der das Soll erreicht: gemessen bis zum Punkt, danach die Vorhersage
BILD = """<svg viewBox="0 0 390 300" preserveAspectRatio="xMidYMax slice" aria-hidden="true">
<path d="M256 84C290 78 330 82 390 92V124C330 106 290 94 256 94z" fill="var(--wz)" opacity=".18"></path>
<path d="M0 72H390" stroke="var(--tinte)" stroke-width="2" stroke-dasharray="9 6"></path>
<path d="M256 89C290 85 330 92 390 108" fill="none" stroke="var(--wz)" stroke-width="2.500"></path>
<path d="M0 233H30V210H52V187H74V164H100V141H132V118H178V95H206V72H234V89H256" fill="none" stroke="var(--wz)" stroke-width="5" stroke-linejoin="round"></path>
<path d="M0 242H96V300H0zM204 266H216V300H204z" fill="var(--glut)"></path>
<path d="M0 299.500H390" stroke="var(--linie)"></path>
<path d="M256 0V300" stroke="var(--tinte)" stroke-width="1.500"></path>
<circle cx="256" cy="89" r="10" fill="var(--wz)" stroke="var(--grund)" stroke-width="3"></circle></svg>"""

STIL = """
body{margin:0;background:var(--grund);color:var(--tinte);font:400 16px/1.4 var(--text)}
main{max-width:430px;margin:0 auto;min-height:100dvh}
main>svg{display:block;width:100%;height:300px}
form{padding:30px 24px 40px;display:flex;flex-direction:column}
h1{margin:0 0 18px;font:600 38px/42px var(--schmal)}
label{font-weight:600;margin:10px 0 6px}
input{height:52px;box-sizing:border-box;border:1.5px solid var(--tinte2);border-radius:6px;
background:var(--flaeche);color:var(--tinte);padding:0 14px;font:500 18px var(--text)}
button{margin-top:16px;height:52px;border:0;border-radius:6px;background:var(--petrol);
color:var(--auf-petrol);font:600 17px var(--text);cursor:pointer}
input:focus-visible,button:focus-visible{outline:3px solid var(--glut);outline-offset:2px}
p{margin:0 0 4px;color:var(--tinte2)}p.f{margin:12px 0 0;color:var(--rot);font-weight:600}
"""


def _farben() -> str:
    """Farben aus `stil.css`; ohne Quasar gilt hier die Einstellung des Geräts."""
    css = (ORDNER / "stil.css").read_text(encoding="utf-8")
    hell = css[css.index(":root {"):css.index("}", css.index(":root {")) + 1]
    anfang = css.index("body.body--dark {")
    dunkel = css[anfang:css.index("}", anfang) + 1].replace("body.body--dark", ":root")
    return f"{hell}@media (prefers-color-scheme: dark){{{dunkel}}}"


def formular(titel: str, felder: str, fehler: str = "", hinweis: str = "") -> str:
    """`felder`: eigenes HTML der Eingabefelder; Fehler und Hinweis werden maskiert."""
    return (
        '<!doctype html><html lang="de"><head><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width,initial-scale=1"><meta name="color-scheme" '
        f'content="light dark"><title>{escape(titel)} – Heizung</title><style>{_farben()}{STIL}'
        f"{schriften_css()}</style></head><body><main>{BILD}<form method=\"post\">"
        f"<h1>{'Heizung' if titel == 'Anmelden' else escape(titel)}</h1>"
        + (f"<p>{escape(hinweis)}</p>" if hinweis else "") + felder
        + f'<button type="submit">{"Anmelden" if titel == "Anmelden" else "Speichern"}</button>'
        + (f'<p class="f" role="alert">{escape(fehler)}</p>' if fehler else "")
        + "</form></main></body></html>")
