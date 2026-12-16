// Zeitleisten und Diagramme der neuen Oberfläche: zeichnet die Daten aus `ansicht/diagramm.py`
// als SVG. Untereinanderliegende Felder teilen sich die x-Achse, jedes hat eine y-Achse.
// - Ablesen: Maus oder Finger zeigt ein Fadenkreuz mit allen Werten.
// - Zeitpunkt: Griff unter dem Diagramm ziehen, Pfeiltasten gehen minutenweise.
// - Zoomen: Mausrad oder zwei Finger, Doppelklick zeigt wieder alles.
// Gerechnet wird hier nichts; nur gelesen, skaliert und gezeichnet.

const NS = "http://www.w3.org/2000/svg";
let nummer = 0;

function el(name, attribute = {}, text = null) {
  const e = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attribute)) if (v !== null && v !== undefined) e.setAttribute(k, v);
  if (text !== null) e.textContent = text;
  return e;
}

const uhrzeit = new Intl.DateTimeFormat("de-DE", { hour: "numeric", minute: "2-digit", timeZone: "Europe/Berlin" });

// Wert einer Treppe (letzter Punkt davor) oder einer Linie (dazwischen geradlinig) an der Stelle x
function wertBei(punkte, x, treppe) {
  if (!punkte || !punkte.length || x < punkte[0][0] || x > punkte[punkte.length - 1][0]) return null;
  let a = 0, b = punkte.length - 1;
  while (b - a > 1) { const m = (a + b) >> 1; if (punkte[m][0] <= x) a = m; else b = m; }
  if (punkte[b][0] <= x) a = b;
  const p = punkte[a], q = punkte[Math.min(a + 1, punkte.length - 1)];
  if (treppe || p === q || p[1] === null || q[1] === null) return p[1];
  return p[1] + ((q[1] - p[1]) * (x - p[0])) / (q[0] - p[0]);
}

const zahl = (v, stellen) => v.toFixed(stellen).replace(".", ",").replace("-", "−");

export default {
  template: `
    <div class="hz-dia" :class="{ 'hz-kompakt': spec.kompakt }">
      <div v-if="!spec.kompakt" class="hz-ablesen" aria-live="off">
        <div v-for="w in werte" :key="w.name" :class="{ 'hz-breit': w.breit }"><span>{{ w.name }}</span><b>{{ w.wert }}</b></div>
      </div>
      <div ref="flaeche" class="hz-flaeche"
        @pointermove="zeigen" @pointerdown="anfassen" @pointerup="loslassen" @pointercancel="loslassen"
        @pointerleave="weg" @wheel="rad" @dblclick="alles"></div>
      <div v-if="spec.kompakt && kreuz !== null" class="hz-schild" :style="{ left: schildX }">
        <div v-for="w in werte" :key="w.name"><span>{{ w.name }}</span> <b>{{ w.wert }}</b></div>
      </div>
      <div v-if="griff" class="hz-griff" :style="{ width: breiteFeld + 'px' }">
        <i></i><b :style="{ left: griffX }">{{ griffText }}</b>
        <input type="range" :min="sicht[0]" :max="sicht[1]" step="60000" :value="schnitt" :aria-label="'Vorhersage ab ' + griffText"
          @input="schieben" @change="geschoben">
      </div>
    </div>`,
  props: { spec: Object, griff: Boolean },
  data() {
    return { breite: 0, kreuz: null, ansicht: null, schnitt: 0, finger: {}, id: ++nummer };
  },
  computed: {
    rechts() { return this.spec.felder.some((f) => (f.striche || []).length) ? 40 : 0; },
    breiteFeld() { return Math.max(this.breite - this.rechts, 10); },
    sicht() { return this.ansicht || this.spec.x; },
    griffVon() { return Math.max(this.sicht[0], this.spec.grenzen ? this.spec.grenzen[0] : this.sicht[0]); },
    griffBis() { return Math.min(this.sicht[1], this.spec.grenzen ? this.spec.grenzen[1] : this.sicht[1]); },
    griffX() { return Math.min(Math.max(this.x(this.schnitt), 42), this.breiteFeld - 42) + "px"; },
    griffText() { return this.spec.grenzen && this.schnitt >= this.spec.grenzen[1] ? "ab jetzt" : "ab " + uhrzeit.format(this.schnitt); },
    schildX() { return Math.min(Math.max(this.x(this.kreuz), 70), this.breiteFeld - 60) + "px"; },
    werte() {
      const x = this.kreuz === null ? this.schnitt - 1 : this.kreuz;
      const erg = [{ name: this.spec.zeit ? "Um" : this.spec.xname || "", wert: this.spec.zeit ? uhrzeit.format(this.kreuz === null ? this.schnitt : x) : this.beschriftung(x) }];
      for (const a of this.spec.ablesen || []) {
        if (a.art === "spannen") {
          const t = [...new Set((a.bereiche || []).filter((b) => x >= b[0] && x < b[1]).map((b) => b[2]))];
          if (t.length || !a.nur_wenn) erg.push({ name: a.name, wert: t.join(", ") || "–", breit: !!a.nur_wenn });
          continue;
        }
        // die Vorhersage beginnt beim Zeitpunkt: ohne Fadenkreuz ihren ersten Wert zeigen
        const stelle = this.kreuz === null && a.pm ? this.schnitt : x;
        const v = wertBei(a.punkte, stelle, a.art === "treppe");
        let t = v === null ? "–" : zahl(v, a.stellen);
        if (v !== null && a.pm) { const h = wertBei(a.pm, stelle, false); if (h !== null) t += " ± " + zahl(h, a.stellen); }
        erg.push({ name: a.name, wert: v === null ? t : t + (a.einheit || "") });
      }
      return erg;
    },
  },
  watch: {
    spec(neu, alt) {
      this.schnitt = neu.punkt ? neu.punkt[0] : 0;
      // rückt das Fenster nur mit der Uhr weiter, bleibt der Zoom
      const weiter = alt && neu.zeit && neu.name === alt.name && Math.abs(neu.x[0] - alt.x[0]) < 900000;
      if (!weiter) this.ansicht = null;
      else if (this.ansicht) this.ansicht = [Math.max(this.ansicht[0], neu.x[0]), Math.min(this.ansicht[1], neu.x[1])];
      this.$nextTick(this.zeichne);
    },
    breite() { this.zeichne(); },
    ansicht() { this.zeichne(); },
    schnitt() { this.linien(); },
    kreuz() { this.linien(); },
  },
  mounted() {
    this.schnitt = this.spec.punkt ? this.spec.punkt[0] : 0;
    this.beobachter = new ResizeObserver(() => { const b = this.$refs.flaeche ? this.$refs.flaeche.clientWidth : 0; if (b && b !== this.breite) this.breite = b; });
    this.beobachter.observe(this.$refs.flaeche);
  },
  beforeUnmount() { if (this.beobachter) this.beobachter.disconnect(); },
  methods: {
    x(v) { const [a, b] = this.sicht; return ((v - a) / (b - a)) * this.breiteFeld; },
    beschriftung(x) {
      let t = "", d = Infinity;
      for (const s of this.spec.striche) if (Math.abs(s[0] - x) < d) { d = Math.abs(s[0] - x); t = s[2] || s[1]; }
      return t;
    },
    zeichne() {
      const f = this.$refs.flaeche;
      if (!f || this.breite < 20) return;
      const B = this.breiteFeld, spec = this.spec, einheit = spec.kompakt ? (this.breite > 260 && spec.hoch ? 30 : 13.5) : this.breite > 560 ? 56 : 42;
      let y = 6; const lage = [];
      for (const feld of spec.felder) {
        const hoehe = feld.streifen ? 10 : Math.round(feld.hoehe * einheit);
        if (lage.length && !spec.kompakt) y += feld.streifen ? 12 : 24; else if (lage.length) y += 6;
        lage.push([feld, y, hoehe]); y += hoehe;
      }
      const ende = y, H = ende + (spec.striche.length ? 24 : 4);
      const svg = el("svg", { width: this.breite, height: H, viewBox: `0 0 ${this.breite} ${H}`, role: "img", "aria-label": spec.beschreibung || spec.name || "Diagramm" });
      const defs = el("defs"), clip = el("clipPath", { id: `hz-c${this.id}` });
      clip.append(el("rect", { x: 0, y: 0, width: B, height: H }));
      const p = el("pattern", { id: `hz-s${this.id}`, width: 7, height: 7, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" });
      p.append(el("rect", { width: 2.6, height: 7, fill: "var(--rot)" }));
      defs.append(clip, p); svg.append(defs);
      for (const [feld, oben, hoehe] of lage) this.feld(svg, feld, oben, hoehe, B);
      const achse = el("g", { class: "hz-achse" });
      let letzte = -99;
      for (const s of this.xstriche()) {
        const x = this.x(s[0]);
        if (x < -1 || x > B + 1 || x - letzte < 16) continue;
        letzte = x;
        achse.append(el("text", { x, y: ende + 18, "text-anchor": x < 12 ? "start" : x > B - 12 ? "end" : "middle" }, s[1]));
      }
      svg.append(achse);
      this.ebene = el("g", {}); svg.append(this.ebene);
      this.hoehe = ende;
      f.replaceChildren(svg);
      this.linien();
    },
    xstriche() {
      if (!this.ansicht || !this.spec.zeit) return this.spec.striche;
      // beim Zoomen feinere Striche: volle 5, 10, 15, 30 oder 60 Minuten
      const [a, b] = this.ansicht, minuten = (b - a) / 60000;
      const s = [5, 10, 15, 30, 60, 120, 180].find((m) => minuten / m <= 8) || 360;
      const erg = [];
      for (let t = Math.ceil(a / (s * 60000)) * s * 60000; t <= b; t += s * 60000) erg.push([t, uhrzeit.format(t)]);
      return erg;
    },
    feld(svg, feld, oben, hoehe, B) {
      const g = el("g", { "clip-path": `url(#hz-c${this.id})` }), achse = el("g", { class: "hz-achse" });
      if (feld.streifen) {
        for (const [a, b, t] of feld.streifen) {
          const x0 = this.x(a), x1 = this.x(b), voll = t === "Modell";
          g.append(el("rect", { x: x0, y: oben, width: Math.max(x1 - x0, 0), height: hoehe - 2, fill: voll ? "var(--petrol)" : "var(--grund)", stroke: voll ? "none" : "var(--tinte2)", "stroke-width": 1.4 }));
        }
        svg.append(g);
        return;
      }
      const [lo, hi] = feld.y, Y = (v) => oben + ((hi - v) / (hi - lo)) * hoehe;
      for (const [v, t] of feld.striche || []) {
        g.append(el("line", { x1: 0, x2: B, y1: Y(v), y2: Y(v), stroke: "var(--linie)", "stroke-width": 1 }));
        achse.append(el("text", { x: B + 6, y: Y(v) + 4.5 }, t));
      }
      if (!(feld.striche || []).length) g.append(el("line", { x1: 0, x2: B, y1: Y(lo), y2: Y(lo), stroke: "var(--linie)" }));
      const marken = [];
      for (const e of feld.elemente) {
        if (e.art === "spanne") {
          for (const [a, b] of e.bereiche) {
            const x0 = this.x(a), w = Math.max(this.x(b) - x0, 2);
            g.append(el("rect", { x: x0, y: oben, width: w, height: hoehe, fill: e.muster ? `url(#hz-s${this.id})` : e.farbe, opacity: e.muster ? 0.45 : 0.25 }));
            if (!this.spec.kompakt) marken.push([x0, e.name, e.farbe]);
          }
        } else if (e.art === "band") {
          const p = e.punkte.filter((q) => q[1] !== null && q[2] !== null);
          if (p.length > 1) g.append(el("path", { d: "M" + p.map((q) => `${this.x(q[0]).toFixed(1)} ${Y(q[2]).toFixed(1)}`).join("L") + "L" + p.slice().reverse().map((q) => `${this.x(q[0]).toFixed(1)} ${Y(q[1]).toFixed(1)}`).join("L") + "Z", fill: e.farbe, opacity: 0.18 }));
        } else if (e.art === "balken") {
          for (const [a, b, u] of e.bereiche) {
            const x0 = this.x(a), w = Math.max(this.x(b) - x0, e.leer ? 4 : 2.5);
            g.append(el("rect", { x: x0, y: Y(u), width: w, height: Math.max(Y(lo) - Y(u), 1), fill: e.leer ? "none" : e.farbe, stroke: e.leer ? e.farbe : "none", "stroke-width": 2 }));
          }
        } else if (e.art === "linie") {
          let d = "", offen = false, vorher = null;
          for (const q of e.punkte) {
            if (q[1] === null) { if (e.treppe && offen) d += `H${this.x(q[0]).toFixed(1)}`; offen = false; continue; }
            const x = this.x(q[0]).toFixed(1), y = Y(q[1]).toFixed(1);
            d += !offen ? `M${x} ${y}` : e.treppe ? `H${x}V${y}` : `L${x} ${y}`;
            offen = true; vorher = q;
          }
          if (vorher) g.append(el("path", { d, fill: "none", stroke: e.farbe, "stroke-width": e.breite, "stroke-dasharray": e.strich || null, "stroke-linejoin": "round", opacity: e.blass ? 0.6 : null }));
          if (e.punkte.length && e.marken) for (const q of e.punkte) if (q[1] !== null) g.append(el("circle", { cx: this.x(q[0]), cy: Y(q[1]), r: 3.5, fill: e.farbe }));
        }
      }
      svg.append(g, achse);
      let frei = -99;
      for (const [x, t, farbe] of marken.sort((a, b) => a[0] - b[0])) {  // Text oben an der Spanne
        const x0 = Math.min(Math.max(x, 0), B - 7 * t.length);
        if (x0 < frei || x > B || x < -20) continue;
        const text = el("text", { x: x0 + 2, y: oben + 12, class: "hz-marke", fill: farbe }, t);
        svg.append(text); frei = x0 + 7 * t.length + 6;
      }
      if (!this.spec.kompakt && feld.name && feld !== this.spec.felder[0]) svg.append(el("text", { x: 0, y: oben - 6, class: "hz-marke", fill: "var(--tinte2)" }, feld.name));
    },
    linien() {
      if (!this.ebene) return;
      const g = [], B = this.breiteFeld, spec = this.spec;
      const senkrecht = (x, breite, strich) => el("line", { x1: x, x2: x, y1: 0, y2: this.hoehe, stroke: "var(--tinte)", "stroke-width": breite, "stroke-dasharray": strich });
      for (const l of spec.linien || []) {
        const x = this.x(l.art === "schnitt" ? this.schnitt : l.x);
        if (x >= 0 && x <= B) g.push(senkrecht(x, l.art === "schnitt" && !spec.kompakt ? 2 : 1, null));
      }
      if (spec.punkt && spec.punkt[1] !== null && spec.felder[0].y && this.schnitt === spec.punkt[0]) {
        const [lo, hi] = spec.felder[0].y, h = this.feldhoehe();
        const x = this.x(this.schnitt);
        if (x >= 0 && x <= B) g.push(el("circle", { cx: x, cy: 6 + ((hi - spec.punkt[1]) / (hi - lo)) * h, r: spec.kompakt ? 5 : 6, fill: spec.farbe, stroke: "var(--grund)", "stroke-width": 2 }));
      }
      if (this.kreuz !== null) g.push(senkrecht(this.x(this.kreuz), 1, "2 2"));
      this.ebene.replaceChildren(...g);
    },
    feldhoehe() {
      const s = this.spec, einheit = s.kompakt ? (this.breite > 260 && s.hoch ? 30 : 13.5) : this.breite > 560 ? 56 : 42;
      return Math.round(s.felder[0].hoehe * einheit);
    },
    stelle(ev) {
      const r = this.$refs.flaeche.getBoundingClientRect(), [a, b] = this.sicht;
      const x = ((ev.clientX - r.left) * (this.breite / r.width)) / this.breiteFeld;
      return x < 0 || x > 1 ? null : a + x * (b - a);
    },
    anfassen(ev) { this.finger[ev.pointerId] = ev.clientX; this.zeigen(ev); },
    zeigen(ev) {
      if (ev.pointerId in this.finger && Object.keys(this.finger).length === 2) {
        const alt = Object.values(this.finger), vorher = Math.abs(alt[0] - alt[1]);
        this.finger[ev.pointerId] = ev.clientX;
        const neu = Object.values(this.finger), jetzt = Math.abs(neu[0] - neu[1]);
        if (vorher > 20 && jetzt > 20) this.zoome(vorher / jetzt, this.stelle({ clientX: (neu[0] + neu[1]) / 2 }));
        return;
      }
      const x = this.stelle(ev);
      this.kreuz = x === null ? null : this.spec.zeit ? Math.floor(x / 60000) * 60000 : this.naechster(x);
    },
    naechster(x) { return this.spec.striche.reduce((a, s) => (Math.abs(s[0] - x) < Math.abs(a - x) ? s[0] : a), this.spec.striche[0][0]); },
    loslassen(ev) { delete this.finger[ev.pointerId]; if (ev.pointerType !== "mouse") this.kreuz = null; },
    weg(ev) { delete this.finger[ev.pointerId]; this.kreuz = null; },
    rad(ev) {
      if (this.spec.kompakt || !this.spec.zeit) return;
      ev.preventDefault();
      this.zoome(ev.deltaY > 0 ? 1.2 : 1 / 1.2, this.stelle(ev));
    },
    zoome(faktor, um) {
      if (um === null || this.spec.kompakt || !this.spec.zeit) return;
      const [a, b] = this.sicht, [A, E] = this.spec.x;
      let von = um - (um - a) * faktor, bis = um + (b - um) * faktor;
      if (bis - von < 20 * 60000) return;
      von = Math.max(von, A); bis = Math.min(bis, E);
      this.ansicht = von === A && bis === E ? null : [von, bis];
    },
    alles() { this.ansicht = null; },
    begrenzt(ev) {
      // nur Zeitpunkte, zu denen es Messungen gibt, höchstens „jetzt“
      const v = Math.min(Math.max(Math.round(Number(ev.target.value) / 60000) * 60000, this.griffVon), this.griffBis);
      if (Number(ev.target.value) !== v) ev.target.value = v;
      return v;
    },
    schieben(ev) { this.schnitt = this.begrenzt(ev); },
    geschoben(ev) { this.$emit("zeitpunkt", this.begrenzt(ev)); },
  },
};
