// SpriteSheet MP3 deck: sheet chrome (same as MP2) + hand-placed SVG diagrams. Numbers are typed from
// artifacts/metrics (cited in script.md); sprite grids come from the generation bank (sprites.js).
(function () {
  const NS = "http://www.w3.org/2000/svg", SP = window.SP || {};
  const ACC = "#2d56ce", ACCBG = "#edf2fd", ACCL = "#b9c9f3", INK = "#1d2126", MUT = "#687083", FAINT = "#9aa1ae", LINE = "#e3e6eb", BG0 = "#f1f3f6", GREEN = "#3f8f3a", RED = "#c8412c";
  const colName = (i) => { let s = ""; i += 1; while (i > 0) { const m = (i - 1) % 26; s = String.fromCharCode(65 + m) + s; i = Math.floor((i - 1) / 26); } return s; };
  function svg(parent, w, h) { const s = document.createElementNS(NS, "svg"); s.setAttribute("width", w); s.setAttribute("height", h); s.style.position = "absolute"; s.style.left = 0; s.style.top = 0; s.style.overflow = "visible"; parent.appendChild(s); return s; }
  function E(p, tag, a = {}, text) { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); if (text !== undefined) e.textContent = text; p.appendChild(e); return e; }
  function H(p, html, x, y, w, cls = "", style = "") { const d = document.createElement("div"); d.className = "abs " + cls; d.style.cssText = `left:${x}px;top:${y}px;${w ? `width:${w}px;` : ""}${style}`; d.innerHTML = html; p.appendChild(d); return d; }
  function box(p, x, y, w, h, o = {}) { return E(p, "rect", { x, y, width: w, height: h, fill: o.fill || "#fff", stroke: o.stroke || LINE, "stroke-width": o.sw || 1 }); }
  function txt(p, x, y, s, o = {}) { return E(p, "text", { x, y, "font-size": o.size || 13, fill: o.fill || INK, "font-weight": o.weight || 400, "text-anchor": o.anchor || "start", class: o.mono ? "m" : "" }, s); }
  function arrow(s, d, o = {}) { if (!s._ah) { const df = E(s, "defs"), id = "ah" + Math.random().toString(36).slice(2); const m = E(df, "marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }); E(m, "path", { d: "M0,1 L9,5 L0,9 z", fill: "#7d8594" }); s._ah = `url(#${id})`; } return E(s, "path", { d, fill: "none", stroke: o.stroke || "#7d8594", "stroke-width": o.sw || 1.4, "marker-end": s._ah, "stroke-dasharray": o.dash || "" }); }
  function sprite(p, sp, x, y, cell, o = {}) {
    const g = sp.g, n = g.length, G = E(p, "g", { transform: `translate(${x},${y})`, "shape-rendering": "crispEdges" });
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) { const v = g[r][c]; if (o.upto != null && Math.floor(r / 3) * 8 + Math.floor(c / 3) >= o.upto) { E(G, "rect", { x: c * cell, y: r * cell, width: cell + .3, height: cell + .3, fill: "#d9d6de" }); continue; } E(G, "rect", { x: c * cell, y: r * cell, width: cell + .3, height: cell + .3, fill: sp.pal[v] }); }
    if (o.patch) { let d = ""; for (let i = 0; i <= n; i += 3) d += `M${i * cell} 0V${n * cell}M0 ${i * cell}H${n * cell}`; E(G, "path", { d, stroke: "rgba(255,255,255,.85)", "stroke-width": 1.2, fill: "none" }); }
    E(G, "rect", { width: n * cell, height: n * cell, fill: "none", stroke: LINE });
    return G;
  }
  const lab = (s, x, y, t, c) => txt(s, x, y, t.toUpperCase(), { size: 11.5, fill: c || FAINT, mono: 1 });
  const el = (id) => document.getElementById(id);

  // ---------- chrome ----------
  const slides = [...document.querySelectorAll(".slide")], tabNames = slides.map((s) => s.dataset.tab);
  slides.forEach((sl, k) => {
    const fb = document.createElement("div"); fb.className = "fbar";
    fb.innerHTML = `<div class="nb">${sl.dataset.ref}</div><div class="fx">fx</div><code></code>`; fb.querySelector("code").textContent = sl.dataset.f;
    const ch = document.createElement("div"); ch.className = "colhdr"; for (let i = 0; i < 20; i++) ch.innerHTML += `<span>${colName(i)}</span>`;
    const rh = document.createElement("div"); rh.className = "rowhdr"; for (let r = 1; r <= 25; r++) rh.innerHTML += `<span>${r}</span>`;
    const sh = document.createElement("div"); sh.className = "sheet";
    const tb = document.createElement("div"); tb.className = "tabs";
    tabNames.forEach((t, j) => tb.innerHTML += `<span class="${j === k ? "on" : ""}">${t}</span>`);
    tb.innerHTML += `<span class="meta">Team Whiplash · SE 390 MP3</span><span class="pg">${k + 1} / ${slides.length}</span>`;
    const corner = document.createElement("div"); corner.className = "corner";
    sl.prepend(sh, fb, ch, rh, corner); sl.appendChild(tb);
  });

  // ---------- 2: then/now bars ----------
  function hbar(id, items) {
    const d = el(id); if (!d) return; const s = svg(d, 430, 44), max = Math.max(...items.map((i) => i.v));
    items.forEach((it, k) => { const y = k * 22; E(s, "rect", { x: 0, y, width: Math.max(2, 330 * it.v / max), height: 14, fill: it.c }); txt(s, 338, y + 12, it.t, { size: 12, fill: MUT, mono: 1 }); });
  }
  hbar("bar-formulas", [{ v: 493532, c: "#c5cad3", t: "MP2" }, { v: 18097, c: ACC, t: "now" }]);
  hbar("bar-speed", [{ v: 378, c: "#c5cad3", t: "MP2, first edit" }, { v: 32, c: ACCL, t: "now, first edit" }, { v: 10, c: ACC, t: "now, later" }]);

  // ---------- 3: generation labels + chart ----------
  (function () {
    const host = el("evo-labels"); if (!host) return; const body = host.parentElement, sc = 640 / 822;
    const rows = [["Mosaic 1", "conv decoder · MP2"], ["Mosaic 2", "diffusion · MP2"], ["Mosaic 3", "patch transformer · MP2 demo"], ["Mosaic 4", "colours, then shapes"], ["Mosaic 5", "taught by a big model"], ["Mosaic 6", "1M teacher drawings"], ["Mosaic 7", "+ size words · today"]];
    rows.forEach((r, k) => H(body, `<b>${r[0]}</b>${r[1]}`, 0, 140 + (6 + 102 * k + 30) * sc, 310, "rowlab", ""));
    const d = el("gen-chart"), s = svg(d, 420, 560);
    lab(s, 0, 12, "Vision-model judge, 187 held-out prompts × 8 seeds");
    const gens = ["M3", "M4", "M5", "M6", "M7"], naming = [54, 60, 69, 69, 67], clear = [22, 32, 42, 48, 46];
    const X = (i) => 30 + i * 72, Y = (v) => 380 - v * 4.4;
    [0, 25, 50, 75].forEach((t) => { E(s, "line", { x1: 20, x2: 400, y1: Y(t), y2: Y(t), stroke: BG0 }); txt(s, 14, Y(t) + 4, t + "%", { size: 11, fill: FAINT, anchor: "end", mono: 1 }); });
    [[naming, ACC, "named correctly"], [clear, GREEN, "clear shape"]].forEach(([v, c, name]) => {
      E(s, "path", { d: v.map((y, i) => (i ? "L" : "M") + X(i) + " " + Y(y)).join(""), fill: "none", stroke: c, "stroke-width": 2.5 });
      v.forEach((y, i) => { E(s, "circle", { cx: X(i), cy: Y(y), r: 4.5, fill: c }); txt(s, X(i), Y(y) - 11, y + "%", { size: 12.5, fill: c, anchor: "middle", weight: 600 }); });
      txt(s, X(4) + 14, Y(v[4]) + 4, name, { size: 13, fill: c, weight: 500 });
    });
    gens.forEach((g, i) => txt(s, X(i), 404, g, { size: 12, fill: MUT, anchor: "middle", mono: 1 }));
    H(d, "Mosaic 1–2 were judged at MP2 by a different test, so they are not on this chart. The judge saw only the picture, never the prompt.", 0, 440, 400, "note");
  })();

  // ---------- 4: what changed ----------
  (function () {
    const d = el("changes"); if (!d) return; const s = svg(d, 1440, 580), W = 340, GAP = 26;
    const cards = [
      ["Mosaic 4", "Colours first, then shapes", "It picks 8 colours for the sprite, then fills 64 patches with colour-free shapes. Colour is decided once, not 64 times.", "22% → 32%", "clear shapes"],
      ["Mosaic 5", "A big teacher, a small student", "A 5.3M-parameter teacher is too slow for a sheet. It drew examples for a 2.7M student that fits.", "60% → 69%", "named correctly"],
      ["Mosaic 6", "More teacher drawings", "200k → 1M drawings helped. 2M gave nothing more, so we stopped there.", "58% → 62%", "recognisable seeds"],
      ["Mosaic 7", "Size words", "We shrank training sprites and captioned them \"tiny\", so size words finally matter.", "1.3× → 4.1×", "giant ÷ tiny area"],
    ];
    cards.forEach((c, i) => {
      const x = i * (W + GAP); box(s, x, 0, W, 560);
      H(d, `<div class="k">${c[0]}</div><h3 style="margin-top:6px">${c[1]}</h3>`, x + 20, 18, W - 40, "cd");
      H(d, `<p>${c[2]}</p>`, x + 20, 330, W - 40, "cd");
      H(d, `<div class="m">${c[3]}<small>${c[4]}</small></div>`, x + 20, 480, W - 40, "cd");
      const g = E(s, "g", { transform: `translate(${x + 20},110)` });
      if (i === 0 && SP.potion) {             // palette strip -> colour-free shapes -> sprite
        const pal = [...new Set(SP.potion.g.flat())].slice(0, 8);
        pal.forEach((v, k) => E(g, "rect", { x: k * 17, y: 10, width: 15, height: 15, fill: SP.potion.pal[v], stroke: LINE }));
        txt(g, 0, 0, "8 colours", { size: 11.5, fill: MUT, mono: 1 });
        txt(g, 0, 62, "64 shapes", { size: 11.5, fill: MUT, mono: 1 });
        const shapes = [[1,1,0,1,1,0,0,0,0],[0,1,0,1,1,1,0,1,0],[1,1,1,0,0,0,1,1,1],[0,0,1,0,1,1,1,1,1],[1,0,1,0,1,0,1,0,1]];
        shapes.forEach((sh, k) => sh.forEach((b, j) => E(g, "rect", { x: k * 30 + (j % 3) * 8, y: 72 + Math.floor(j / 3) * 8, width: 8, height: 8, fill: b ? "#8a90a0" : "#eceaf0" })));
        arrow(s, `M${x + 175} 170 L${x + 205} 170`);
        sprite(g, SP.potion, 190, 0, 5, { patch: 1 });
      }
      if (i === 1) {
        box(g, 0, 20, 150, 150, { fill: "#f4f5f8" }); txt(g, 75, 92, "teacher", { size: 15, weight: 600, anchor: "middle" }); txt(g, 75, 112, "5.3M params", { size: 12, fill: MUT, anchor: "middle", mono: 1 });
        arrow(s, `M${x + 175} 205 L${x + 222} 205`); txt(g, 180, 82, "drawings", { size: 11.5, fill: MUT, mono: 1, anchor: "middle" });
        box(g, 210, 55, 90, 90, { fill: ACCBG, stroke: ACCL }); txt(g, 255, 98, "student", { size: 14, weight: 600, anchor: "middle", fill: ACC }); txt(g, 255, 116, "2.7M", { size: 12, fill: ACC, anchor: "middle", mono: 1 });
        txt(g, 255, 165, "fits in a sheet", { size: 11.5, fill: MUT, anchor: "middle", mono: 1 });
      }
      if (i === 2) {
        const bars = [["200k", 58, "#c5cad3"], ["1M", 62, ACC], ["2M", 62, "#c5cad3"]];
        bars.forEach((b, k) => { const h = (b[1] - 40) * 7; E(g, "rect", { x: k * 95, y: 180 - h, width: 60, height: h, fill: b[2] }); txt(g, k * 95 + 30, 200, b[0], { size: 13, anchor: "middle", mono: 1, fill: MUT }); });
        txt(g, 30, 180 - 18 * 7 - 8, "58%", { size: 12.5, anchor: "middle", weight: 600, fill: MUT }); txt(g, 125, 180 - 22 * 7 - 8, "62%", { size: 12.5, anchor: "middle", weight: 600, fill: ACC }); txt(g, 220, 180 - 22 * 7 - 8, "no clear gain", { size: 12.5, anchor: "middle", fill: MUT });
      }
      if (i === 3 && SP.tinyheart && SP.potion) {
        sprite(g, SP.tinyheart, 0, 20, 5.5); sprite(g, SP.potion, 150, 20, 5.5);
        txt(g, 66, 172, "\"a tiny heart\"", { size: 12, fill: MUT, anchor: "middle", mono: 1 }); txt(g, 216, 172, "\"a red potion\"", { size: 12, fill: MUT, anchor: "middle", mono: 1 });
      }
    });
  })();

  // ---------- 5: architecture ----------
  (function () {
    const d = el("arch"); if (!d || !SP.potion) return; const s = svg(d, 1440, 580);
    const col = (x, w, title, sub) => { txt(s, x, 14, title, { size: 15, weight: 600 }); txt(s, x, 32, sub, { size: 12, fill: MUT }); };
    // prompt
    col(0, 170, "Prompt", "you type");
    box(s, 0, 50, 170, 34, { fill: "#fff6d6" }); txt(s, 10, 72, "a red potion", { size: 14, mono: 1 });
    box(s, 0, 92, 170, 34); txt(s, 10, 114, "seed  5", { size: 14, mono: 1 });
    // words
    col(220, 150, "Words → vectors", "CLIP word table");
    ["red", "potion"].forEach((w, k) => { box(s, 220, 50 + k * 42, 70, 34); txt(s, 230, 72 + k * 42, w, { size: 13, mono: 1 });
      for (let j = 0; j < 12; j++) E(s, "rect", { x: 296 + j * 6, y: 56 + k * 42, width: 6, height: 22, fill: ["#d9e3fb", "#9db5ef", "#f2c4b9", "#e6806b", "#c5d3f6", ACC][(j * 7 + k * 3) % 6] }); });
    arrow(s, "M176 88 L214 88");
    // transformer
    col(420, 220, "4 transformer blocks", "attention + MLP, 2.7M weights");
    for (let k = 3; k >= 0; k--) { box(s, 420 + k * 10, 50 + k * 10, 200, 180, { fill: k ? "#f7f8fa" : "#fff" }); }
    box(s, 432, 64, 176, 70, { fill: ACCBG, stroke: ACCL }); txt(s, 442, 86, "Attention", { size: 14, weight: 600, fill: ACC }); txt(s, 442, 106, "each row looks at the words", { size: 11.5, fill: MUT }); txt(s, 442, 122, "and every earlier pick", { size: 11.5, fill: MUT });
    box(s, 432, 144, 176, 70); txt(s, 442, 166, "MLP", { size: 14, weight: 600 }); txt(s, 442, 186, "8 heads · 256 → 512 → 256", { size: 11.5, fill: MUT, mono: 1 });
    arrow(s, "M376 88 L414 88");
    // picks
    col(700, 300, "Pick, one at a time", "score + seeded noise → the max");
    const pal = [...new Set(SP.potion.g.flat())].slice(0, 8);
    lab(s, 700, 66, "8 colour picks");
    pal.forEach((v, k) => E(s, "rect", { x: 700 + k * 30, y: 76, width: 26, height: 26, fill: SP.potion.pal[v], stroke: LINE }));
    lab(s, 700, 136, "then 64 shape picks");
    const shapes = [[1,1,0,1,1,0,0,0,0],[0,1,0,1,1,1,0,1,0],[1,1,1,0,0,0,1,1,1],[0,0,1,0,1,1,1,1,1],[1,0,1,0,1,0,1,0,1],[1,1,1,1,0,1,1,1,1]];
    shapes.forEach((sh, k) => sh.forEach((b, j) => E(s, "rect", { x: 700 + k * 40 + (j % 3) * 10, y: 146 + Math.floor(j / 3) * 10, width: 10, height: 10, fill: b ? "#8a90a0" : "#eceaf0" })));
    txt(s, 945, 168, "… 1,024", { size: 12, fill: MUT, mono: 1 });
    arrow(s, "M640 140 L694 140");
    // feedback loop
    arrow(s, "M860 214 L860 270 L520 270 L520 240", { dash: "5 4", stroke: ACC });
    txt(s, 690, 290, "each pick becomes the next input row (72 times)", { size: 12.5, fill: ACC, anchor: "middle" });
    // sprite
    col(1100, 300, "Sprite", "24×24 pixels, 8×8 patches");
    arrow(s, "M1010 140 L1094 140");
    sprite(s, SP.potion, 1100, 50, 9.5, { patch: 1 });
    // bottom: formula per stage
    const steps = [[0, "Type a prompt and seed", "Prompt!B2, B3"], [220, "Look up each word", "=MATCH(word, Vocab, 0)"], [420, "Mix words and picks", "=MMULT(X, W_QKV)"], [700, "Score every option", "=MMULT(h, W_out)"], [940, "Add noise, take the max", "=MATCH(MAX(s+n), s+n, 0)"], [1180, "Colour the cells", "conditional formatting"]];
    steps.forEach(([x, a, f]) => { txt(s, x, 400, a, { size: 14.5, weight: 600 }); txt(s, x, 422, f, { size: 12, fill: ACC, mono: 1 }); });
    E(s, "line", { x1: 0, x2: 1440, y1: 370, y2: 370, stroke: LINE });
    H(d, "Every step is an ordinary formula in its own tab: 85 tabs, 18,097 formulas. The same model in Python gives the same pixels; we check that on every build.", 0, 470, 1100, "note", "font-size:16px");
  })();

  // ---------- 6: seed row labels ----------
  (function () {
    const h = el("seed-labels"); if (!h) return; const body = h.parentElement;
    for (let k = 0; k < 7; k++) H(body, `<b>Mosaic ${k + 1}</b>`, 0, 170 + 5 + 77 * k + 26, 100, "rowlab");
  })();
  // ---------- 9: replay labels ----------
  (function () {
    const h = el("replay-labels"); if (!h) return; const body = h.parentElement, sc = 1000 / 2066;
    H(body, "<b>Sprite so far</b>", 0, 170 + 150 * sc, 130, "rowlab"); H(body, "<b>Where it looked</b>", 0, 170 + (346 + 150) * sc, 130, "rowlab");
    [4, 16, 28, 40, 52, 64].forEach((k, i) => H(body, "step " + k, 150 + i * 346 * sc, 146, 336 * sc, "collab"));
  })();
  // ---------- 7: size row labels ----------
  (function () {
    const h = el("size-labels"); if (!h) return; const body = h.parentElement, sc = 660 / 646;
    const ys = [5, 82, 183, 260, 361, 438], names = ["heart", "", "treasure chest", "", "snake", ""];
    ys.forEach((y, k) => H(body, `${names[k] ? `<b>${names[k]}</b>` : ""}${k % 2 ? "Mosaic 7" : "Mosaic 3"}`, 0, 166 + (y + 22) * sc, 150, "rowlab"));
  })();

  // ---------- 8: speed ----------
  (function () {
    const d = el("speed"); if (!d) return; const s = svg(d, 1440, 580);
    lab(s, 0, 12, "MP2: one formula per multiply-add");
    for (let r = 0; r < 8; r++) for (let c = 0; c < 16; c++) { box(s, c * 22, 30 + r * 22, 20, 20, { fill: "#fdf2ef", stroke: "#efc1b8" }); }
    txt(s, 0, 230, "=SUMPRODUCT(row, column) in every cell", { size: 13, fill: RED, mono: 1 });
    txt(s, 0, 250, "493,532 formulas, 84 tabs", { size: 13, fill: MUT });
    lab(s, 460, 12, "Now: one array formula per block");
    box(s, 460, 30, 350, 174, { fill: ACCBG, stroke: ACCL }); txt(s, 635, 112, "=MMULT(X, W)", { size: 22, fill: ACC, mono: 1, anchor: "middle", weight: 500 }); txt(s, 635, 140, "spills into the whole block", { size: 13, fill: MUT, anchor: "middle" });
    txt(s, 460, 230, "18,097 formulas, 85 tabs", { size: 13, fill: MUT });
    arrow(s, "M370 117 L452 117");
    // timing bars
    lab(s, 900, 12, "Prompt change → sprite redrawn (Chrome, real sheet)");
    const B = [["MP2 (Mosaic 3), first edit", 378, "#c5cad3"], ["Now, first edit after opening", 32.3, ACCL], ["Now, later edits", 9.7, ACC]];
    B.forEach((b, k) => { const y = 40 + k * 64; txt(s, 900, y, b[0], { size: 13.5, fill: INK }); E(s, "rect", { x: 900, y: y + 10, width: Math.max(4, 520 * b[1] / 378), height: 24, fill: b[2] }); txt(s, 900 + Math.max(4, 520 * b[1] / 378) + 8, y + 28, (b[1] >= 100 ? Math.round(b[1]) : b[1]) + " s", { size: 14, weight: 600, fill: b[2] === "#c5cad3" ? MUT : ACC }); });
    E(s, "line", { x1: 0, x2: 1440, y1: 300, y2: 300, stroke: LINE });
    H(d, `<div class="colh" style="font-size:18px">What we learned</div><ul class="plain"><li><b>Profile first.</b> Chrome's profiler showed the time went to recalculating hundreds of thousands of tiny cells.</li><li><b>Fewer formulas isn't always faster.</b> A 12,012-formula build was slower (12–15 s) than the 17,576-formula one (~10 s), so we kept the bigger one.</li></ul>`, 0, 330, 1100);
  })();

  // ---------- 10: judge bars ----------
  (function () {
    const d = el("judge"); if (!d) return; const s = svg(d, 560, 580);
    const block = (y, title, sub, rows) => {
      txt(s, 0, y, title, { size: 16, weight: 600 }); txt(s, 0, y + 20, sub, { size: 12.5, fill: MUT });
      rows.forEach((r, k) => { const yy = y + 42 + k * 46; txt(s, 0, yy + 18, r[0], { size: 13.5, fill: MUT }); E(s, "rect", { x: 150, y: yy, width: 360, height: 28, fill: BG0 }); E(s, "rect", { x: 150, y: yy, width: 360 * r[1], height: 28, fill: r[2] }); txt(s, 150 + 360 * r[1] + 8, yy + 19, Math.round(r[1] * 100) + "%", { size: 15, weight: 600, fill: r[2] === "#c5cad3" ? MUT : ACC }); });
    };
    block(10, "Blind review: recognisable seeds", "five AI reviewers, all 744 bank prompts", [["MP2 (Mosaic 3)", 0.3642, "#c5cad3"], ["Mosaic 5", 0.6149, ACC]]);
    block(200, "Vision model names the sprite", "Qwen3-VL, never sees the prompt; 187 held-out prompts", [["MP2 (Mosaic 3)", 0.5388, "#c5cad3"], ["Mosaic 7", 0.6738, ACC]]);
    H(d, "Both judges are AI. Mosaic 6 and 7 beat Mosaic 5 in later blind rounds. A human naming test is next.", 0, 400, 520, "note", "font-size:14.5px");
  })();

  // ---------- 12: the loop ----------
  (function () {
    const d = el("loop"); if (!d) return; const s = svg(d, 500, 560);
    lab(s, 0, 12, "Every idea went around one loop");
    const st = ["Propose", "Train", "Judge: fixed prompts, all seeds", "Look at the pictures", "Keep or drop, log it"];
    st.forEach((t, k) => { const y = 30 + k * 62; box(s, 0, y, 420, 44, k === 3 ? { fill: ACCBG, stroke: ACCL } : {}); txt(s, 16, y + 28, t, { size: 15, weight: k === 3 ? 600 : 400, fill: k === 3 ? ACC : INK }); if (k < 4) arrow(s, `M210 ${y + 44} L210 ${y + 60}`); });
    arrow(s, "M420 330 L460 330 L460 52 L424 52", { dash: "5 4" });
    H(d, `68 logged design decisions; every run is in the experiment log.<br><span class="todo">Team: meetings and who owned what</span>`, 0, 360, 460, "note", "font-size:15px;line-height:1.6");
  })();
})();
