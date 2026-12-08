// SpriteSheet MP3 deck: sheet chrome (same as MP2) + hand-placed SVG diagrams. Numbers are typed from
// artifacts/metrics (cited in script.md); sprite figures come from the generation bank (scripts/deck_mp3_figs.py).
(function () {
  const NS = "http://www.w3.org/2000/svg", SP = window.SP || {};
  const ACC = "#2d56ce", ACCBG = "#edf2fd", ACCL = "#b9c9f3", INK = "#1d2126", MUT = "#687083", FAINT = "#9aa1ae", LINE = "#e3e6eb", BG0 = "#f1f3f6", GREEN = "#3f8f3a", RED = "#c8412c", GREY = "#c5cad3", HUM = "#fff3bf", HUML = "#e9d58a", OKBG = "#f0f8ef", OKL = "#b5d6b2";
  const colName = (i) => { let s = ""; i += 1; while (i > 0) { const m = (i - 1) % 26; s = String.fromCharCode(65 + m) + s; i = Math.floor((i - 1) / 26); } return s; };
  function svg(parent, w, h) { const s = document.createElementNS(NS, "svg"); s.setAttribute("width", w); s.setAttribute("height", h); s.style.position = "absolute"; s.style.left = 0; s.style.top = 0; s.style.overflow = "visible"; parent.appendChild(s); return s; }
  function E(p, tag, a = {}, text) { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); if (text !== undefined) e.textContent = text; p.appendChild(e); return e; }
  function H(p, html, x, y, w, cls = "", style = "") { const d = document.createElement("div"); d.className = "abs " + cls; d.style.cssText = `left:${x}px;top:${y}px;${w ? `width:${w}px;` : ""}${style}`; d.innerHTML = html; p.appendChild(d); return d; }
  function box(p, x, y, w, h, o = {}) { return E(p, "rect", { x, y, width: w, height: h, fill: o.fill || "#fff", stroke: o.stroke || LINE, "stroke-width": o.sw || 1, "stroke-dasharray": o.dash || "" }); }
  function txt(p, x, y, s, o = {}) { return E(p, "text", { x, y, "font-size": o.size || 13, fill: o.fill || INK, "font-weight": o.weight || 400, "text-anchor": o.anchor || "start", class: o.mono ? "m" : "" }, s); }
  function arrow(s, d, o = {}) { if (!s._ah) { const df = E(s, "defs"), id = "ah" + Math.random().toString(36).slice(2); const m = E(df, "marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }); E(m, "path", { d: "M0,1 L9,5 L0,9 z", fill: "#7d8594" }); s._ah = `url(#${id})`; } return E(s, "path", { d, fill: "none", stroke: o.stroke || "#7d8594", "stroke-width": o.sw || 1.4, "marker-end": s._ah, "stroke-dasharray": o.dash || "" }); }
  function sprite(p, sp, x, y, cell, o = {}) {
    const g = sp.g, n = g.length, G = E(p, "g", { transform: `translate(${x},${y})`, "shape-rendering": "crispEdges" });
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) E(G, "rect", { x: c * cell, y: r * cell, width: cell + .3, height: cell + .3, fill: sp.pal[g[r][c]] });
    if (o.patch) { let d = ""; for (let i = 0; i <= n; i += 3) d += `M${i * cell} 0V${n * cell}M0 ${i * cell}H${n * cell}`; E(G, "path", { d, stroke: "rgba(255,255,255,.85)", "stroke-width": 1.2, fill: "none" }); }
    E(G, "rect", { width: n * cell, height: n * cell, fill: "none", stroke: LINE });
    return G;
  }
  const lab = (s, x, y, t, c) => txt(s, x, y, t.toUpperCase(), { size: 11.5, fill: c || FAINT, mono: 1 });
  const el = (id) => document.getElementById(id);
  // a titled box: o.kind = "same" | "new" | "human" | "agent" | "check"
  function card(d, s, x, y, w, h, title, body, o = {}) {
    const st = { same: [ "#fff", LINE ], new: [ACCBG, ACCL], human: [HUM, HUML], agent: [ACCBG, ACCL], check: [OKBG, OKL] }[o.kind || "same"];
    box(s, x, y, w, h, { fill: st[0], stroke: st[1], dash: o.dash });
    H(d, `<div class="cdt">${o.k ? `<span class="k">${o.k}</span>` : ""}<b>${title}</b><span>${body}</span></div>`, x + 14, y + 12, w - 28);
  }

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
    tb.innerHTML += `<span class="pg">${k + 1} / ${slides.length}</span>`;
    const corner = document.createElement("div"); corner.className = "corner";
    sl.prepend(sh, fb, ch, rh, corner); sl.appendChild(tb);
  });

  // ---------- 2: progress grid labels ----------
  (function () {
    const h = el("prog"); if (!h) return; const body = h.parentElement, sc = 676 / 852, P = 108 * sc, T = 140;
    const prompts = ["anchor", "jellyfish", "wagon wheel", "lamp", "torch", "beetle", "ice cube", "crystal"];
    prompts.forEach((p, c) => H(body, p, 160 + c * P - 6, T - 22, 88, "collab", "font-size:12px;color:var(--ink)"));
    const sub = ["MP2", "MP2", "MP2 demo", "MP3", "MP3", "MP3", "MP3 · in the sheet"];
    sub.forEach((t, r) => H(body, `<b>Mosaic ${r + 1}</b>${t}`, 0, T + r * P + 20, 146, "rowlab"));
    H(body, "", 0, T + 3 * P - 5, 836, "", "height:0;border-top:1.5px dashed #b8bec9");
    H(body, "", 156, T + 6 * P - 4, 684, "", `height:${96 * sc + 8}px;border:2px solid ${ACC}`);
  })();

  // ---------- 3: generations ----------
  (function () {
    const d = el("gens"); if (!d) return; const s = svg(d, 1440, 600), W = 194, G = 13, CH = 404;
    const C = [
      ["MP2", "One-pass decoder", "Draws all 32×32 pixels at once from the prompt.", "0.74M weights", ""],
      ["MP2", "Diffusion", "Starts from blank pixels and fills them in over a few steps.", "0.68M weights", ""],
      ["MP2 demo", "Patch transformer", "Picks 64 coloured 3×3 patches, one after another.", "0.81M weights", ""],
      ["MP3", "Colours, then shapes", "Picks 4 colours first, then 64 colour-free shapes that can take any colour.", "0.82M weights", "4 Large: 5.3M, the teacher"],
      ["MP3", "Distillation", "Teacher → student: the 5.3M teacher drew 200k sprites for a 2.7M student to learn from.", "2.7M weights", "5 Mini 0.8M · 5 Small 1.6M"],
      ["MP3", "Scaling teacher drawings", "1M drawings instead of 200k. 2M (Mosaic 6.1) added nothing.", "2.7M weights", "6 Small · 6.1"],
      ["MP3 · in the sheet", "Size adjectives", "Fine-tuned on shrunk sprites captioned tiny, small or little.", "2.7M weights", "7 Preview: shorter fine-tune"],
    ];
    const NAME = [null, null, 54, 60, 69, 69, 67], CLEAR = [null, null, 22, 32, 42, 47, 46];
    C.forEach((c, i) => {
      const x = i * (W + G), last = i === 6;
      box(s, x, 0, W, CH, last ? { stroke: ACC, sw: 2 } : {});
      H(d, `<span class="k">Mosaic ${i + 1}</span>`, x + 14, 12, 100, "cd");
      H(d, `<span class="chip${i >= 3 ? " acc" : ""}" style="font-size:10.5px;padding:2px 6px">${c[0]}</span>`, x + 14, 34, W - 28);
      H(d, `<img class="pix" src="img/gen_${i + 1}.png" style="width:96px;height:96px">`, x + (W - 96) / 2, 66, 96);
      H(d, `<h3>${c[1]}</h3><p style="margin-top:6px;font-size:14px">${c[2]}</p>`, x + 14, 176, W - 28, "cd");
      H(d, `<span class="mono" style="font-size:12.5px;color:var(--ink)">${c[3]}</span>${c[4] ? `<br><span style="font-size:12px;color:var(--faint)">Variants: ${c[4]}</span>` : ""}`, x + 14, 300, W - 28, "", "line-height:1.45");
      [[NAME, 0, 66], [CLEAR, 1, 42]].forEach(([v, k, real]) => {
        const y = 452 + k * 62, tw = W - 28, x0 = x + 14;
        if (v[i] == null) { txt(s, x0, y + 15, "n/a", { size: 12, fill: FAINT }); return; }
        E(s, "rect", { x: x0, y, width: tw, height: 20, fill: BG0 });
        E(s, "rect", { x: x0, y, width: tw * v[i] / 100, height: 20, fill: last ? ACC : (i === 2 ? GREY : ACCL) });
        E(s, "line", { x1: x0 + tw * real / 100, x2: x0 + tw * real / 100, y1: y - 4, y2: y + 24, stroke: INK, "stroke-width": 1.5, "stroke-dasharray": "3 2" });
        txt(s, x0 + tw * v[i] / 100 - 6, y + 15, v[i] + "%", { size: 12.5, weight: 600, fill: last || i > 2 ? "#fff" : INK, anchor: "end" });
      });
    });
    lab(s, 0, 440, "Vision model names it");
    lab(s, 0, 502, "Clear shape, not a blob");
    H(d, `<span style="display:inline-block;width:14px;border-top:1.5px dashed ${INK};vertical-align:4px;margin-right:6px"></span>real training sprites on the same test (66% · 42%). Judge: Qwen3-VL-8B, 187 fixed prompts, seeds 1–4, picture only. Mosaic 1–2 were judged at MP2 with a different test.`, 0, 554, 1440, "note");
  })();

  // ---------- 4: training ----------
  (function () {
    const d = el("train"); if (!d) return; const s = svg(d, 1440, 600);
    card(d, s, 0, 0, 250, 116, "Real sprites", "PixelGPT: 216k captioned 24×24 sprites. Same dataset as MP2.", { k: "data" });
    card(d, s, 310, 0, 270, 116, "Teacher · Mosaic 4 Large", "5.3M weights, 6 layers. Draws well, but too big for a sheet.", { k: "trained on real sprites" });
    card(d, s, 640, 0, 250, 116, "Teacher drawings", "One sprite per training caption. 200k, then 1M, then 2M.", { k: "data it made", kind: "new" });
    card(d, s, 640, 176, 250, 116, "Student · Mosaic 5–7", "2.7M weights, 4 layers. Each batch: ¾ teacher drawings, ¼ real sprites.", { k: "goes in the sheet", kind: "new" });
    card(d, s, 310, 176, 270, 116, "Size adjectives (Mosaic 7)", "10% of the real sprites shrunk 2× and captioned tiny, small or little.", { k: "augmentation", kind: "new" });
    arrow(s, "M250 58 L304 58"); arrow(s, "M580 58 L634 58"); arrow(s, "M765 116 L765 170"); arrow(s, "M125 116 L125 234 L304 234"); arrow(s, "M580 234 L634 234");
    // more data chart
    const X0 = 980; lab(s, X0, 10, "Recognisable seeds, blind review");
    const grp = [["200k → 1M drawings", 57.8, 62.1, "+4.3 points [3.1, 5.5]", ACC], ["1M → 2M drawings", 64.3, 65.1, "+0.9 points [−0.5, 2.2]: no clear gain", MUT]];
    grp.forEach((g, k) => {
      const y = 34 + k * 128; txt(s, X0, y + 14, g[0], { size: 15, weight: 600 });
      [[g[1], GREY, "before"], [g[2], k ? ACCL : ACC, "after"]].forEach(([v, c, n], j) => { const yy = y + 26 + j * 30; E(s, "rect", { x: X0 + 60, y: yy, width: 340 * v / 100, height: 22, fill: c }); txt(s, X0, yy + 16, n, { size: 12, fill: MUT, mono: 1 }); txt(s, X0 + 66 + 340 * v / 100, yy + 16, v.toFixed(1) + "%", { size: 13, weight: 600, fill: INK }); });
      txt(s, X0, y + 106, g[3], { size: 13, fill: g[4], weight: 500 });
    });
    H(d, "744 prompts × 8 seeds. Each pair was graded in its own round, so compare within a pair.", X0, 284, 450, "note");
    // scale words
    const sc = 250 / 576, P = 120 * sc;
    [["plain", "1×"], ["tiny", "0.34×"], ["small", "0.30×"], ["little", "0.32×"], ["giant", "1.18×"]].forEach(([w, r], k) => H(d, `<b>${w}</b>${r} area`, 0, 342 + k * P + 6, 86, "rowlab", "font-size:11.5px"));
    H(d, `<div class="colh" style="font-size:18px">Size adjectives: what the area ratios mean</div><ul class="plain"><li>All three trained words shrink the sprite to about a third of its area (20 objects × 8 seeds).</li><li>A tiny sprite is 12×12 pixels: an apple still reads, a sword doesn't.</li><li>"Giant" was never trained, and a normal sprite already fills the frame, so it barely changes.</li></ul>`, 440, 342, 460);
    H(d, `<div class="colh" style="font-size:18px">Tried, didn't help</div><ul class="plain"><li>A wider student (1.6M vs 2.7M): same blind score, within 1.2 points.</li><li>Longer training on the same drawings: validation loss flat.</li><li>An early-stopped teacher: not clearly better.</li></ul>`, X0, 342, 460);
  })();

  // ---------- 5: how it draws (diff) ----------
  (function () {
    const d = el("arch"); if (!d || !SP.potion) return; const s = svg(d, 1440, 600);
    const tag = (x, y, isNew) => H(d, `<span class="chip${isNew ? " acc" : ""}" style="font-size:10.5px;padding:1px 6px">${isNew ? "changed" : "same as MP2"}</span>`, x, y, 120);
    const col = (x, title, sub, isNew) => { txt(s, x, 14, title, { size: 15, weight: 600 }); txt(s, x, 32, sub, { size: 12, fill: MUT }); tag(x, 40, isNew); };
    col(0, "Prompt + seed", "you type", 0);
    box(s, 0, 70, 170, 34, { fill: "#fff6d6" }); txt(s, 10, 92, "a red potion", { size: 14, mono: 1 });
    box(s, 0, 112, 170, 34); txt(s, 10, 134, "seed  5", { size: 14, mono: 1 });
    col(220, "Words → vectors", "CLIP word table", 0);
    ["red", "potion"].forEach((w, k) => { box(s, 220, 70 + k * 42, 70, 34); txt(s, 230, 92 + k * 42, w, { size: 13, mono: 1 });
      for (let j = 0; j < 12; j++) E(s, "rect", { x: 296 + j * 6, y: 76 + k * 42, width: 6, height: 22, fill: ["#d9e3fb", "#9db5ef", "#f2c4b9", "#e6806b", "#c5d3f6", ACC][(j * 7 + k * 3) % 6] }); });
    arrow(s, "M176 108 L214 108");
    col(420, "4 transformer blocks", "attention + MLP", 1);
    for (let k = 3; k >= 0; k--) box(s, 420 + k * 8, 70 + k * 8, 210, 150, { fill: k ? "#f7f8fa" : ACCBG, stroke: k ? LINE : ACCL });
    txt(s, 434, 96, "256 wide · 8 heads", { size: 14, weight: 600, fill: ACC }); txt(s, 434, 116, "2.7M weights", { size: 13, fill: ACC, mono: 1 });
    txt(s, 434, 150, "MP2: 128 wide · 4 heads", { size: 12, fill: MUT }); txt(s, 434, 168, "0.81M weights", { size: 12, fill: MUT, mono: 1 });
    arrow(s, "M376 108 L414 108");
    col(700, "Pick, one at a time", "score + seeded noise → take the max", 1);
    const bgv = SP.potion.g[0][0], cols = [...new Set(SP.potion.g.flat())].filter((v) => v !== bgv).slice(0, 4);
    box(s, 700, 70, 330, 150, { fill: ACCBG, stroke: ACCL });
    lab(s, 714, 92, "4 colour slots, of 48 colours", ACC);
    cols.forEach((v, k) => E(s, "rect", { x: 714 + k * 30, y: 100, width: 26, height: 26, fill: SP.potion.pal[v], stroke: LINE }));
    lab(s, 714, 152, "then 64 shape picks, of 1,024", ACC);
    const shapes = [[1,1,0,1,1,0,0,0,0],[0,1,0,1,1,1,0,1,0],[1,1,1,0,0,0,1,1,1],[0,0,1,0,1,1,1,1,1],[1,0,1,0,1,0,1,0,1],[1,1,1,1,0,1,1,1,1]];
    shapes.forEach((sh, k) => sh.forEach((b, j) => E(s, "rect", { x: 714 + k * 40 + (j % 3) * 10, y: 162 + Math.floor(j / 3) * 10, width: 10, height: 10, fill: b ? "#8a90a0" : "#fff" })));
    txt(s, 714, 244, "MP2: 64 picks of coloured patches", { size: 12, fill: MUT });
    arrow(s, "M640 145 L694 145");
    arrow(s, "M865 252 L865 286 L525 286 L525 232", { dash: "5 4", stroke: ACC });
    txt(s, 695, 306, "each pick becomes the next input (68 picks)", { size: 12.5, fill: ACC, anchor: "middle" });
    col(1100, "Sprite", "24×24 pixels, 8×8 patches", 0);
    arrow(s, "M1036 145 L1094 145");
    sprite(s, SP.potion, 1100, 70, 9.5, { patch: 1 });
    H(d, `<table class="t" style="width:1440px"><tr><th style="width:18%"></th><th style="width:37%">MP2 · Mosaic 3</th><th>MP3 · Mosaic 7</th></tr>
      <tr><td><b>What it picks</b></td><td>64 coloured 3×3 patches</td><td class="chg">4 colours, then 64 colour-free 3×3 shapes</td></tr>
      <tr><td><b>Model size</b></td><td>128 wide, 4 heads, 0.81M weights</td><td class="chg">256 wide, 8 heads, 2.7M weights</td></tr>
      <tr><td><b>Guidance</b></td><td>helper model at weight 0.75</td><td class="chg">same helper, weight 0.3</td></tr>
      <tr><td><b>Formulas</b></td><td>one per multiply-add: 493,532</td><td class="chg">one per row: 18,097 (slide 6)</td></tr>
      <tr><td><b>Unchanged</b></td><td colspan="2">CLIP word table · 4 blocks · seeded noise, then the max · 24×24 output · the sheet matches Python pixel for pixel</td></tr></table>`, 0, 340, 1440);
  })();

  // ---------- 6: compiler & speed ----------
  (function () {
    const d = el("speed"); if (!d) return; const s = svg(d, 1440, 600), SC = 560 / 493532;
    lab(s, 0, 10, "Formulas in the workbook, step by step");
    const R = [["MP2 build: one formula per multiply-add", 493532, GREY, ""], ["One formula per row (MMULT), with a 2× wider model", 41626, ACCL, ""], ["Whole-row word lookups (one-hot MMULT)", 17576, ACC, ""], ["+ Tour and Studio tabs: the sheet we ship", 18097, ACC, ""], ["Tried: one formula per attention row", 12012, "none", "fewer formulas, but slower (12–15 s vs ~10 s), so it stays off"]];
    R.forEach((r, k) => {
      const y = 28 + k * 62; txt(s, 0, y + 12, r[0], { size: 14, weight: k === 3 ? 600 : 400, fill: k === 4 ? MUT : INK });
      E(s, "rect", { x: 0, y: y + 20, width: Math.max(3, SC * r[1]), height: 22, fill: r[2] === "none" ? "#fff" : r[2], stroke: r[2] === "none" ? RED : "none", "stroke-dasharray": "4 3" });
      txt(s, Math.max(3, SC * r[1]) + 8, y + 36, r[1].toLocaleString("en-US") + (r[3] ? "  ·  " + r[3] : ""), { size: 13.5, weight: 600, fill: k === 4 ? RED : (k ? ACC : MUT) });
    });
    const X0 = 900; lab(s, X0, 10, "Prompt change → sprite redrawn (Chrome, real sheet)");
    const B = [["MP2, first edit after opening", 378, GREY], ["Now, first edit after opening", 32.3, ACCL], ["Now, later edits", 9.7, ACC]];
    B.forEach((b, k) => { const y = 28 + k * 62; txt(s, X0, y + 12, b[0], { size: 14 }); E(s, "rect", { x: X0, y: y + 20, width: Math.max(4, 470 * b[1] / 378), height: 22, fill: b[2] }); txt(s, X0 + Math.max(4, 470 * b[1] / 378) + 8, y + 36, (b[1] >= 100 ? Math.round(b[1]) : b[1]) + " s", { size: 14, weight: 600, fill: k ? ACC : MUT }); });
    H(d, "MP2 later edits: not measured (Chrome lost its connection mid-test). One timed run per row.", X0, 216, 520, "note");
    E(s, "line", { x1: 0, x2: 1440, y1: 340, y2: 340, stroke: LINE });
    const L = [["Profile before optimising", "Chrome's profiler showed the time went into hundreds of thousands of one-cell sums."], ["Array formulas can be silently wrong", "Sheets once returned one value where we expected a whole row, with no error. Every build is now read back from real Sheets and checked pixel for pixel."], ["We corrected our MP2 number", "MP2 said 2–3 minutes, measured by polling the API. Timed in Chrome the way a person sees it: 378 s for the first edit."]];
    L.forEach((l, k) => H(d, `<b>${l[0]}</b>${l[1]}`, k * 486, 366, 462, "step", "font-size:15px;line-height:1.45"));
    // what one formula looks like, before and after
    lab(s, 0, 520, "MP2: one formula per multiply-add");
    for (let r = 0; r < 3; r++) for (let c = 0; c < 14; c++) box(s, c * 20, 532 + r * 20, 18, 18, { fill: "#fdf2ef", stroke: "#efc1b8" });
    txt(s, 300, 566, "=SUMPRODUCT(row, column)  in every cell", { size: 14, fill: RED, mono: 1 });
    arrow(s, "M700 562 L760 562");
    lab(s, 780, 520, "Now: one formula per row");
    box(s, 780, 532, 280, 58, { fill: ACCBG, stroke: ACCL }); txt(s, 920, 568, "=MMULT(X, W)", { size: 19, fill: ACC, mono: 1, anchor: "middle", weight: 500 });
    txt(s, 1080, 556, "spills across the whole row;", { size: 14, fill: MUT }); txt(s, 1080, 576, "real Sheets matched Python 8/8", { size: 14, fill: MUT });
  })();

  // ---------- 7: seed labels ----------
  (function () {
    const h = el("seeds"); if (!h) return; const body = h.parentElement, sc = 430 / 824, P = 108 * sc;
    for (let k = 0; k < 7; k++) H(body, `<b>Mosaic ${k + 1}</b>`, 0, 156 + k * P + 16, 90, "rowlab");
    ["frog", "maple leaf", "anvil"].forEach((p, i) => H(body, `<b style="font:600 16px var(--sans);color:var(--ink)">${p}</b> · seeds 1–8`, 100 + i * 455, 128, 430, "collab", "text-align:left"));
    const N = [["Mosaic 1–2", "about the same blob on every seed"], ["Mosaic 3", "right colours, but the shape drifts"], ["Mosaic 4", "real shapes, some broken"], ["Mosaic 5–7", "the object on all 8 seeds; seeds change pose and colour"]];
    N.forEach((n, i) => H(body, `<b>${n[0]}</b>${n[1]}`, 100 + i * 340, 572, 320, "step", "height:72px"));
  })();

  // ---------- 8: judging ----------
  (function () {
    const d = el("judge"); if (!d) return; const s = svg(d, 1440, 600);
    const lane = (y, title, steps, res) => {
      txt(s, 0, y + 14, title, { size: 17, weight: 600 });
      let x = 0; steps.forEach((st, k) => { const w = st[2]; card(d, s, x, y + 30, w, 86, st[0], st[1], { kind: st[3] || "same" }); if (k < steps.length - 1) arrow(s, `M${x + w + 4} ${y + 73} L${x + w + 30} ${y + 73}`); x += w + 34; });
      arrow(s, `M${x - 30} ${y + 73} L${x - 4} ${y + 73}`);
      H(d, `<div class="ft" style="font-size:34px"><span class="was" style="font-size:20px">${res[0]}</span><span class="arr">→</span><span class="now">${res[1]}</span></div><p style="font:400 13.5px/1.35 var(--sans);color:var(--muted);margin-top:6px">${res[2]}</p>`, x, y + 40, 1440 - x);
    };
    lane(0, "1 · Blind review of the bank, every seed", [["17,856 sprites", "744 prompts × 8 seeds × 3 models", 220], ["Names hidden", "each row's models shuffled into blocks A, B, C", 250], ["5 AI graders, one rubric", "\"How many of the 8 would a stranger name as the object?\"", 300, "agent"], ["Unblind", "a key maps A, B, C back to models", 200]], ["36%", "61%", "of seeds recognisable: MP2 model → Mosaic 5"]);
    // example row
    const F = { A: ["Mosaic 3 (MP2)", 2], B: ["Mosaic 5", 7], C: ["Mosaic 5 Small", 8] };
    H(d, `<b style="font:600 14px var(--sans)">Example row</b><br><span class="mono" style="font-size:13px">"porcelain doll"</span>`, 0, 140, 200, "", "line-height:1.5");
    ["A", "B", "C"].forEach((L, k) => {
      const x = 210 + k * 410;
      H(d, `<img class="pix" src="img/blind_${L}.png" style="width:384px;display:block">`, x + 22, 138, 384);
      H(d, `<b style="font:600 15px var(--mono)">${L}</b>`, x, 148, 20);
      H(d, `grader: <b>${F[L][1]}/8</b> &nbsp;→&nbsp; unblinded: ${F[L][0]}`, x + 22, 190, 384, "", "font:400 13.5px var(--sans);color:var(--muted)");
    });
    H(d, "A sixth grader re-graded 10 sheets: counts agree (r = 0.92) and the gaps between models are the same.", 0, 222, 1000, "note");
    lane(300, "2 · Vision-model test, run on every model", [["187 fixed prompts", "the same prompts and seeds for every model", 220], ["Only the picture", "the judge never sees the prompt", 250], ["Qwen3-VL-8B, on our laptop", "\"Which of these 5 is it?\" and \"clear shape or blob?\"", 300, "agent"], ["Compare to real", "real training sprites: 66% named, 42% clear", 200]], ["54%", "67%", "named correctly: MP2 model → Mosaic 7"]);
    H(d, `<img class="pix" src="img/vlm_example.png" style="width:64px;display:block;border:1px solid ${LINE}">`, 254 + 160, 432, 64);
    H(d, `the judge sees this sprite and five choices, e.g.<br><span class="mono" style="color:var(--ink)">key · sword · torch · bone · wand</span>`, 254, 444, 150, "", "font:400 12.5px/1.4 var(--sans);color:var(--muted);width:150px");
    H(d, "Both judges are AI. A human naming test is written (docs/11) but not run yet.", 0, 540, 1000, "note");
  })();

  // ---------- 9: range labels ----------
  (function () {
    const h = el("range"); if (!h) return; const body = h.parentElement, sc = 800 / 936, CP = 120 * sc, RP = 132 * sc;
    const P = ["coral", "bell", "pan", "book cover", "galaxy", "hemp rope", "broom", "geode", "monk", "pine cone", "tree root", "pear", "flask", "woven basket", "bread loaf", "owl", "fox", "duck", "wizard", "tent", "boulder", "wax seal", "bear cub", "house"];
    P.forEach((p, i) => { const r = Math.floor(i / 8), c = i % 8; H(body, p, c * CP - 6, 140 + r * RP + 96 * sc + 4, 96 * sc + 12, "collab", "font-size:11.5px"); });
  })();

  // ---------- 10: studio labels ----------
  (function () {
    const h = el("studio"); if (!h) return; const body = h.parentElement, sc = 640 / 2066;
    [4, 16, 28, 40, 52, 64].forEach((k, i) => H(body, "step " + k, 800 + i * 346 * sc, 148, 336 * sc, "collab", "font-size:11.5px"));
    H(body, "<b>Sprite so far</b>", 650, 170 + 150 * sc - 10, 140, "rowlab", "font-size:12px");
    H(body, "<b>Where it looked</b>attention", 650, 170 + 496 * sc - 16, 140, "rowlab", "font-size:12px");
    H(body, `<div class="colh" style="font-size:18px">What the panels show</div><ul class="plain"><li><b>Certainty chart:</b> how sure it was at each of the 64 picks</li><li><b>Top 5 shapes</b> it weighed for the chosen patch, with probabilities</li><li><b>Words:</b> how much it listened to each prompt word, per layer</li><li><b>Heat map:</b> where it looked in the picture so far</li><li><b>Filmstrip:</b> the sprite after 8, 16, … 64 picks</li></ul>`, 800, 470, 640);
    H(body, "The Studio panels in the sheet, patch 28 selected", 0, 600, 640, "note");
  })();

  // ---------- 11: critiques ----------
  (function () {
    const d = el("crit"); if (!d) return;
    const R = [
      ["Best of 8 seeds hides typical quality", 8, "Graded all 8 seeds, blind. Fixed test prompts for every model.", `<img class="pix" src="img/crit_seeds.png" style="height:56px;vertical-align:middle;margin-right:14px"><b>36% → 61%</b> of seeds recognisable`],
      ["2–3 minutes per prompt is too slow", 8, "Profiled in Chrome, then one formula per row.", "<b>378 s → 32 s</b> first redraw; about 10 s after"],
      ["A newcomer needs a path through 84 tabs", 6, "A Tour tab, then Studio panels under the sprite.", `<img src="img/studio_film.jpg" style="height:46px;vertical-align:middle;margin-right:14px;border:1px solid var(--line)">Learner test written, <b>not run yet</b>`],
      ["CLIP is trained on photos, not pixel art", 3, "Added a vision-model judge that never sees the prompt.", "<b>They were right:</b> CLIP ranked our MP2 model above real sprites"],
      ["Show what the guidance model adds", 2, "Ran the same model with and without it.", "<b>Nothing measurable</b> after distillation: 69% vs 69% named"],
      ["\"Unseen\" prompts may copy training sprites", 2, "Searched the training set for near-copies.", "<b>0.7%</b> of sprites within 5% of a training sprite"],
      ["Compare speed in Excel and other apps", 1, `<span class="tag no">rejected</span>Google Sheets is the product.`, "We spent that time making Sheets faster"],
    ];
    H(d, `<table class="t" style="width:1440px"><tr><th style="width:27%">They said</th><th style="width:4%">#</th><th style="width:30%">What we did</th><th>Result</th></tr>${R.map((r) => `<tr><td>${r[0]}</td><td class="mono">${r[1]}</td><td>${r[2]}</td><td>${r[3]}</td></tr>`).join("")}</table>`, 0, 0, 1440);
    H(d, "# = how many of the 11 critiques raised it. Also asked, not done yet: a human blind naming test.", 0, 400, 1440, "note");
  })();

  // ---------- 12: how we worked ----------
  (function () {
    const d = el("work"); if (!d) return; const s = svg(d, 1440, 600), W = 262, G = 32;
    const B = [["Set the goal and the rules", "GOAL.md and CLAUDE.md: never invent a number, look at every picture", "human", "Team"], ["Run the experiment", "Claude Code trains on the laptop GPU, one job at a time, and logs every run", "agent", "Claude Code"], ["Judge it blind", "a local vision model and Claude reviewer agents grade every seed", "agent", "AI graders"], ["Verify", "sheet = Python pixel for pixel; formula lint; numbers only from metric files", "check", "Scripts"], ["Look at the pictures", "keep it or drop it, then log the decision", "human", "Team"]];
    B.forEach((b, k) => { const x = k * (W + G); card(d, s, x, 0, W, 120, b[0], b[1], { kind: b[2], k: b[3] }); if (k < 4) arrow(s, `M${x + W + 4} 60 L${x + W + G - 4} 60`); });
    arrow(s, `M${4 * (W + G) + W / 2} 120 L${4 * (W + G) + W / 2} 150 L${(W + G) + W / 2} 150 L${(W + G) + W / 2} 124`, { dash: "5 4" });
    txt(s, 2.5 * (W + G) + W / 2 - 130, 170, "next idea: 68 logged design decisions this project", { size: 12.5, fill: MUT, anchor: "middle" });
    H(d, `<div class="colh">Team</div><ul class="plain"><li><span class="todo">Meetings: how often, and what kind</span></li><li>Task board in Notion, read by people and by agents</li><li><span class="todo">Who owned what (Brian: models and compiler; …)</span></li></ul>`, 0, 220, 440);
    H(d, `<div class="colh">What worked</div><ul class="plain"><li>Agents ran experiments day and night from a written goal, handing off through a progress file.</li><li>AI graders made a 17,856-sprite blind review possible.</li><li>Hard rules: no number on a slide without a metrics file behind it.</li></ul>`, 500, 220, 440);
    H(d, `<div class="colh">What didn't</div><ul class="plain"><li>Confident wrong claims: MP2's "2–3 min" came from the wrong measurement.</li><li>Size control was called done before anyone measured it. A later check caught it.</li><li>Two GPU jobs at once crashed the laptop twice, so now there is one queue.</li></ul>`, 1000, 220, 440);
  })();

  // ---------- 13: lessons + SE 490 ----------
  (function () {
    const d = el("next"); if (!d) return; const s = svg(d, 1440, 640);
    const L = [["Data was the ceiling, not model size", "More teacher drawings: +4 points. A wider student: no gain."], ["Measure the real product", "The API said 2–3 min; Chrome said 378 s. Fewer formulas ran slower."], ["Trust the eye test over one score", "CLIP preferred our MP2 model to real sprites."], ["Grade every seed, blind", "Best-of-8 hid that only 36% of seeds were recognisable."], ["Next time: test with people earlier", "Our judges are AI; the human naming and learner tests should come first, not last."]];
    H(d, `<div class="colh">Lessons</div>`, 0, 0, 620);
    L.forEach((l, k) => H(d, `<div style="display:flex;gap:16px"><div style="font:600 28px var(--sans);color:var(--acc);width:24px">${k + 1}</div><div><b style="font:600 19px var(--sans)">${l[0]}</b><div style="font:400 16px/1.4 var(--sans);color:var(--muted);margin-top:4px">${l[1]}</div></div></div>`, 0, 56 + k * 92, 620));
    H(d, `<div class="colh">SE 490: Pixcell for any small model</div>`, 720, 0, 720);
    card(d, s, 720, 60, 200, 96, "A small model", "trained in PyTorch: an image, text or tabular model");
    card(d, s, 960, 60, 200, 96, "Pixcell", "our compiler, checked pixel for pixel", { kind: "new" });
    card(d, s, 1200, 60, 240, 96, "A live spreadsheet", "every weight is a cell, every step a formula, Studio explains it", { kind: "check" });
    arrow(s, "M920 108 L954 108"); arrow(s, "M1160 108 L1194 108");
    H(d, `<ul class="plain" style="margin-top:4px"><li><b>Why a spreadsheet:</b> anyone can open it, nothing to install, and every number can be read and changed.</li><li><b>Who it's for:</b> people learning how neural networks work, and the people teaching them.</li><li><b>Plan:</b> compile more than sprites; turn Studio into a lesson; run the learner test with students who haven't taken ML.</li><li><b>SpriteSheet stays</b> the flagship demo.</li></ul>`, 720, 184, 720);
    H(d, "Thank you.", 0, 560, 1440, "", "font:600 36px var(--sans);letter-spacing:-0.02em;text-align:right");
  })();
})();
