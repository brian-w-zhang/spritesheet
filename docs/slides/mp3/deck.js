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
    const h = el("range"); if (!h) return; const body = h.parentElement, sc = 855 / 1400, BX = 240 * sc, BY = 250 * sc, B = 200 * sc;
    const P = ["fire", "heart", "apple", "blue slime", "candle", "tree stump", "fern frond", "acorn", "pouch", "wooden crate", "cart wheel", "copper coin", "crystal shard", "barrel", "fence", "brick", "flare", "water drop", "rope coil", "crystal geode", "golden crown", "moth", "flesh golem", "wraith"];
    P.forEach((p, i) => H(body, p, (i % 6) * BX - 6, 136 + Math.floor(i / 6) * BY + B + 4, B + 12, "collab", "font-size:12px;color:var(--ink)"));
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

  // ---------- 11: critiques as four flows ----------
  (function () {
    const d = el("crit"); if (!d) return; const s = svg(d, 1440, 600), W = 700, HH = 268;
    const flow = (x, y, said, n, did, res) => {
      box(s, x, y, W, HH);
      H(d, `<div class="lab" style="margin-bottom:6px">They said · ${n} of 11 critiques</div><div style="font:600 19px/1.3 var(--sans)">"${said}"</div>`, x + 20, y + 16, W - 40);
      H(d, `<div class="lab" style="margin-bottom:6px;color:var(--acc)">We did</div><div style="font:400 15px/1.4 var(--sans);color:var(--ink)">${did}</div>`, x + 20, y + 92, 210);
      arrow(s, `M${x + 238} ${y + 150} L${x + 262} ${y + 150}`);
      H(d, res, x + 272, y + 92, W - 292);
    };
    flow(0, 0, "Best of 8 seeds hides typical quality", 8, "Graded all 8 seeds of 744 prompts, blind.",
      `<img class="pix" src="img/crit_seeds.png" style="width:300px;display:block"><div class="ft" style="font-size:30px;margin-top:12px"><span class="was" style="font-size:18px">36%</span><span class="arr">→</span><span class="now">61%</span></div><p class="note" style="margin-top:4px">of seeds recognisable. Top: MP2 model; bottom: Mosaic 7, "treasure chest".</p>`);
    flow(740, 0, "2–3 minutes per prompt is too slow", 8, "Profiled the sheet in Chrome, then one formula per row.",
      `<div style="font:400 13px var(--sans);color:var(--muted)">First redraw after opening</div><div style="display:flex;align-items:center;gap:10px;margin:6px 0"><div style="width:380px;height:22px;background:${GREY}"></div><b>378 s</b></div><div style="display:flex;align-items:center;gap:10px"><div style="width:32px;height:22px;background:${ACC}"></div><b style="color:${ACC}">32 s</b></div><div style="font:400 13px var(--sans);color:var(--muted);margin-top:12px">Later prompt changes: about <b style="color:${ACC}">10 s</b>. Formulas: 493,532 → 18,097.</div>`);
    flow(0, 300, "A newcomer needs a path through 84 tabs", 6, "Built Studio: panels under the sprite that show each step.",
      `<div style="width:400px;height:118px;overflow:hidden;border:1px solid ${LINE}"><img src="img/studio_inspector.jpg" style="width:400px;display:block"></div><p class="note" style="margin-top:6px">Certainty per pick, the shapes it weighed, word attention, where it looked. A learner test is written, not run yet.</p>`);
    flow(740, 300, "Show what the guidance helper adds", 2, "Drew the same prompts with and without it.",
      `<div style="display:flex;gap:28px;margin-top:4px"><div><div class="lab">with</div><div style="font:600 34px var(--sans)">69%</div></div><div><div class="lab">without</div><div style="font:600 34px var(--sans)">69%</div></div></div><p style="font:400 14.5px/1.4 var(--sans);color:var(--muted);margin-top:8px">named correctly. After distillation the helper adds nothing measurable; a build without it needs 15,085 formulas and 59 tabs instead of 85.</p>`);
    H(d, `<span class="tag no">rejected</span>Timing the model in Excel and other apps (1 critique): Google Sheets is the product, so we spent that time making Sheets faster.`, 0, 584, 1440, "", "font:400 14.5px var(--sans);color:var(--muted)");
  })();

  // ---------- 12: how we worked ----------
  (function () {
    const d = el("work"); if (!d) return; const s = svg(d, 1440, 600);
    box(s, 0, 0, 640, 76, { fill: ACCBG, stroke: ACCL, sw: 1.5 });
    H(d, `<b style="font:600 17px var(--sans);color:var(--acc)">Weekly team meeting</b><div style="font:400 14.5px/1.4 var(--sans);margin-top:4px">Look at the latest sprites and numbers, pick the next idea. In between, everyone works with agents around the loop below.</div>`, 16, 12, 610);
    box(s, 0, 100, 290, 150, { fill: ACCBG, stroke: ACCL, sw: 1.5 });
    H(d, `<b style="font:600 17px var(--sans);color:var(--acc)">Our team</b><ul class="plain" style="margin-top:8px"><li style="font-size:14.5px;margin-bottom:5px">pick each generation's idea</li><li style="font-size:14.5px;margin-bottom:5px">set the rules and the bar</li><li style="font-size:14.5px;margin-bottom:5px">look at every contact sheet</li><li style="font-size:14.5px;margin-bottom:5px"><span class="todo">who owned what</span></li></ul>`, 16, 112, 260);
    box(s, 350, 100, 290, 150, { sw: 1.5, stroke: INK });
    H(d, `<b style="font:600 17px var(--sans)">Claude Code</b><ul class="plain" style="margin-top:8px"><li style="font-size:14.5px;margin-bottom:5px">long runs from a written goal</li><li style="font-size:14.5px;margin-bottom:5px">a progress file between sessions</li><li style="font-size:14.5px;margin-bottom:5px">background agents in parallel</li><li style="font-size:14.5px;margin-bottom:5px">logs every run and decision</li></ul>`, 366, 112, 260);
    arrow(s, "M294 160 L346 160"); arrow(s, "M346 190 L294 190");
    const T = [["Notion", "task board, course context", "MCP"], ["Training", "one GPU queue on the M4 laptop", "PyTorch"], ["Vision judge", "Qwen3-VL-8B, runs locally", "local"], ["Reviewer agents", "blind, all-seed grading", "subagents"], ["Google Sheets", "push builds, read pixels back", "API"], ["Bank site", "every sprite, every model", "Vercel"]];
    T.forEach((t, k) => { const y = k * 44; box(s, 860, y, 580, 38); txt(s, 876, y + 24, t[0], { size: 14.5, weight: 600 }); txt(s, 1010, y + 24, t[1], { size: 13, fill: MUT }); H(d, `<span class="chip">${t[2]}</span>`, 1440 - 14 - t[2].length * 8 - 20, y + 8, 120); E(s, "path", { d: `M640 175 C 760 175, 760 ${y + 19}, 860 ${y + 19}`, fill: "none", stroke: "#b8bec9" }); });
    // the loop, with a real example
    lab(s, 0, 300, "Every idea went around this loop. A real example: Mosaic 6");
    const L = [["Propose", "the student may be data-limited"], ["Train", "1M teacher drawings, not 200k"], ["Judge blind", "all seeds: 58% → 62%"], ["Look + score", "clear shapes 42% → 47%"], ["Decide", "keep it, then try 2M"]];
    L.forEach((l, k) => { const x = k * 290; box(s, x, 316, 262, 70, k === 3 ? { fill: ACCBG, stroke: ACCL } : {}); txt(s, x + 14, 342, l[0], { size: 15.5, weight: 600, fill: k === 3 ? ACC : INK }); txt(s, x + 14, 366, l[1], { size: 13, fill: MUT }); if (k < 4) arrow(s, `M${x + 266} 351 L${x + 286} 351`); });
    arrow(s, "M1300 386 L1300 412 L130 412 L130 390", { dash: "5 4" });
    txt(s, 715, 432, "2M drawings: +0.9 points, not significant → dropped", { size: 13, fill: MUT, anchor: "middle" });
    H(d, `<img class="pix" src="img/seeds_maple-leaf.png" style="display:none">`, 0, 0, 0);
    H(d, `<div class="colh" style="font-size:17px">The rules every run followed</div><div style="display:flex;gap:40px;font:400 15px/1.45 var(--sans)"><div style="width:440px"><b>No number without a file.</b> Every number on a slide comes from a metrics file written by a script.</div><div style="width:440px"><b>The sheet must match Python</b> pixel for pixel, read back from real Google Sheets.</div><div style="width:440px"><b>Look before keeping.</b> Same prompts, all seeds, side by side.</div></div>`, 0, 470, 1440);
  })();

  // ---------- 13: use of AI ----------
  (function () {
    const d = el("ai"); if (!d) return; const s = svg(d, 1440, 600);
    box(s, 0, 0, 420, 250, { fill: ACCBG, stroke: ACC, sw: 1.5 });
    H(d, `<b style="font:600 18px var(--sans);color:var(--acc)">Us: the decisions</b><ul class="plain" style="margin-top:14px"><li style="font-size:15px">Chose each generation's idea from the last one's results</li><li style="font-size:15px">Set the bar: blind, all seeds, and our own eyes</li><li style="font-size:15px">Read the critiques and decided what to act on</li><li style="font-size:15px">Picked what goes into the real sheet</li></ul>`, 18, 16, 390);
    box(s, 450, 0, 420, 250, { sw: 1 });
    H(d, `<b style="font:600 18px var(--sans)">AI: the execution</b><span class="chip" style="float:right;margin-top:-2px">Claude Code</span><ul class="plain" style="margin-top:14px"><li style="font-size:15px">Trained every MP3 model overnight</li><li style="font-size:15px">Changed the compiler, with tests on every change</li><li style="font-size:15px">Drew 56k sprites per model for the bank</li><li style="font-size:15px">Graded 17,856 sprites blind (reviewer agents)</li><li style="font-size:15px">Built the bank site and these figures</li></ul>`, 468, 16, 390);
    arrow(s, "M424 110 L446 110"); arrow(s, "M446 140 L424 140");
    H(d, `<div class="lab" style="color:${GREEN};margin-bottom:8px">Worked</div><div style="font:400 15px/1.45 var(--sans)"><b>Checks, not trust.</b> Tests, read-backs and metric files caught bad claims. <b>A progress file</b> let long runs pick up where they stopped.</div>`, 0, 280, 420);
    H(d, `<div class="lab" style="color:${RED};margin-bottom:8px">Didn't</div><div style="font:400 15px/1.45 var(--sans)"><b>Confident wrong claims:</b> MP2's "2–3 min" came from the wrong measurement. <b>Two GPU jobs at once</b> crashed the laptop twice.</div>`, 450, 280, 420);
    // the caught claim
    box(s, 920, 0, 520, 500);
    lab(s, 940, 26, "A claim we caught");
    H(d, `<b style="font:600 19px var(--sans)">"Size control is done"</b><p style="font:400 14.5px/1.45 var(--sans);color:var(--muted);margin-top:6px">Size training was added on Nov 21 and reported as working, but never measured. When we checked, the distilled students had never been trained with it: Mosaic 6 drew "tiny" things full size.</p>`, 940, 40, 480);
    H(d, `<div class="lab" style="margin-bottom:6px">Mosaic 6 · "tiny heart", "tiny chest", seeds 1–4</div><img class="pix" src="img/tiny_m6.png" style="width:480px;display:block">`, 940, 176, 480);
    H(d, `<div class="lab" style="margin-bottom:6px;color:var(--acc)">Mosaic 7 · trained on shrunk sprites captioned "tiny"</div><img class="pix" src="img/tiny_m7.png" style="width:480px;display:block">`, 940, 286, 480);
    H(d, `<div style="display:flex;gap:30px;margin-top:4px"><div><div class="lab">tiny ÷ plain area, before</div><div style="font:600 32px var(--sans);color:var(--faint)">0.93×</div></div><div><div class="lab">after</div><div style="font:600 32px var(--sans);color:var(--acc)">0.34×</div></div></div><p class="note" style="margin-top:6px">Now every model is measured before it ships.</p>`, 940, 384, 480);
  })();

  // ---------- 14: lessons + next ----------
  (function () {
    const d = el("next"); if (!d) return; const s = svg(d, 1440, 650);
    lab(s, 0, 8, "Where the gains came from: change in the vision judge's scores, per generation");
    const G = [["Mosaic 4", "colours, then shapes", 6, 10], ["Mosaic 5", "distillation", 9, 10], ["Mosaic 6", "scaling teacher drawings", 0, 5], ["Mosaic 7", "size adjectives", -2, -1]];
    const X0 = 230, SC = 14;
    G.forEach((g, k) => { const y = 40 + k * 44; txt(s, 0, y + 17, g[0], { size: 14.5, weight: 600 }); txt(s, 84, y + 17, g[1], { size: 13, fill: MUT });
      [[g[2], ACC, "named"], [g[3], GREEN, "clear"]].forEach(([v, c], j) => { const x = X0 + j * 330 + 120; E(s, "rect", { x: v >= 0 ? x : x + v * SC, y: y + 4, width: Math.max(2, Math.abs(v) * SC), height: 18, fill: c }); txt(s, x + Math.max(0, v) * SC + 8, y + 18, (v > 0 ? "+" : "") + v + " pts", { size: 13, weight: 600, fill: c }); E(s, "line", { x1: x, x2: x, y1: y, y2: y + 26, stroke: "#b8bec9" }); }); });
    txt(s, X0 + 120, 32, "named correctly", { size: 12, fill: ACC, mono: 1 }); txt(s, X0 + 450, 32, "clear shape", { size: 12, fill: GREEN, mono: 1 });
    H(d, "Better tokens and a teacher did most of the work. Size words cost a little; 2M drawings added nothing.", 960, 40, 470, "", "font:400 15px/1.45 var(--sans);color:var(--muted)");
    const C = [["Went well", GREEN, [
        ["Grade every seed, blind.", "A best-of-8 picture hid how often the model failed.", "recognisable seeds", "36%", "61%"],
        ["More data helped, up to a point.", "Five times the teacher drawings helped; ten times did not.", "blind review, 200k → 1M → 2M drawings", "+4.3 pts", "+0.9 pts (noise)"]]],
      ["Needs improvement", RED, [
        ["Measure the product, not a proxy.", "MP2 timed the API. Chrome on the real sheet said otherwise.", "first redraw, MP2", "\u201c2–3 min\u201d", "378 s"],
        ["Fewer formulas is not always faster.", "Folding attention cut formulas but each one got heavier.", "formulas → seconds per prompt", "17,576 · 9.5 s", "12,012 · 12–15 s"]]],
      ["Next: SE 490", ACC, [
        ["Filtered distillation.", "The teacher draws 4 options per caption; a judge trained on real sprites keeps the best one.", "", "", "training now"],
        ["Pixcell for any small model.", "A spreadsheet you can read cell by cell, to learn how neural networks work.", "", "", ""]]]];
    C.forEach((c, k) => { const x = k * 490; E(s, "rect", { x, y: 230, width: 450, height: 3, fill: c[1] });
      H(d, `<div style="font:600 21px var(--sans);color:${c[1]}">${c[0]}</div>${c[2].map((r) => `<div style="margin-top:20px"><b style="font:600 17px var(--sans)">${r[0]}</b><div style="font:400 15px/1.4 var(--sans);color:var(--muted);margin-top:4px">${r[1]}</div>${r[4] ? `<div style="margin-top:10px;padding:10px 14px;background:#f6f7f9;border:1px solid ${LINE}">${r[2] ? `<div class="lab" style="margin-bottom:4px">${r[2]}</div>` : ""}<div style="font:600 22px var(--sans)">${r[3] ? `<span style="color:var(--faint)">${r[3]}</span><span style="color:var(--faint);margin:0 10px">→</span>` : ""}<span style="color:${c[1]}">${r[4]}</span></div></div>` : ""}</div>`).join("")}`, x, 246, 450); });
    H(d, "Thank you.", 0, 600, 1440, "", "font:600 34px var(--sans);letter-spacing:-0.02em;text-align:right");
  })();
})();
