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
    lab(s, 0, 8, "1 · Knowledge distillation", ACC); E(s, "line", { x1: 0, x2: 920, y1: 16, y2: 16, stroke: LINE });
    card(d, s, 0, 34, 210, 112, "Real sprites", "PixelGPT: 216k captioned 24×24 sprites, same as MP2.", { k: "data" });
    card(d, s, 250, 34, 210, 112, "Teacher", "5.3M weights. Draws well, but too big for a sheet.", { k: "Mosaic 4 Large" });
    arrow(s, "M210 90 L244 90"); arrow(s, "M460 90 L494 90");
    const strip = (y, k, t, sub, img, kind) => { box(s, 500, y, 420, 112, kind ? { fill: ACCBG, stroke: ACCL } : {}); H(d, `<b style="font:600 15px var(--sans)">${t}</b> <span style="font-size:12.5px;color:var(--muted)">${sub}</span>`, 512, y + 8, 400, "", "white-space:nowrap");
      H(d, `<img class="pix" src="img/${img}" style="width:394px">`, 513, y + 40, 394); };
    strip(34, "", "Teacher drawings", "the data it made, one per caption", "kd_teacher.png", 1);
    strip(196, "", "Student · Mosaic 6", "2.7M weights, goes in the sheet", "kd_student.png", 0);
    arrow(s, "M710 146 L710 190"); txt(s, 718, 172, "¾ of each batch", { size: 12, fill: ACC, weight: 600 });
    arrow(s, "M105 146 L105 252 L494 252"); txt(s, 120, 244, "¼ of each batch keeps it grounded in real sprites", { size: 12, fill: MUT });
    txt(s, 500, 326, "Same prompts, seed 1. The teacher drew 200k, then 1M, then 2M sprites.", { size: 12, fill: FAINT });
    lab(s, 0, 372, "2 · Size adjectives (Mosaic 7)", ACC); E(s, "line", { x1: 0, x2: 920, y1: 380, y2: 380, stroke: LINE });
    // more data chart
    const X0 = 980; lab(s, X0, 8, "More teacher drawings? Blind review", ACC); E(s, "line", { x1: X0, x2: 1440, y1: 16, y2: 16, stroke: LINE }); txt(s, X0, 40, "Share of seeds graders recognised", { size: 12, fill: MUT });
    const grp = [["200k → 1M drawings", 57.8, 62.1, "+4.3 points [3.1, 5.5]", ACC], ["1M → 2M drawings", 64.3, 65.1, "+0.9 points [−0.5, 2.2]: no clear gain", MUT]];
    grp.forEach((g, k) => {
      const y = 56 + k * 126; txt(s, X0, y + 14, g[0], { size: 15, weight: 600 });
      [[g[1], GREY, "before"], [g[2], k ? ACCL : ACC, "after"]].forEach(([v, c, n], j) => { const yy = y + 26 + j * 30; E(s, "rect", { x: X0 + 60, y: yy, width: 340 * v / 100, height: 22, fill: c }); txt(s, X0, yy + 16, n, { size: 12, fill: MUT, mono: 1 }); txt(s, X0 + 66 + 340 * v / 100, yy + 16, v.toFixed(1) + "%", { size: 13, weight: 600, fill: INK }); });
      txt(s, X0, y + 106, g[3], { size: 13, fill: g[4], weight: 500 });
    });
    H(d, "744 prompts × 8 seeds. Each pair was graded in its own round, so compare within a pair.", X0, 300, 450, "note");
    // scale words
    const sc = 216 / 576, P = 120 * sc;
    [["plain", "1×"], ["tiny", "0.34×"], ["small", "0.30×"], ["little", "0.32×"], ["giant", "1.18×"]].forEach(([w, r], k) => H(d, `<b>${w}</b>${r} area`, 0, 396 + k * P + 6, 86, "rowlab", "font-size:11.5px"));
    H(d, `<div style="font:400 14px/1.45 var(--sans);color:var(--muted);margin-bottom:10px">Recipe: shrink 10% of the real sprites 2× and caption them tiny, small or little, then fine-tune.</div><ul class="plain"><li>All three trained words shrink the sprite to about a third of its area (20 objects × 8 seeds).</li><li>A tiny sprite is 12×12 pixels: an apple still reads, a sword doesn't.</li><li>"Giant" was never trained, and a normal sprite already fills the frame, so it barely changes.</li></ul>`, 440, 396, 480);
    H(d, `<div class="colh" style="font-size:18px">Tried, didn't help</div><ul class="plain"><li>A wider student (1.6M vs 2.7M): same blind score, within 1.2 points.</li><li>Longer training on the same drawings: validation loss flat.</li><li>An early-stopped teacher: not clearly better.</li></ul>`, X0, 372, 460);
  })();

  // ---------- 5: how it draws (diff) ----------
  (function () {
    const d = el("arch"); if (!d || !SP.mush) return; const s = svg(d, 1440, 600);
    const tag = (x, y, isNew) => H(d, `<span class="chip${isNew ? " acc" : ""}" style="font-size:10.5px;padding:1px 6px">${isNew ? "changed" : "same as MP2"}</span>`, x, y, 120);
    const col = (x, title, sub, isNew) => { txt(s, x, 14, title, { size: 15, weight: 600 }); txt(s, x, 32, sub, { size: 12, fill: MUT }); tag(x, 40, isNew); };
    col(0, "Prompt + seed", "you type", 0);
    box(s, 0, 70, 170, 34, { fill: "#fff6d6" }); txt(s, 10, 92, "a red mushroom", { size: 14, mono: 1 });
    box(s, 0, 112, 170, 34); txt(s, 10, 134, "seed  3", { size: 14, mono: 1 });
    col(220, "Words → vectors", "CLIP word table", 0);
    ["red", "mushroom"].forEach((w, k) => { box(s, 220, 70 + k * 42, 74, 34); txt(s, 230, 92 + k * 42, w, { size: 13, mono: 1 });
      for (let j = 0; j < 12; j++) E(s, "rect", { x: 300 + j * 6, y: 76 + k * 42, width: 6, height: 22, fill: ["#d9e3fb", "#9db5ef", "#f2c4b9", "#e6806b", "#c5d3f6", ACC][(j * 7 + k * 3) % 6] }); });
    arrow(s, "M176 108 L214 108");
    col(420, "4 transformer blocks", "attention + MLP", 1);
    for (let k = 3; k >= 0; k--) box(s, 420 + k * 8, 70 + k * 8, 210, 150, { fill: k ? "#f7f8fa" : ACCBG, stroke: k ? LINE : ACCL });
    txt(s, 434, 96, "256 wide · 8 heads", { size: 14, weight: 600, fill: ACC }); txt(s, 434, 116, "2.7M weights", { size: 13, fill: ACC, mono: 1 });
    txt(s, 434, 150, "MP2: 128 wide · 4 heads", { size: 12, fill: MUT }); txt(s, 434, 168, "0.81M weights", { size: 12, fill: MUT, mono: 1 });
    arrow(s, "M376 108 L414 108");
    col(700, "Pick, one at a time", "score + seeded noise → take the max", 1);
    // D-57 colour: the palette is sorted dark → light; each shape stores a rank per pixel (0 = background), not a colour
    const G = SP.mush.g, bgv = G[0][0], hexL = (h) => { const c = [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255).map((v) => v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4); return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; };
    const cols = [...new Set(G.flat())].filter((v) => v !== bgv).sort((a, b) => hexL(SP.mush.pal[a]) - hexL(SP.mush.pal[b])).slice(0, 4);
    const rank = (v) => v === bgv ? 0 : cols.indexOf(v) + 1;
    box(s, 700, 62, 330, 178, { fill: ACCBG, stroke: ACCL });
    lab(s, 714, 82, "First 4 colours, sorted dark → light", ACC);
    cols.forEach((v, k) => { E(s, "rect", { x: 714 + k * 34, y: 90, width: 28, height: 24, fill: SP.mush.pal[v], stroke: LINE }); txt(s, 728 + k * 34, 128, String(k + 1), { size: 11, fill: MUT, anchor: "middle", mono: 1 }); });
    if (cols.length < 4) txt(s, 714 + cols.length * 34 + 4, 107, "(4th unused)", { size: 11, fill: MUT });
    lab(s, 714, 150, "Then 64 shapes: a rank per pixel", ACC);
    const pt = [];
    for (let py = 0; py < 8; py++) for (let px = 0; px < 8; px++) { const r = []; for (let j = 0; j < 9; j++) r.push(rank(G[py * 3 + Math.floor(j / 3)][px * 3 + j % 3])); pt.push(r); }
    const has = (r, ...v) => v.every((x) => r.includes(x)), score = (r) => r.filter((v) => v).length;   // prefer patches mostly drawn
    const best = (f) => pt.filter(f).sort((a, b) => score(b) - score(a))[0];
    const ex = [best((r) => has(r, 2, 3)) || pt[27], best((r) => has(r, 1)) || pt[36]];   // red cap + cream spot; the darkest colour
    const TONE = ["#ffffff", "#5c6170", "#9aa0ad", "#cdd1d9", "#eceef2"];
    ex.forEach((r, k) => {
      const x0 = 714 + k * 156, y0 = 160, c = 15;
      r.forEach((v, j) => { const x = x0 + (j % 3) * c, y = y0 + Math.floor(j / 3) * c; E(s, "rect", { x, y, width: c, height: c, fill: TONE[v], stroke: LINE }); txt(s, x + c / 2, y + 11, String(v), { size: 10, mono: 1, anchor: "middle", fill: v === 1 || v === 2 ? "#fff" : INK }); });
      arrow(s, `M${x0 + 50} ${y0 + 22} L${x0 + 74} ${y0 + 22}`);
      r.forEach((v, j) => E(s, "rect", { x: x0 + 80 + (j % 3) * c, y: y0 + Math.floor(j / 3) * c, width: c, height: c, fill: v ? SP.mush.pal[cols[v - 1]] : SP.mush.pal[bgv] }));
    });
    txt(s, 714, 226, "rank 0 = background · rank k = colour k", { size: 11.5, fill: MUT });
    txt(s, 714, 256, "MP2: 64 picks of patches with colours built in", { size: 12, fill: MUT });
    arrow(s, "M640 145 L694 145");
    arrow(s, "M1020 246 L1020 290 L525 290 L525 232", { dash: "5 4", stroke: ACC });
    txt(s, 770, 310, "each pick becomes the next input (68 picks)", { size: 12.5, fill: ACC, anchor: "middle" });
    col(1100, "Sprite", "24×24 pixels, 8×8 patches", 0);
    arrow(s, "M1036 145 L1094 145");
    sprite(s, SP.mush, 1100, 70, 9.5, { patch: 1 });
    H(d, `<table class="t" style="width:1440px"><tr><th style="width:18%"></th><th style="width:37%">MP2 · Mosaic 3</th><th>MP3 · Mosaic 7</th></tr>
      <tr><td><b>What it picks</b></td><td>64 3×3 patches, colours built in</td><td class="chg">4 colours (dark → light), then 64 shapes that store a rank per pixel</td></tr>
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
    // example row (real base3 row; A/B/C is the order the graders saw)
    const F = { A: ["Mosaic 5", 8], B: ["Mosaic 3 (MP2)", 3], C: ["Mosaic 5 Small", 7] };
    H(d, `<b style="font:600 14px var(--sans)">Example row</b><br><span class="mono" style="font-size:13px">"moth"</span>`, 0, 140, 200, "", "line-height:1.5");
    ["A", "B", "C"].forEach((L, k) => {
      const x = 210 + k * 410;
      H(d, `<img class="pix" src="img/blind_${L}.png" style="width:384px;display:block">`, x + 22, 138, 384);
      H(d, `<b style="font:600 15px var(--mono)">${L}</b>`, x, 148, 20);
      H(d, `graders: <b>${F[L][1]}/8</b> recognisable &nbsp;→&nbsp; unblinded: ${F[L][0]}`, x + 22, 190, 384, "", "font:400 13.5px var(--sans);color:var(--muted)");
    });
    H(d, "A sixth grader re-graded 10 sheets: counts agree (r = 0.92) and the gaps between models are the same.", 0, 222, 1000, "note");
    // lane 2: vision-model multiple choice
    txt(s, 0, 314, "2 · Vision-model test: it never sees the prompt", { size: 17, weight: 600 });
    H(d, `<ul class="plain" style="margin-top:0"><li style="font-size:15px">187 fixed prompts, seeds 1–4, every model</li><li style="font-size:15px">Qwen3-VL-8B, run on our laptop</li><li style="font-size:15px">Also asks: clear shape, or a blob?</li></ul>
      <div class="ft" style="font-size:44px;margin-top:14px"><span class="was" style="font-size:24px">54%</span><span class="arr">→</span><span class="now">67%</span></div>
      <p style="font:400 14px/1.4 var(--sans);color:var(--muted);margin-top:4px">named correctly, MP2 model → Mosaic 7.<br>Real training sprites: 66%.</p>`, 0, 336, 400);
    const OPT = ["cake", "fish", "house", "potion", "horse"], ANS = 2;
    const mc = (x, img, who, pick) => {
      box(s, x, 300, 500, 262, { fill: "#fff" });
      H(d, `<div class="lab" style="margin-bottom:8px">${who}</div><img class="pix" src="img/${img}" style="width:144px;display:block;border:1px solid ${LINE}">`, x + 18, 316, 160);
      const ok = pick === ANS;
      H(d, `<div style="font:500 14px/1.35 var(--sans);margin-bottom:8px">“Which one of these does it most likely show?”</div>` + OPT.map((o, k) => {
        const sel = k === pick, c = sel ? (ok ? GREEN : RED) : "#b8bec9";
        return `<div style="display:flex;align-items:center;gap:10px;height:30px;padding:0 10px;margin-bottom:3px;border:1px solid ${sel ? c : LINE};background:${sel ? (ok ? "#eef7ee" : "#fbeeee") : "#fff"};font:400 15px var(--sans)">
          <span style="width:14px;height:14px;border-radius:50%;border:2px solid ${c};display:inline-flex;align-items:center;justify-content:center">${sel ? `<span style="width:6px;height:6px;border-radius:50%;background:${c}"></span>` : ""}</span>
          <span class="mono" style="color:var(--faint);font-size:12px">${"ABCDE"[k]}</span><span style="${sel ? "font-weight:600" : ""}">${o}</span>${sel ? `<span style="margin-left:auto;font-weight:600;color:${c}">${ok ? "✓ right" : "✗ wrong"}</span>` : ""}${k === ANS && !sel ? `<span style="margin-left:auto;color:var(--faint);font-size:12.5px">the prompt</span>` : ""}</div>`; }).join(""), x + 184, 316, 300);
    };
    mc(440, "vlm_v3.png", "MP2 model", 3);
    mc(960, "vlm_v4skd256mtl.png", "Mosaic 7", 2);
    H(d, `Prompt "giant house", seed 2. Options are the prompt's noun plus 4 fixed decoys, shuffled. Both judges are AI; a human naming test is written but not run yet.`, 440, 572, 1000, "note");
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

  // ---------- 11: critiques → what changed (Studio as the hero, speed and guidance beside it) ----------
  (function () {
    const d = el("crit"); if (!d) return; const s = svg(d, 1440, 600);
    const Q = (t, x, y, w, size) => H(d, `<div style="font:500 ${size}px/1.25 var(--sans);letter-spacing:-0.01em">“${t}”</div>`, x, y, w);
    const did = (t, x, y, w) => H(d, `<div style="display:flex;gap:10px;align-items:baseline;font:400 15px/1.4 var(--sans);color:var(--muted)"><span style="color:var(--acc);font-weight:600">→</span><span>${t}</span></div>`, x, y, w);
    // hero: Studio (D-72: the step is one number cell); speed and guidance beside it
    box(s, 0, 0, 920, 506, { fill: "#fff" });
    Q("Make it something people can learn from.", 26, 20, 860, 30);
    did("84 tabs is a lot to follow, so we built <b style=\"color:var(--ink)\">Studio</b> right beside the sprite, all formulas. Type a step, and every panel redraws for it.", 26, 70, 860);
    H(d, `<img src="img/studio_crit.png" style="width:760px;display:block;border:1px solid ${LINE}">`, 80, 104, 760);
    const cap = [["Attention", "the sprite so far; green = the patches it looked at, amber = the one it is drawing."],
                 ["Choices", "the 5 shapes it weighed, with odds, and how much it listened to each word."],
                 ["Certainty", "one bar per step, taller = surer; the chosen step is amber."]];
    H(d, `<div style="display:flex;gap:22px;font:400 14px/1.4 var(--sans);color:var(--muted)">${cap.map(([a, b]) => `<div style="flex:1"><b style="color:var(--ink)">${a}</b>: ${b}</div>`).join("")}</div>`, 26, 414, 868);
    H(d, `<div style="font:400 13px var(--sans);color:var(--faint)">"cute jellyfish", seed 1, step 50, on the live Mosaic 7 sheet.</div>`, 26, 482, 868);
    // speed
    const X = 960, W = 480;
    Q("Too slow to play with.", X, 4, W, 22);
    did("Profiled it in Chrome, then wrote one formula per row.", X, 44, W);
    lab(s, X, 96, "Prompt change → sprite redrawn (Chrome, real sheet)");
    [["MP2, first edit after opening", 378, GREY], ["Now, first edit after opening", 32.3, ACCL], ["Now, later edits", 9.7, ACC]].forEach((b, k) => {
      const y = 112 + k * 50, w = Math.max(4, 390 * b[1] / 378);
      txt(s, X, y + 12, b[0], { size: 13.5 }); E(s, "rect", { x: X, y: y + 18, width: w, height: 20, fill: b[2] });
      txt(s, X + w + 8, y + 33, (b[1] >= 100 ? Math.round(b[1]) : b[1]) + " s", { size: 14, weight: 600, fill: k ? ACC : MUT });
    });
    H(d, "MP2 later edits: not measured (Chrome lost its connection mid-test).", X, 262, W, "note");
    E(s, "line", { x1: X, x2: X + W, y1: 290, y2: 290, stroke: LINE });
    // best of 8 (replaces the guidance check, which only covered Mosaic 5)
    Q("Best of 8 hides the typical sprite.", X, 302, W, 22);
    did("We now judge every seed, blind (slide 7), and show whole rows of seeds, not just the best one.", X, 340, W);
    lab(s, X, 406, "\"brick\", all 8 seeds, none picked");
    txt(s, X, 446, "MP2 model", { size: 13.5, weight: 500, fill: MUT }); txt(s, X, 497, "Mosaic 7", { size: 13.5, weight: 500, fill: MUT });
    H(d, `<img class="pix" src="img/crit_seeds.png" style="width:390px;display:block">`, X + 90, 418, 390);
    // suggestions we adapted or turned down (course guide: say which critiques you rejected, and why)
    lab(s, 0, 536, "Suggestions we adapted or turned down", ACC); E(s, "line", { x1: 0, x2: 1440, y1: 544, y2: 544, stroke: LINE });
    const NO = [["“A tiny sheet that redraws in seconds.”", "Turned down: we sped up the real model instead (about 10 s a prompt). A toy wouldn't be the model that draws the sprites."],
                ["“Use LAMBDA and REDUCE.”", "Turned down: LAMBDA breaks in two of the engines we check pixel parity with, so we used MMULT."],
                ["“Have people name the sprites.”", "Adapted: blind AI graders and a vision judge do it, so we could score every seed of thousands of prompts in the time we had."]];
    NO.forEach(([q, a], k) => H(d, `<b style="font:600 15px var(--sans)">${q}</b><div style="font:400 13.5px/1.4 var(--sans);color:var(--muted);margin-top:3px">${a}</div>`, k * 490, 554, 460));
  })();

  // ---------- 12: how we worked (same structure as MP2, what's new, and one idea start to finish) ----------
  (function () {
    const d = el("work"); if (!d) return; const s = svg(d, 1440, 600);
    // the loop (left) and what changed since MP2 (right)
    box(s, 0, 0, 300, 84, { fill: ACCBG, stroke: ACCL, sw: 1.5 });
    H(d, `<b style="font:600 17px var(--sans);color:var(--acc)">Weekly team meeting</b><div style="font:400 14px/1.4 var(--sans);margin-top:4px">We looked at the new sprites and numbers, and picked the next idea.</div>`, 14, 11, 276);
    arrow(s, "M304 30 L336 30"); arrow(s, "M336 56 L304 56");
    box(s, 340, 0, 300, 84, { sw: 1.5, stroke: INK });
    H(d, `<b style="font:600 17px var(--sans)">Claude Code</b><div style="font:400 14px/1.4 var(--sans);margin-top:4px">Ran each idea between meetings, logged every run, checked every number.</div>`, 354, 11, 276);
    const loop = ["propose", "train overnight", "judge blind", "look", "keep or drop"];
    H(d, `<div class="lab" style="margin-bottom:8px">Every idea went through the same loop</div><div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;font:500 13.5px var(--sans)">${loop.map((t, k) => `<span class="chip${k === 2 ? " acc" : ""}" style="font-size:13px;padding:4px 10px">${t}</span>${k < loop.length - 1 ? '<span style="color:var(--faint)">→</span>' : ""}`).join("")}</div>`, 0, 108, 640);
    const T = [["Plan", "Notion board, weekly meeting", ""], ["Build", "Claude Code", "background agents running in parallel"], ["Train", "PyTorch on one M4 laptop", ""],
      ["Judge", "CLIP, best seed of 8", "blind reviewer agents + a vision judge, every seed"], ["Time it", "polling the Sheets API", "profiling the real sheet in Chrome"], ["Share", "GitHub, decision log", "a bank website with every sprite"]];
    H(d, `<table class="t" style="width:760px;font-size:13.5px"><tr><th style="width:84px;padding:5px 10px"></th><th style="width:240px;padding:5px 10px">MP2</th><th style="padding:5px 10px">MP3</th></tr>${T.map((r) => `<tr><td style="padding:5px 10px;white-space:nowrap"><b>${r[0]}</b></td><td style="padding:5px 10px">${r[1]}</td><td class="${r[2] ? "chg" : ""}" style="padding:5px 10px;${r[2] ? "" : "color:var(--faint)"}">${r[2] || "same"}</td></tr>`).join("")}</table>`, 680, 0, 760);
    // one idea, start to finish
    lab(s, 0, 236, "One idea, start to finish: distillation (Mosaic 4 → 6)");
    const S = [
      ["Meeting", "Mosaic 4 Large: the teacher", "Our big model (5.3M weights) draws higher-quality sprites, but it's far too big for a sheet.", "kd_crab_v4sb.png"],
      ["Idea", "Mosaic 4: the student before", "Let the big model draw training data, and train a small student on its drawings.", "kd_crab_v4s.png"],
      ["First try", "Mosaic 5 Mini", "200k drawings, 0.8M student: clearer shapes (+5 points), but not the teacher yet.", "kd_crab_v4skd.png"],
      ["Check the sheet", "Mosaic 5", "Formulas were now cheap, so a 2.7M student fits: about 10 s per prompt.", "kd_crab_v4skd256.png"],
      ["More drawings", "Mosaic 6", "1M: +4.3 points, blind. 2M: no gain, so we stopped.", "kd_crab_v4skd256m.png"]];
    const w = 262, g = 32, y0 = 250, h = 342, gw = 206, sc = gw / 200;
    S.forEach((st, k) => {
      const x = k * (w + g), hi = k === 1;
      box(s, x, y0, w, h, hi ? { fill: ACCBG, stroke: ACCL } : {});
      txt(s, x + 14, y0 + 26, `${k + 1} · ${st[0]}`, { size: 16, weight: 600, fill: hi ? ACC : INK });
      H(d, `<div class="lab">${st[1]}</div><div style="font:400 14px/1.4 var(--sans);color:var(--muted);margin-top:6px">${st[2]}</div>`, x + 14, y0 + 36, w - 28);
      const half = (o) => `<div style="width:${gw}px;height:${96 * sc}px;overflow:hidden"><img class="pix" src="img/${st[3]}" style="width:${408 * sc}px;margin-left:${-o * sc}px;display:block"></div>`;
      H(d, `${half(0)}<div style="height:${8 * sc}px"></div>${half(208)}`, x + (w - gw) / 2, y0 + h - 14 - (200 * sc), gw);
      if (k < S.length - 1) arrow(s, `M${x + w + 4} ${y0 + h / 2} L${x + w + g - 4} ${y0 + h / 2}`);
    });
    H(d, `"Crab", seeds 1–4, from the bank.`, 0, 598, 600, "", "font:400 12.5px var(--sans);color:var(--faint)");
  })();

  // ---------- 13: use of AI (roles, then three claims the checks caught) ----------
  (function () {
    const d = el("ai"); if (!d) return; const s = svg(d, 1440, 600);
    const R = [["Us", "decide", ACC, ACCBG, ["chose each generation's idea", "set the bar: blind, every seed", "looked at every contact sheet"]],
      ["Claude Code", "build and run", INK, "#fff", ["trained every MP3 model overnight", "changed the compiler, tests on every change", "drew 56k sprites per model for the bank"]],
      ["AI judges", "score, blind", INK, "#fff", ["Qwen3-VL names each sprite from 5 options", "5 reviewer agents grade every seed", "never told which model drew what"]]];
    R.forEach((r, k) => { const x = k * 490; box(s, x, 0, 450, 150, { fill: r[3], stroke: k ? LINE : ACCL, sw: k ? 1 : 1.5 });
      H(d, `<b style="font:600 18px var(--sans);color:${r[2]}">${r[0]}</b> <span style="font:400 14px var(--sans);color:var(--muted)">· ${r[1]}</span><ul class="plain" style="margin-top:10px">${r[4].map((t) => `<li style="font-size:14.5px;margin-bottom:4px">${t}</li>`).join("")}</ul>`, x + 16, 14, 420);
      if (k < 2) arrow(s, `M${x + 454} 75 L${x + 486} 75`); });
    lab(s, 0, 190, "Three claims our checks caught");
    const C = (x, w, title, body) => { box(s, x, 204, w, 380); H(d, `<b style="font:600 18px/1.25 var(--sans)">${title}</b><p style="font:400 14px/1.4 var(--sans);color:var(--muted);margin-top:6px">${body}</p>`, x + 18, 220, w - 36); };
    // 1 · size control
    C(0, 520, "“Size control is done.”", "Reported in November, never measured. Checked: the student models had never been trained with it.");
    H(d, `<div class="lab" style="margin-bottom:5px">Mosaic 6 · “tiny heart”, “tiny chest”</div><img class="pix" src="img/tiny_m6.png" style="width:484px;display:block">
      <div class="lab" style="margin:10px 0 5px;color:var(--acc)">Mosaic 7 · retrained on shrunk sprites</div><img class="pix" src="img/tiny_m7.png" style="width:484px;display:block">
      <div style="font:600 17px var(--sans);margin-top:12px">tiny ÷ plain area: <span style="color:var(--faint)">0.93×</span> → <span style="color:var(--acc)">0.34×</span></div>`, 18, 322, 484);
    // 2 · CLIP
    C(550, 420, "“CLIP says the model is great.”", "CLIP ranked our MP2 model above real training sprites. A judge that prefers blobs to real art can't pick models.");
    lab(s, 568, 346, "CLIP match score (R@5), higher = better");
    [["MP2 model", 0.443, GREY], ["real sprites", 0.396, GREEN]].forEach((b, k) => { const y = 362 + k * 46; E(s, "rect", { x: 568, y, width: 600 * b[1], height: 30, fill: b[2] }); txt(s, 576, y + 20, b[0], { size: 13.5, weight: 600, fill: k ? "#fff" : INK }); txt(s, 576 + 600 * b[1], y + 20, b[1].toFixed(2), { size: 14, weight: 600 }); });
    H(d, `So we switched to a vision model that names sprites and to blind grading of every seed (slide 7).`, 568, 468, 384, "", "font:400 14px/1.4 var(--sans);color:var(--ink)");
    // 3 · loss
    C(1000, 440, "“Validation loss says the teacher overfits.”", "Loss bottomed out early, then rose. But its final sprites were a clear step up.");
    const V = [[2500, 2.6023], [5000, 2.5103], [7500, 2.4741], [10000, 2.4614], [12500, 2.4559], [15000, 2.4623], [17500, 2.4657], [20000, 2.4784], [22500, 2.4945], [25000, 2.5082], [27500, 2.5261], [30000, 2.5426], [32500, 2.5515], [35000, 2.5789], [37500, 2.5967], [40000, 2.6105], [42500, 2.6202], [45000, 2.6299], [47500, 2.6338], [50000, 2.6346]];
    const px = (st) => 1018 + (st / 50000) * 400, py = (v) => 430 - ((v - 2.44) / 0.2) * 80;
    E(s, "path", { d: "M" + V.map((p) => `${px(p[0]).toFixed(1)} ${py(p[1]).toFixed(1)}`).join(" L"), fill: "none", stroke: RED, "stroke-width": 2 });
    E(s, "line", { x1: 1018, x2: 1418, y1: 432, y2: 432, stroke: LINE });
    txt(s, 1018, 448, "0", { size: 11, fill: MUT, mono: 1 }); txt(s, 1418, 448, "50k steps", { size: 11, fill: MUT, mono: 1, anchor: "end" });
    txt(s, px(12500), py(2.4559) + 18, "lowest 2.456", { size: 11.5, fill: MUT, anchor: "middle" }); txt(s, 1418, py(2.6346) - 8, "2.635", { size: 11.5, fill: RED, anchor: "end" });
    H(d, `<div class="lab" style="margin-bottom:5px">Its sprites at 50k steps · “snake”, seeds 1–4</div><img class="pix" src="img/teacher_snake.png" style="width:300px;display:block"><div style="font:400 13.5px/1.35 var(--sans);color:var(--ink);margin-top:6px">We pick models by judges and our eyes, not loss.</div>`, 1018, 462, 404);
  })();

  // ---------- 14: lessons + where it could go ----------
  (function () {
    const d = el("next"); if (!d) return; const s = svg(d, 1440, 650);
    // thesis
    H(d, `<div style="font:400 18px/1.45 var(--sans);color:var(--muted)">One laptop, no pretraining budget, a spreadsheet as the runtime. Every idea that worked came from a limit: <b style="color:var(--ink)">the less we had to work with, the more we learned.</b></div>`, 0, 0, 1440);
    // ---- what we learned (left)
    lab(s, 0, 78, "What we learned");
    const LX = 0, LW = 680;
    const lesson = (y, n, title, body) => { txt(s, LX, y + 18, n, { size: 15, weight: 700, fill: ACC, mono: 1 }); H(d, `<b style="font:600 18px var(--sans)">${title}</b><div style="font:400 14px/1.42 var(--sans);color:var(--muted);margin-top:4px">${body}</div>`, LX + 30, y, 330); };
    // 1 · the teacher is the ceiling (E1 naming, Qwen3-VL, 187 prompts x 4 seeds)
    lesson(96, "1", "The teacher is the ceiling.", "Students climbed toward the teacher and stopped just under it. More drawings or a wider student barely moved them. To raise the student, raise the teacher.");
    const CX = 400, CW = 270, xs = (v) => CX + (v - 0.55) / 0.2 * CW;
    lab(s, CX, 100, "Vision judge: share named correctly");
    E(s, "line", { x1: xs(0.7019), x2: xs(0.7019), y1: 108, y2: 214, stroke: INK, "stroke-dasharray": "4 3" });
    txt(s, xs(0.7019) + 4, 120, "teacher 70%", { size: 12, weight: 600 });
    [["no teacher (Mosaic 4)", 0.5963, GREY], ["first student", 0.6364, ACCL], ["Mosaic 5", 0.6872, ACC], ["Mosaic 6", 0.6898, ACC]].forEach((r, k) => {
      const y = 130 + k * 21; E(s, "rect", { x: CX, y, width: xs(r[1]) - CX, height: 14, fill: r[2] }); txt(s, CX + 6, y + 11, r[0], { size: 11, fill: k > 1 ? "#fff" : INK, weight: 500 }); });
    txt(s, CX, 228, "55%", { size: 10.5, fill: MUT, mono: 1 }); txt(s, CX + CW, 228, "75%", { size: 10.5, fill: MUT, mono: 1, anchor: "end" });
    // 2 · structure beats size
    lesson(270, "2", "Structure beats size.", "Splitting colour from shape let the same-size dictionary rebuild far more of a real sprite. Writing one formula per row, not per cell, did the same for speed.");
    lab(s, CX, 276, "Pixels a 1,024-shape dictionary gets right");
    [["colour inside each shape (MP2)", 0.799, GREY], ["colour picked first (now)", 0.921, ACC]].forEach((r, k) => { const y = 288 + k * 30; E(s, "rect", { x: CX, y, width: CW * r[1], height: 22, fill: r[2] }); txt(s, CX + 6, y + 15, r[0], { size: 11.5, fill: k ? "#fff" : INK, weight: 500 }); txt(s, CX + CW * r[1] + 6, y + 16, Math.round(r[1] * 100) + "%", { size: 13, weight: 600, fill: k ? ACC : MUT }); });
    // 3 · proxies lie
    lesson(430, "3", "Every number has to earn our trust.", "Each of these looked fine and misled us. We replaced every one with a check of what a person actually sees.");
    const PX = [["validation loss", "the judges and our eyes"], ["CLIP score", "a vision model naming it"], ["API timing", "a stopwatch in Chrome"], ["best seed of 8", "every seed, blind"]];
    PX.forEach((p, k) => { const y = 434 + k * 27; txt(s, CX, y + 14, p[0], { size: 12.5, fill: MUT }); E(s, "line", { x1: CX, x2: CX + 5.7 * p[0].length, y1: y + 10, y2: y + 10, stroke: RED, "stroke-width": 1.2 }); txt(s, CX + 124, y + 14, "→ " + p[1], { size: 12.5, fill: INK, weight: 500 }); });
    // ---- where it could go (right)
    const RX = 740, RW = 700;
    lab(s, RX, 78, "Next, in SE 490");
    box(s, RX, 90, RW, 318, { fill: ACCBG, stroke: ACCL, sw: 1.5 });
    H(d, `<b style="font:600 19px var(--sans);color:var(--acc)">A case study in scaling distillation</b>
      <div style="font:400 14.5px/1.45 var(--sans);color:var(--ink);margin-top:6px">Our results say the student is capped by its teacher. Next: make the teacher as good as we can (more weights, then keep only its best drawings), and measure how far each step lifts the student.</div>
      <ul class="plain" style="margin-top:8px;font-size:13px;line-height:1.4;color:var(--muted)">
        <li><b style="color:var(--ink)">Distillation scaling laws</b> (Busbridge et al., ICML 2025): with a teacher in hand, distilling beats training a student from scratch.</li>
        <li><b style="color:var(--ink)">When distillation helps</b> (Liu et al., 2026): more distilled data stops helping, but a stronger teacher brings the gains back. That matches what we saw.</li>
        <li><b style="color:var(--ink)">Strong teacher not needed?</b> (Lu &amp; Liu, NeurIPS 2026): a stronger teacher is not always better; scaling it up can stall the gains. The test we'd run.</li>
        <li><b style="color:var(--ink)">Anthropic</b> (Feb 2026): "Distillation is a widely used and legitimate training method."</li></ul>`, RX + 18, 104, RW - 36);
    const card = (x, y, w, h, title, body) => { box(s, x, y, w, h); H(d, `<b style="font:600 16.5px var(--sans)">${title}</b><div style="font:400 14px/1.42 var(--sans);color:var(--muted);margin-top:6px">${body}</div>`, x + 16, y + 14, w - 32); };
    card(RX, 424, 342, 130, "Animation, same limits", "Short loops (a walk cycle, a flickering torch) from the same 4 colours and 1,024 shapes, still drawn by formulas.");
    card(RX + 358, 424, 342, 130, "Pixcell for any small model", "Compile a small network into a sheet you can read cell by cell, with a Studio beside it. Nothing to install.");
    H(d, "Thank you.", 0, 591, 1440, "", "font:600 40px var(--sans);letter-spacing:-0.02em;text-align:right");
    H(d, `Judge numbers: Qwen3-VL naming, 187 prompts × 4 seeds (artifacts/metrics/e1_*.json). Dictionary: D-57.`, 0, 600, 900, "", "font:400 12px var(--sans);color:var(--faint)");
  })();
})();
