// Video-only animations for the MP3 deck (injected by scripts/build_mp3_video.py; the deck and its PDF are unchanged).
// ANIM.init(cues) prepares every slide; ANIM.set(k, t) puts slide k (1-based) in its state at t seconds after it appears.
// State is a pure function of t, so frames can be rendered in any order. ANIM.end[k] = when slide k stops moving.
//   sprites: a sprite tile starts blank (its background colour) and fills in 3x3-patch by patch in reading order, like the
//            model draws; tiles are found from the figure PNGs themselves (white/transparent gaps between tiles)
//   bars: grow from zero (eased), their value labels fade in as they arrive; big "now" numbers count up
//   slide 3: generations fill in one by one at the narration cues; the blue outline moves to the current card and that
//            card's bars grow; slide 11: the loss curve draws itself with a dot riding the line
(() => {
  const ACC = "#2d56ce", LINE = "#e3e6eb", RED = "#c8412c";
  const clamp = (u) => Math.max(0, Math.min(1, u)), ease = (u) => 1 - Math.pow(1 - clamp(u), 3);
  const slides = [...document.querySelectorAll("section.slide")];
  const S = {}, END = {};
  const add = (k, f, end) => { (S[k] = S[k] || []).push(f); END[k] = Math.max(END[k] || 0, end); };

  // ---------- sprite tiles ----------
  function runs(gap) { const r = []; let a = -1; gap.forEach((g, i) => { if (!g && a < 0) a = i; if (g && a >= 0) { r.push([a, i]); a = -1; } }); if (a >= 0) r.push([a, gap.length]); return r; }
  function tiles(img) {
    const W = img.naturalWidth, H = img.naturalHeight, src = document.createElement("canvas"); src.width = W; src.height = H;
    const sx = src.getContext("2d"); sx.drawImage(img, 0, 0); const d = sx.getImageData(0, 0, W, H).data;
    const gap = (x, y) => { const i = (y * W + x) * 4; return d[i + 3] < 20 || (d[i] > 246 && d[i + 1] > 246 && d[i + 2] > 246); };
    const cg = new Array(W).fill(true), rg = new Array(H).fill(true);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (!gap(x, y)) { cg[x] = false; rg[y] = false; }
    let T = [];
    for (const [y0, y1] of runs(rg)) for (const [x0, x1] of runs(cg)) {
      const w = x1 - x0, h = y1 - y0; if (w < 8 || h < 8) continue;
      if (gap(x0 + (w >> 1), y0 + (h >> 1)) && gap(x0 + 1, y0 + 1)) continue;          // empty slot in a ragged grid
      const i = ((y0 + 1) * W + x0 + 1) * 4; T.push({ x: x0, y: y0, w, h, bg: `rgba(${d[i]},${d[i + 1]},${d[i + 2]},${d[i + 3] / 255})` });
    }
    // keep real sprite tiles only (square, the usual size): labels baked into a figure stay as they are
    const med = (v) => [...v].sort((p, q) => p - q)[v.length >> 1], mw = T.length ? med(T.map((t) => t.w)) : 0;
    const near = (v) => { const n = Math.round(v / mw); return n >= 1 && n <= 4 && Math.abs(v - n * mw) <= mw * 0.2 * n ? n : 0; };
    T = T.flatMap((t) => { const nx = near(t.w), ny = near(t.h); if (!nx || !ny) return [];      // sprites touching with no gap: split
      const out = []; for (let a = 0; a < ny; a++) for (let b = 0; b < nx; b++) out.push({ ...t, x: t.x + b * t.w / nx, y: t.y + a * t.h / ny, w: t.w / nx, h: t.h / ny }); return out; });
    // a blank tile is the image's usual tile background (the most common corner colour), not whatever its corner holds
    const cnt = {}; T.forEach((t) => cnt[t.bg] = (cnt[t.bg] || 0) + 1);
    const bg = Object.keys(cnt).sort((p, q) => cnt[q] - cnt[p])[0]; T.forEach((t) => t.bg = bg);
    if (!T.length || T.length > 600) T = [{ x: 0, y: 0, w: W, h: H, bg: "#d8d6e0" }];
    const c = document.createElement("canvas"); c.width = W; c.height = H; c.className = img.className; c.style.cssText = img.style.cssText;
    c.style.width = img.offsetWidth + "px"; c.style.height = img.offsetHeight + "px";
    c.style.imageRendering = "pixelated"; img.after(c); img.style.display = "none";
    const cx = c.getContext("2d"); cx.imageSmoothingEnabled = false;
    return { T, draw(prog) {                                     // prog(tile index) -> 0..1
      cx.clearRect(0, 0, W, H); cx.drawImage(src, 0, 0);
      T.forEach((t, j) => { const p = prog(j); if (p >= 1) return; const n = Math.floor(p * 64), pw = t.w / 8, ph = t.h / 8; cx.fillStyle = t.bg;
        if (n <= 0) { cx.fillRect(t.x, t.y, t.w, t.h); return; }
        for (let q = n; q < 64; q++) cx.fillRect(Math.floor(t.x + (q % 8) * pw), Math.floor(t.y + Math.floor(q / 8) * ph), Math.ceil(pw), Math.ceil(ph)); });
    } };
  }
  // reveal every tile of the given images between t0 and t1 (start times staggered by `order`), each taking `td` s
  function spriteIn(k, imgs, t0, t1, o = {}) {
    const td = o.td || 0.4, all = [];
    imgs.forEach((img) => { const r = img.getBoundingClientRect(), tl = tiles(img), sx = r.width / img.naturalWidth;
      tl.T.forEach((t, j) => all.push({ tl, j, X: r.left + t.x * sx, Y: r.top + t.y * sx, I: imgs.indexOf(img) })); });
    let seed = 12345; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;   // deterministic shuffle
    if (o.random) all.forEach((a) => a.r = rnd());
    const key = o.random ? ((a) => a.r) : (o.order || ((a) => a.Y * 3 + a.X));
    let sorted = [...all].sort((a, b) => key(a) - key(b));
    const pre = Math.round((o.pre || 0) * sorted.length);                     // these are already drawn when the slide appears
    sorted.slice(0, pre).forEach((a) => a.s = -1e9); sorted = sorted.slice(pre);
    sorted.forEach((a, n) => a.s = t0 + (sorted.length > 1 ? (t1 - t0 - td) * n / (sorted.length - 1) : 0));
    const by = new Map(); all.forEach((a) => { if (!by.has(a.tl)) by.set(a.tl, []); by.get(a.tl)[a.j] = a; });
    add(k, (t) => by.forEach((arr, tl) => tl.draw((j) => (t - arr[j].s) / td)), t1);
  }
  const imgsOf = (k, re) => [...slides[k - 1].querySelectorAll("img")].filter((i) => re.test(i.getAttribute("src")));

  // ---------- bars, labels, numbers ----------
  const isBarFill = (f) => [ACC, "#b9c9f3", "#c5cad3", "#3f8f3a", RED].includes((f || "").toLowerCase());
  function barsOf(k, pred = () => true) {
    return [...slides[k - 1].querySelectorAll("svg rect")].filter((r) => { const h = +r.getAttribute("height"), w = +r.getAttribute("width");
      return isBarFill(r.getAttribute("fill")) && h >= 8 && h <= 34 && w > 2 && !r.closest("g[shape-rendering]") && pred(r); });
  }
  function labelsNear(k, bar) {
    const x1 = +bar.getAttribute("x") + +bar.getAttribute("width"), y = +bar.getAttribute("y"), h = +bar.getAttribute("height");
    return [...bar.ownerSVGElement.querySelectorAll("text")].filter((t) => { const tx = +t.getAttribute("x"), ty = +t.getAttribute("y");
      return ty > y && ty <= y + h + 2 && Math.abs(tx - x1) < 70 && /\d/.test(t.textContent); });
  }
  function barsIn(k, bars, t0, t1, o = {}) {
    const td = o.td || 0.7, B = bars.map((r) => ({ r, w: +r.getAttribute("width"), L: labelsNear(k, r) }));
    const sorted = [...B].sort((a, b) => (+a.r.getAttribute("y") - +b.r.getAttribute("y")) || (+a.r.getAttribute("x") - +b.r.getAttribute("x")));
    sorted.forEach((b, n) => b.s = t0 + (sorted.length > 1 ? (t1 - t0 - td) * n / (sorted.length - 1) : 0));
    add(k, (t) => B.forEach((b) => { const u = (t - b.s) / td; b.r.setAttribute("width", b.w * ease(u)); b.L.forEach((l) => l.style.opacity = clamp((u - 0.6) / 0.4)); }), t1);
  }
  function countUp(k, els, t0, t1, td = 0.9) {
    els.forEach((e, n) => {
      if (e.children.length) return;
      const m = e.textContent.match(/^(\D*?)([\d,]+(?:\.\d+)?)(.*)$/s); if (!m) return;
      const was = e.parentElement && e.parentElement.querySelector(".was"), wm = was && was.textContent.match(/[\d,]+(?:\.\d+)?/);
      const v0 = wm ? parseFloat(wm[0].replace(/,/g, "")) : 0;     // count from the old number (36% -> 61%), else from 0
      const v = parseFloat(m[2].replace(/,/g, "")), dec = (m[2].split(".")[1] || "").length, comma = m[2].includes(","), s = t0 + (els.length > 1 ? (t1 - t0 - td) * n / (els.length - 1) : 0);
      const fmt = (x) => { let r = x.toFixed(dec); if (comma) r = Number(r).toLocaleString("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec }); return m[1] + r + m[3]; };
      add(k, (t) => e.textContent = fmt(v0 + (v - v0) * ease((t - s) / td)), t1);
    });
  }


  // ---------- the team, as hand-drawn 24x24 sprites that fill in near "Thank you." and wave (slide 12) ----------
  const TEAM = [
    { hair: "#1c1714", skin: "#e8b896", style: "fringe", top: "#6b5a45", tee: "#ece8e0", pants: "#2e3440" },
    { hair: "#1a1a1a", skin: "#e9bf9c", style: "swept", top: "#f4f4f2", tee: "#f4f4f2", pants: "#3a4150", glasses: "#4a4a52", chain: "#aeb3bc" },
    { hair: "#17120f", skin: "#f0c4a6", style: "long", top: "#202027", tee: "#d9d9de", pants: "#2b2b33" },
    { hair: "#141010", skin: "#b07a55", style: "wavy", top: "#babdc4", tee: "#f2f2f0", pants: "#2e3440" },
  ];
  function person(o, wave) {                                 // wave: 0 = arm down, 1 / 2 = arm up, two hand positions
    const g = Array.from({ length: 24 }, () => Array(24).fill(null)), P = (x, y, c) => { if (x >= 0 && x < 24 && y >= 0 && y < 24) g[y][x] = c; };
    const R = (x0, y0, x1, y1, c) => { for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) P(x, y, c); };
    // body: legs, torso (jacket over tee), left arm down
    R(9, 21, 10, 23, o.pants); R(13, 21, 14, 23, o.pants); R(8, 23, 10, 23, "#25252b"); R(13, 23, 15, 23, "#25252b");
    R(7, 14, 16, 20, o.top); R(10, 14, 13, 20, o.tee);
    if (o.chain) { P(10, 14, o.chain); P(13, 14, o.chain); P(11, 15, o.chain); P(12, 15, o.chain); P(11, 16, o.chain); }
    R(5, 15, 6, 19, o.top); R(5, 20, 6, 20, o.skin);
    if (!wave) { R(17, 15, 18, 19, o.top); R(17, 20, 18, 20, o.skin); }
    else { const hx = wave === 1 ? 19 : 18; R(17, 13, 18, 15, o.top); R(hx - 1, 10, hx, 12, o.top); R(hx - 1, 8, hx, 9, o.skin); P(wave === 1 ? 20 : 19, 8, o.skin); }
    // head and face
    R(11, 13, 12, 13, o.skin); R(8, 4, 15, 12, o.skin); R(7, 6, 16, 10, o.skin);
    P(9, 8, "#1b1b1f"); P(14, 8, "#1b1b1f"); P(11, 11, "#b5524a"); P(12, 11, "#b5524a"); P(7, 8, o.skin); P(16, 8, o.skin);
    if (o.glasses) { [[8, 10], [13, 15]].forEach(([a, b]) => { R(a, 7, b, 7, o.glasses); R(a, 9, b, 9, o.glasses); P(a, 8, o.glasses); P(b, 8, o.glasses); }); P(11, 8, o.glasses); P(12, 8, o.glasses); }
    // hair
    const h = o.hair;
    if (o.style === "fringe") { R(8, 1, 15, 3, h); R(7, 2, 16, 5, h); R(8, 6, 15, 6, h); P(11, 6, o.skin); P(12, 6, o.skin); P(7, 6, h); P(16, 6, h); P(7, 7, h); P(16, 7, h); }
    if (o.style === "swept") { R(8, 1, 16, 3, h); R(7, 2, 16, 4, h); R(14, 0, 16, 1, h); P(7, 5, h); P(16, 5, h); R(13, 5, 15, 5, h); }
    if (o.style === "long") { R(8, 1, 15, 3, h); R(7, 2, 16, 5, h); R(6, 4, 7, 17, h); R(16, 4, 17, 17, h); R(8, 4, 10, 5, h); R(13, 4, 15, 4, h); R(5, 12, 6, 18, h); R(17, 12, 18, 18, h); }
    if (o.style === "wavy") { R(7, 0, 16, 3, h); R(6, 1, 17, 5, h); R(5, 3, 6, 9, h); R(17, 3, 18, 9, h); P(4, 5, h); P(19, 5, h); P(4, 7, h); P(19, 7, h); R(8, 4, 15, 5, h); P(11, 5, o.skin); P(12, 5, o.skin); }
    // outline, pixel-art style
    const out = g.map((r) => r.slice());
    for (let y = 0; y < 24; y++) for (let x = 0; x < 24; x++) if (!g[y][x] && [[1, 0], [-1, 0], [0, 1], [0, -1]].some(([dx, dy]) => g[y + dy] && g[y + dy][x + dx])) out[y][x] = "#34303a";
    return out;
  }
  function teamIn(k, t0, tEnd, x0, y0, cell = 4) {
    const s = slides[k - 1].querySelector("svg"); if (!s) return;
    const G = document.createElementNS("http://www.w3.org/2000/svg", "g"); G.setAttribute("shape-rendering", "crispEdges"); s.appendChild(G);
    const frames = TEAM.map((o) => [0, 1, 2].map((w) => person(o, w)));
    add(k, (t) => {
      G.innerHTML = "";
      TEAM.forEach((o, i) => {
        const s0 = t0 + i * 0.45, p = (t - s0) / 0.6; if (p <= 0) return;
        const tw = t - (s0 + 0.9), w = tw < 0 ? 0 : (Math.floor((tw + i * 0.17) / 0.32) % 2) + 1, waving = tw >= 0 && Math.floor(tw / 2.6) % 2 === 0;
        const f = frames[i][waving ? w : 0], n = Math.floor(Math.min(1, p) * 64), bob = waving && w === 1 ? -1 : 0;
        for (let y = 0; y < 24; y++) for (let x = 0; x < 24; x++) {
          const c = f[y][x]; if (!c) continue; const q = Math.floor(y / 3) * 8 + Math.floor(x / 3); if (q >= n) continue;
          const r = document.createElementNS("http://www.w3.org/2000/svg", "rect");
          r.setAttribute("x", x0 + i * 30 * cell + x * cell); r.setAttribute("y", y0 + (y + bob) * cell); r.setAttribute("width", cell + 0.2); r.setAttribute("height", cell + 0.2); r.setAttribute("fill", c); G.appendChild(r);
        }
      });
    }, tEnd);
  }
  window.ANIM = { end: END, set(k, t) { (S[k] || []).forEach((f) => f(t)); }, init(cues) {
    // 1 · title: the sprite wall fills in as a diagonal wave
    spriteIn(1, imgsOf(1, /cover_wall/), 0.15, 3.0, { td: 0.4, random: 1, pre: 0.3 });
    // 2 · since MP2: generations fill in top to bottom (Mosaic 1 row first); the headline numbers count up
    spriteIn(2, imgsOf(2, /progress/), 0.2, 3.2, { td: 0.35 });
    countUp(2, [...slides[1].querySelectorAll(".now")], 0.8, 2.6);
    // 3 · seven generations, one at a time at the narration cues (cues[3] = 7 start times)
    (() => {
      const sl = slides[2], s = sl.querySelector("svg"), W = 194, G = 13, c = cues[3] || [0.2, 0.9, 1.6, 4, 8, 12, 15];
      const cards = [...s.querySelectorAll("rect")].filter((r) => +r.getAttribute("width") === W && +r.getAttribute("height") === 404).sort((a, b) => a.getAttribute("x") - b.getAttribute("x"));
      const imgs = [1, 2, 3, 4, 5, 6, 7].map((i) => imgsOf(3, new RegExp(`gen_${i}\\.png`))[0]), tl = imgs.map(tiles);
      const inCard = (i) => (r) => { const x = +r.getAttribute("x"); return x >= i * (W + G) && x < i * (W + G) + W; };
      const bars = cards.map((_, i) => barsOf(3, inCard(i)).map((r) => ({ r, w: +r.getAttribute("width"), L: labelsNear(3, r) })));
      const td = (i) => (i < 3 ? 0.45 : 0.8);
      add(3, (t) => {
        let cur = -1; c.forEach((ci, i) => { if (t >= ci) cur = i; });
        cards.forEach((r, i) => { r.setAttribute("stroke", i === cur ? ACC : LINE); r.setAttribute("stroke-width", i === cur ? 2 : 1); });
        tl.forEach((x, i) => x.draw(() => (t - c[i]) / td(i)));
        bars.forEach((B, i) => B.forEach((b) => { const u = (t - c[i] - td(i) * 0.6) / 0.6; b.r.setAttribute("width", b.w * ease(u)); b.L.forEach((l) => l.style.opacity = clamp((u - 0.6) / 0.4)); }));
      }, c[6] + 1.6);
    })();
    // 4 · training: teacher drawings, then the student's, then the size grid; the review bars grow
    spriteIn(4, imgsOf(4, /kd_teacher/), 0.2, 1.4, { td: 0.35 });
    spriteIn(4, imgsOf(4, /kd_student/), 1.2, 2.4, { td: 0.35 });
    spriteIn(4, imgsOf(4, /sizewords/), 2.0, 3.8, { td: 0.3 });
    barsIn(4, barsOf(4), 0.8, 3.0);
    // 6 · compiler: both bar charts grow, top to bottom
    barsIn(6, barsOf(6), 0.2, 2.6);
    // 7 · judging: the blind rows A, B, C fill in; the vision-test sprites; the headline numbers count up
    spriteIn(7, imgsOf(7, /blind_/), 0.3, 2.6, { td: 0.3, order: (a) => a.I * 1e5 + a.X });
    spriteIn(7, imgsOf(7, /vlm_/), 2.2, 3.2, { td: 0.6 });
    countUp(7, [...slides[6].querySelectorAll(".now")], 0.8, 2.4);
    // 8 · gallery: the figures fill in before the bank clip cuts in
    spriteIn(8, imgsOf(8, /gallery_(hist|unseen|wall)/), 0.2, 3.4, { td: 0.35, random: 1, pre: 0.2 });
    // 9 · critiques: the seeds strip fills in; bars grow (the Studio clip is laid over by the video build)
    spriteIn(9, imgsOf(9, /crit_seeds/), 0.3, 2.2, { td: 0.3 });
    barsIn(9, barsOf(9), 0.4, 2.0);
    // 10 · how we worked: the crabs fill in stage by stage, left to right
    spriteIn(10, imgsOf(10, /kd_crab/), 0.2, 3.2, { td: 0.35, order: (a) => a.X * 10 + a.Y });
    // 11 · use of AI: tiny sprites, CLIP bars, the loss curve draws itself, then the snakes
    spriteIn(11, imgsOf(11, /tiny_m/), 0.2, 1.8, { td: 0.35, random: 1 });
    barsIn(11, barsOf(11), 1.0, 2.0);
    (() => {
      const s = slides[10].querySelector("svg"), p = [...s.querySelectorAll("path")].find((q) => (q.getAttribute("stroke") || "").toLowerCase() === RED && (q.getAttribute("d") || "").length > 60);
      if (!p) return; const L = p.getTotalLength(), dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      dot.setAttribute("r", 4.5); dot.setAttribute("fill", RED); s.appendChild(dot); p.style.strokeDasharray = L;
      const lbl = [...s.querySelectorAll("text")].filter((x) => /2\.635|lowest/.test(x.textContent));
      add(11, (t) => { const u = ease((t - 1.6) / 2.0), q = p.getPointAtLength(L * u); p.style.strokeDashoffset = L * (1 - u);
        dot.setAttribute("cx", q.x); dot.setAttribute("cy", q.y); dot.style.opacity = u > 0 ? 1 : 0;
        lbl.forEach((x) => x.style.opacity = /lowest/.test(x.textContent) ? clamp((u - 0.3) / 0.15) : clamp((u - 0.92) / 0.08)); }, 3.7);
    })();
    spriteIn(11, imgsOf(11, /teacher_snake/), 3.0, 4.0, { td: 0.35 });
    // 12 · lessons: the three small charts grow
    barsIn(12, barsOf(12), 0.3, 2.4);
    return END;
  } };
})();
