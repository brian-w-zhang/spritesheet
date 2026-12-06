"use client";
// The atlas: every sprite in the bank on one zoomable sheet. Each prompt is a block (8 seeds across, one row per model,
// oldest model on top), blocks are grouped into sections (the sheet tabs at the bottom). Sprites stay palette-index
// matrices end to end: each model's gz is inflated into one R8UI texture and a shader looks the colours up, so the GPU
// draws hundreds of thousands of sprites per frame without ever making an image file.
import { useCallback, useEffect, useRef, useState } from "react";

const ORDER = ["v1", "v2", "v3", "v4s", "v4sb", "v4skd", "v4skd192", "v4skd256", "v4skd192m", "v4skd256m", "v4skd256m2",
  "v4skd256mt", "v4skd256mtl"];                         // oldest -> newest, drawn top -> bottom in each block
const DEFAULT = ["v1", "v3", "v4skd256mtl"];            // MP2 start, MP2 demo, MP3 demo
const SEEDS = 8, LEFT = 10, HEAD = 8, GAP = 8;          // label margin (cols), section header (rows), gap between sections

const catTitle = (c) => c.startsWith("v_") ? `${c.slice(2)} variants` : c.replace(/^\d+_/, "").replaceAll("_", " ");
const colName = (c) => { let s = ""; c += 1; while (c > 0) { const m = (c - 1) % 26; s = String.fromCharCode(65 + m) + s; c = Math.floor((c - 1) / 26); } return s; };
const parseRef = (t) => { const m = /^([a-z]{1,3})(\d+)$/i.exec(t.trim()); if (!m) return null;
  let c = 0; for (const ch of m[1].toUpperCase()) c = c * 26 + ch.charCodeAt(0) - 64; return [c - 1, +m[2] - 1]; };
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);

async function inflate(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return new Uint8Array(await new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
}

// ---------------------------------------------------------------- layout: pure function of (prompt sets, model choice)
// Each section is a roughly square "district" of prompt blocks; districts are shelf-packed into a ~16:9 map, so zooming
// all the way out shows the whole bank at once.
function layout(meta, mural, sel) {
  const secs = [];
  const add = (kind, key, title, idx, models, cw) => {
    const sx = SEEDS * cw + 1, sy = 1 + models.length * cw + 1;
    const per = Math.max(4, Math.round(Math.sqrt(idx.length * sy / sx)));
    const rows = Math.ceil(idx.length / per);
    secs.push({ kind, key, title, idx, models, cw, per, sx, sy, w: LEFT + per * sx, h: HEAD + rows * sy });
  };
  let muralDone = !mural;
  const addMural = () => { if (!muralDone) { muralDone = true; add("mural", "mural", "Mural scenes", mural.prompts.map((_, i) => i), mural.order, 4); } };
  if (meta && sel.length) {
    const by = {};
    meta.prompts.forEach((p, i) => (by[p.category] ||= []).push(i));
    const AX = { base: 0, demo: 0, seen: 1, common: 2, colour: 3, material: 4, state: 5, size: 6, pose: 7 };
    const cats = Object.keys(by).sort((a, b) => (a.startsWith("v_") - b.startsWith("v_")) || (a < b ? -1 : 1));
    for (const c of cats) {
      const idx = by[c];
      if (c.startsWith("v_")) idx.sort((a, b) => { const p = meta.prompts[a], q = meta.prompts[b];
        return (p.base || "").localeCompare(q.base || "") || AX[p.axis] - AX[q.axis] || p.prompt.localeCompare(q.prompt); });
      add("sprite", c, catTitle(c), idx, sel, 1);
      if (c === "00_demo") addMural();
    }
  }
  addMural();
  // shelf packing (next fit, tallest first; the first section stays top-left), trying shelf widths for the most
  // compact map close to 16:9
  const pack = (TW, apply) => {
    const order = [secs[0], ...secs.slice(1).sort((a, b) => b.h - a.h)];
    let x = 0, y = 0, shelf = 0, Wt = 0;
    for (const s of order) {
      if (x > 0 && x + s.w > TW) { x = 0; y += shelf + GAP; shelf = 0; }
      if (apply) Object.assign(s, { x0: x, y0: y, x1: x + s.w, yb: y + HEAD, y1: y + s.h });
      x += s.w + GAP; shelf = Math.max(shelf, s.h); Wt = Math.max(Wt, x - GAP);
    }
    return [Wt, y + shelf];
  };
  const maxW = Math.max(...secs.map((s) => s.w)), area = secs.reduce((a, s) => a + (s.w + GAP) * (s.h + GAP), 0);
  let best = maxW, bs = Infinity;
  for (let TW = maxW; TW <= 3 * Math.sqrt(area); TW += 8) {
    const [w, h] = pack(TW, false), sc = w * h * (1 + 2 * Math.abs(Math.log(w / h / 1.6)));
    if (sc < bs) { bs = sc; best = TW; }
  }
  const [Wt, Ht] = pack(best, true);
  return { secs, W: Wt, H: Ht };
}
const blockXY = (s, k) => [s.x0 + LEFT + (k % s.per) * s.sx, s.yb + Math.floor(k / s.per) * s.sy];

// cell -> what is there
function hit(L, cx, cy) {
  const s = L.secs.find((s) => cx >= s.x0 && cx < s.x1 && cy >= s.y0 && cy < s.y1);
  if (!s) return null;
  if (cy < s.yb) return { s, header: true };
  const r = cy - s.yb, br = Math.floor(r / s.sy), wr = r % s.sy, c = cx - s.x0 - LEFT;
  if (c < 0) return { s, margin: true, row: wr - 1 };
  const bc = Math.floor(c / s.sx), wc = c % s.sx, k = br * s.per + bc;
  if (k >= s.idx.length) return { s };
  const out = { s, k, i: s.idx[k] };
  if (wr === 0) return { ...out, label: true };
  const mi = Math.floor((wr - 1) / s.cw), seed = Math.floor(wc / s.cw);
  if (mi >= s.models.length || seed >= SEEDS) return out;
  return { ...out, model: s.models[mi], seed, j: s.idx[k] * SEEDS + seed };
}

// ---------------------------------------------------------------- WebGL
const VS = `#version 300 es
in vec2 a_c; in vec4 a_i;
uniform vec2 u_cam, u_vp; uniform float u_s, u_ins, u_dpr;
out vec2 v_uv; flat out int v_j; out float v_px;
void main(){
  float sz=a_i.z, ins=u_ins*sz;
  vec2 w=a_i.xy+ins+a_c*(sz-2.0*ins);
  vec2 p=(w-u_cam)*u_s;
  gl_Position=vec4(p.x/u_vp.x*2.0-1.0, 1.0-p.y/u_vp.y*2.0, 0.0, 1.0);
  v_uv=a_c; v_j=int(a_i.w+0.5); v_px=(sz-2.0*ins)*u_s*u_dpr;
}`;
const FS = `#version 300 es
precision highp float; precision highp int; precision highp usampler2D;
uniform usampler2D u_tex; uniform vec3 u_pal[128]; uniform int u_n, u_cols;
in vec2 v_uv; flat in int v_j; in float v_px; out vec4 o;
vec3 at(ivec2 b, vec2 uv){ ivec2 t=clamp(ivec2(floor(uv*float(u_n))), ivec2(0), ivec2(u_n-1));
  return u_pal[int(texelFetch(u_tex, b+t, 0).r)]; }
void main(){
  ivec2 b=ivec2((v_j%u_cols)*u_n, (v_j/u_cols)*u_n);
  float f=float(u_n)/max(v_px,1e-3);
  if(f<=1.0){ o=vec4(at(b,v_uv),1.0); return; }
  int k=int(min(ceil(f),4.0)); vec3 acc=vec3(0.0); float d=1.0/v_px;   // box-filter the footprint: no shimmer when far out
  for(int a=0;a<4;a++){ if(a>=k) break; for(int c=0;c<4;c++){ if(c>=k) break;
    acc+=at(b, v_uv+((vec2(float(a),float(c))+0.5)/float(k)-0.5)*d); } }
  o=vec4(acc/float(k*k),1.0);
}`;
const GVS = `#version 300 es
in vec2 a_c; void main(){ gl_Position=vec4(a_c*2.0-1.0,0.0,1.0); }`;
const GFS = `#version 300 es
precision highp float; uniform vec2 u_cam; uniform float u_s, u_dpr, u_vh; uniform float u_a; out vec4 o;
void main(){ vec2 p=vec2(gl_FragCoord.x, u_vh-gl_FragCoord.y)/u_dpr; vec2 w=p/u_s+u_cam;
  vec2 g=abs(fract(w+0.5)-0.5)*u_s; float l=step(min(g.x,g.y),0.5);
  o=vec4(0.89,0.875,0.91,1.0)*l*u_a + vec4(1.0)*(1.0-l*u_a); }`;

function prog(gl, vs, fs) {
  const p = gl.createProgram();
  for (const [t, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}

// one R8UI atlas texture per model: sprite j sits at ((j % cols) * n, floor(j / cols) * n)
function uploadModel(gl, px, n, count) {
  const cols = Math.ceil(Math.sqrt(count)), rows = Math.ceil(count / cols);
  const w = cols * n, h = rows * n, buf = new Uint8Array(w * h);
  for (let j = 0; j < count; j++) {
    const ox = (j % cols) * n, oy = Math.floor(j / cols) * n, src = j * n * n;
    for (let y = 0; y < n; y++) buf.set(px.subarray(src + y * n, src + y * n + n), (oy + y) * w + ox);
  }
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8UI, w, h, 0, gl.RED_INTEGER, gl.UNSIGNED_BYTE, buf);
  for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
  return { tex: t, cols };
}

// ---------------------------------------------------------------- component
export default function Atlas() {
  const wrap = useRef(null), glc = useRef(null), ovc = useRef(null), mini = useRef(null);
  const st = useRef({ cam: { x: -2, y: -2, s: 6 }, L: { secs: [], H: 0 }, gpu: {}, data: {}, dirty: true, hover: null, anim: null });
  const [meta, setMeta] = useState(null);
  const [mural, setMural] = useState(null);
  const [sel, setSel] = useState(DEFAULT);
  const [loaded, setLoaded] = useState({});
  const [status, setStatus] = useState("Loading the bank…");
  const [hover, setHover] = useState(null);
  const [pick, setPick] = useState(null);
  const [q, setQ] = useState(null);           // name-box text while editing (null = show the cell ref)
  const [zoom, setZoom] = useState(6);
  const [cur, setCur] = useState("");
  const [err, setErr] = useState(null);
  const [, setLv] = useState(0);              // bumped when the layout changes, so the tabs re-render

  const kick = useCallback(() => { st.current.dirty = true; }, []);
  st.current.meta = meta; st.current.mural = mural;
  if (typeof window !== "undefined") window.__atlas = st.current;      // the render loop reads these (it is set up once)
  const label = (k) => { const { meta, mural } = st.current; return k in (meta?.models || {}) ? meta.models[k].label : mural?.models[k]?.label || k; };

  // ---- data
  useEffect(() => {
    (async () => {
      const m = await (await fetch("/data/meta.json")).json();
      setMeta(m);
      try { const r = await fetch("/data/mural/meta.json"); if (r.ok) setMural(await r.json()); } catch {}
    })().catch((e) => setErr(`Could not load the bank: ${e.message}`));
  }, []);

  const ensure = useCallback(async (keys, coll) => {
    const S = st.current;
    for (const k of keys) {
      if (S.data[k]) continue;
      S.data[k] = "loading";
      const m = coll.models[k];
      setStatus(`Loading ${m.label}…`);
      const px = await inflate(coll.base + `sprites_${k}.gz`);
      const gl = S.gl;
      const count = px.length / (m.n * m.n);
      const { tex, cols } = uploadModel(gl, px, m.n, count);
      const pal = new Float32Array(128 * 3);
      m.palette.forEach((h, i) => pal.set(hex(h), i * 3));
      S.data[k] = { px, n: m.n, cols, tex, pal, rgb: m.palette, count };
      S.dirty = true;
      setLoaded((o) => ({ ...o, [k]: true }));
    }
    setStatus("");
  }, []);

  // ---- GL init
  useEffect(() => {
    const S = st.current, gl = glc.current.getContext("webgl2", { antialias: false, alpha: false });
    if (!gl) { setErr("This page needs WebGL 2."); return; }
    S.gl = gl;
    S.p = prog(gl, VS, FS); S.pg = prog(gl, GVS, GFS);
    S.quad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, S.quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
    S.loc = Object.fromEntries(["u_cam", "u_vp", "u_s", "u_ins", "u_dpr", "u_tex", "u_pal", "u_n", "u_cols"].map((u) => [u, gl.getUniformLocation(S.p, u)]));
    S.gloc = Object.fromEntries(["u_cam", "u_s", "u_dpr", "u_vh", "u_a"].map((u) => [u, gl.getUniformLocation(S.pg, u)]));
  }, []);

  useEffect(() => { if (meta) ensure(sel, { models: meta.models, base: "/data/" }).catch((e) => setErr(e.message)); }, [meta, sel, ensure]);
  useEffect(() => { if (mural) ensure(mural.order, { models: mural.models, base: "/data/mural/" }).catch((e) => setErr(e.message)); }, [mural, ensure]);

  // ---- layout + instance buffers (rebuilt when the model choice changes; keeps the centre prompt in place)
  useEffect(() => {
    const S = st.current, gl = S.gl;
    if (!gl || !meta) return;
    const order = ORDER.filter((k) => sel.includes(k));
    const vw = wrap.current.clientWidth, vh = wrap.current.clientHeight;
    const centre = S.L.secs.length ? hit(S.L, Math.floor(S.cam.x + vw / 2 / S.cam.s), Math.floor(S.cam.y + vh / 2 / S.cam.s)) : null;
    const L = layout(meta, mural, order);
    const inst = {};
    for (const s of L.secs) s.idx.forEach((i, k) => {
      const [bx, by] = blockXY(s, k);
      s.models.forEach((m, mi) => { (inst[m] ||= []);
        for (let sd = 0; sd < SEEDS; sd++) inst[m].push(bx + sd * s.cw, by + 1 + mi * s.cw, s.cw, i * SEEDS + sd); });
    });
    for (const b of Object.values(S.bufs || {})) gl.deleteBuffer(b.buf);
    S.bufs = {};
    for (const [m, a] of Object.entries(inst)) {
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(a), gl.STATIC_DRAW);
      S.bufs[m] = { buf, count: a.length / 4 };
    }
    S.L = L; setLv((v) => v + 1);
    if (centre?.i != null) {   // re-centre on the same prompt block after the layout changed
      const s = L.secs.find((x) => x.key === centre.s.key), k = s?.idx.indexOf(centre.i);
      if (s && k >= 0) { const [bx, by] = blockXY(s, k); S.cam.x = bx + 4 - vw / 2 / S.cam.s; S.cam.y = by + s.sy / 2 - vh / 2 / S.cam.s; }
    } else if (!S.placed) {    // first view: the first section, fitted to the width
      S.placed = true;
      const hash = new URLSearchParams(location.hash.slice(1));
      if (hash.get("x")) Object.assign(S.cam, { x: +hash.get("x"), y: +hash.get("y"), s: +hash.get("s") });
      else { const f = L.secs[0]; S.cam.s = Math.min((vw - 80) / f.w, (vh - 60) / f.h, 24); S.cam.x = f.x0 - 56 / S.cam.s; S.cam.y = f.y0 - 30 / S.cam.s; }
      if (hash.get("q")) setTimeout(() => go(hash.get("q")), 50);
    }
    kick();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [meta, mural, sel, kick]);

  // ---- render loop
  useEffect(() => {
    let raf;
    const S = st.current;
    const frame = (t) => {
      raf = requestAnimationFrame(frame);
      if (S.anim) { const a = S.anim, u = Math.min(1, (t - (a.t0 ??= t)) / a.ms);
        const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
        const ls = Math.log(a.a.s) * (1 - e) + Math.log(a.b.s) * e - a.dip * Math.sin(Math.PI * e);
        const s = Math.exp(ls), vw = a.vw / 2, vh = a.vh / 2;
        const cx = (a.a.x + vw / a.a.s) * (1 - e) + (a.b.x + vw / a.b.s) * e, cy = (a.a.y + vh / a.a.s) * (1 - e) + (a.b.y + vh / a.b.s) * e;
        S.cam = { x: cx - vw / s, y: cy - vh / s, s }; S.dirty = true; if (u >= 1) S.anim = null; }
      if (!S.dirty || !S.gl) return;
      S.dirty = false;
      draw();
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function draw() {
    const S = st.current, gl = S.gl, dpr = Math.min(2, window.devicePixelRatio || 1);
    const el = wrap.current, vw = el.clientWidth, vh = el.clientHeight;
    for (const c of [glc.current, ovc.current]) if (c.width !== Math.round(vw * dpr) || c.height !== Math.round(vh * dpr)) {
      c.width = Math.round(vw * dpr); c.height = Math.round(vh * dpr); }
    const { cam } = S;
    gl.viewport(0, 0, glc.current.width, glc.current.height);
    // background + cell grid (fades in as cells get big enough to read)
    gl.useProgram(S.pg);
    gl.uniform2f(S.gloc.u_cam, cam.x, cam.y); gl.uniform1f(S.gloc.u_s, cam.s); gl.uniform1f(S.gloc.u_dpr, dpr);
    gl.uniform1f(S.gloc.u_vh, glc.current.height); gl.uniform1f(S.gloc.u_a, Math.max(0, Math.min(1, (cam.s - 5) / 10)));
    gl.bindBuffer(gl.ARRAY_BUFFER, S.quad);
    const ag = gl.getAttribLocation(S.pg, "a_c");
    gl.enableVertexAttribArray(ag); gl.vertexAttribPointer(ag, 2, gl.FLOAT, false, 0, 0); gl.vertexAttribDivisor(ag, 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    // sprites: one instanced draw per model
    gl.useProgram(S.p);
    const l = S.loc;
    gl.uniform2f(l.u_cam, cam.x, cam.y); gl.uniform2f(l.u_vp, vw, vh); gl.uniform1f(l.u_s, cam.s);
    gl.uniform1f(l.u_ins, cam.s > 10 ? Math.min(0.045, (cam.s - 10) * 0.004) : 0); gl.uniform1f(l.u_dpr, dpr);
    const ac = gl.getAttribLocation(S.p, "a_c"), ai = gl.getAttribLocation(S.p, "a_i");
    for (const [m, b] of Object.entries(S.bufs || {})) {
      const d = S.data[m];
      if (!d || d === "loading") continue;
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, d.tex); gl.uniform1i(l.u_tex, 0);
      gl.uniform3fv(l.u_pal, d.pal); gl.uniform1i(l.u_n, d.n); gl.uniform1i(l.u_cols, d.cols);
      gl.bindBuffer(gl.ARRAY_BUFFER, S.quad);
      gl.enableVertexAttribArray(ac); gl.vertexAttribPointer(ac, 2, gl.FLOAT, false, 0, 0); gl.vertexAttribDivisor(ac, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, b.buf);
      gl.enableVertexAttribArray(ai); gl.vertexAttribPointer(ai, 4, gl.FLOAT, false, 0, 0); gl.vertexAttribDivisor(ai, 1);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, b.count);
    }
    gl.vertexAttribDivisor(ai, 0);
    overlay(vw, vh, dpr);
    minimap();
  }

  // ---- 2D overlay: section titles, prompt labels, model labels, selection, column/row headers
  function overlay(vw, vh, dpr) {
    const S = st.current, c = ovc.current.getContext("2d"), { cam, L, meta, mural } = S;
    if (!S.F) { const cs = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
      S.F = { sans: cs("--sans") || "system-ui, sans-serif", mono: cs("--mono") || "ui-monospace, monospace" }; }
    c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, vw, vh);
    const X = (x) => (x - cam.x) * cam.s, Y = (y) => (y - cam.y) * cam.s;
    const y0 = cam.y, y1 = cam.y + vh / cam.s, x0 = cam.x, x1 = cam.x + vw / cam.s;
    const ink = "#1d1b20", ink3 = "#7a7683";
    for (const s of L.secs) {
      if (s.y1 < y0 || s.y0 > y1 || s.x1 < x0 || s.x0 > x1) continue;
      // section title: in its header rows when close; when far out, a sticky pill over the section so the map stays legible
      const sub = `${s.idx.length.toLocaleString()} prompts × ${SEEDS} seeds × ${s.models.length} models = ${(s.idx.length * SEEDS * s.models.length).toLocaleString()} ${s.kind === "mural" ? "scenes" : "sprites"}`;
      const title = s.title[0].toUpperCase() + s.title.slice(1);
      const tx = Math.max(56, X(s.x0 + LEFT));
      if (HEAD * cam.s >= 44) {
        const fs = Math.min(56, HEAD * cam.s * 0.42);
        c.font = `650 ${fs}px ${S.F.sans}`; c.fillStyle = ink; c.textBaseline = "alphabetic";
        let tt = title; const tw = (s.x1 - s.x0 - LEFT) * cam.s;
        while (tt.length > 4 && c.measureText(tt).width > tw) tt = tt.slice(0, -2);
        c.fillText(tt === title ? tt : tt + "…", tx, Y(s.y0) + HEAD * cam.s * 0.55);
        c.font = `400 ${Math.max(11, fs * 0.32)}px ${S.F.mono}`; c.fillStyle = ink3;
        c.fillText(sub, tx + 2, Y(s.y0) + HEAD * cam.s * 0.82);
      } else if (Y(s.y1) - Y(s.y0) > 26) {
        const ty = Math.min(Math.max(Y(s.y0), 30), Y(s.y1) - 26);
        c.font = `650 14px ${S.F.sans}`; const need = c.measureText(title).width + 20;
        if (X(s.x1) - tx + 4 < need) continue;
        c.font = `650 14px ${S.F.sans}`;
        const t2 = ` ${s.idx.length.toLocaleString()} prompts`, w1 = c.measureText(title).width;
        c.font = `400 12px ${S.F.mono}`; const w2 = c.measureText(t2).width;
        const showN = X(s.x1) - tx + 4 >= w1 + w2 + 20;
        c.fillStyle = "rgba(255,255,255,.92)"; c.strokeStyle = "#cfcbd6"; c.lineWidth = 1;
        c.beginPath(); c.roundRect(tx - 8, ty, w1 + (showN ? w2 : 0) + 20, 24, 5); c.fill(); c.stroke();
        c.fillStyle = ink; c.font = `650 14px ${S.F.sans}`; c.fillText(title, tx + 2, ty + 17);
        if (showN) { c.fillStyle = ink3; c.font = `400 12px ${S.F.mono}`; c.fillText(t2, tx + 2 + w1, ty + 17); }
      }
      if (s.kind === "mural" ? cam.s < 4.5 : cam.s < 6) continue;
      // per block: prompt label; per block row: model labels in the left margin
      const r0 = Math.max(0, Math.floor((y0 - s.yb) / s.sy)), r1 = Math.min(Math.ceil(s.idx.length / s.per), Math.ceil((y1 - s.yb) / s.sy) + 1);
      const lf = Math.max(9, Math.min(15, 0.62 * cam.s * (s.kind === "mural" ? 1.6 : 1)));
      for (let r = r0; r < r1; r++) {
        const by = s.yb + r * s.sy;
        if (cam.s * s.cw >= 12) {
          c.font = `500 ${Math.min(13, Math.max(9, 0.5 * cam.s * s.cw))}px ${S.F.sans}`; c.fillStyle = ink3; c.textAlign = "right";
          s.models.forEach((m, mi) => { const t = label(m);
            if (X(s.x0 + LEFT) - 6 - c.measureText(t).width > 50) c.fillText(t, X(s.x0 + LEFT) - 6, Y(by + 1 + (mi + 0.5) * s.cw) + 4); });
          c.textAlign = "left";
        }
        for (let b = 0; b < s.per; b++) {
          const k = r * s.per + b; if (k >= s.idx.length) break;
          const bx = s.x0 + LEFT + b * s.sx; if (bx + s.sx < x0 || bx > x1) continue;
          const p = s.kind === "mural" ? mural.prompts[s.idx[k]] : meta.prompts[s.idx[k]].prompt;
          if (b > 0 && cam.s >= 40) {   // close up: short model names in the gap column left of each block
            c.font = `500 ${Math.min(12, cam.s * 0.16)}px ${S.F.mono}`; c.fillStyle = ink3; c.textAlign = "right";
            s.models.forEach((m, mi) => c.fillText(label(m).replace("Mosaic ", "M").replace("Mural ", "Mural"), X(bx) - 4, Y(by + 1 + (mi + 0.5) * s.cw) + 4));
            c.textAlign = "left";
          }
          c.font = `600 ${lf}px ${S.F.sans}`; c.fillStyle = ink;
          const maxw = (s.sx - 1) * cam.s;
          let t = p; while (t.length > 3 && c.measureText(t).width > maxw) t = t.slice(0, -2);
          c.fillText(t === p ? t : t + "…", X(bx), Y(by + 0.78));
        }
      }
    }
    // hover + picked cell: the spreadsheet selection
    const box = (h, w, col) => { if (!h) return; c.strokeStyle = col; c.lineWidth = w;
      c.strokeRect(X(h.cx) - w / 2, Y(h.cy) - w / 2, h.size * cam.s + w, h.size * cam.s + w); };
    box(S.hover?.model ? S.hover : null, 1.5, "rgba(45,86,206,.6)");
    box(S.pick, 2.5, "#2d56ce");
    // headers
    const HH = 22, HW = 46;
    c.fillStyle = "#f6f5f8"; c.fillRect(0, 0, vw, HH); c.fillRect(0, 0, HW, vh);
    c.strokeStyle = "#e3e0e8"; c.lineWidth = 1;
    c.beginPath(); c.moveTo(0, HH + 0.5); c.lineTo(vw, HH + 0.5); c.moveTo(HW + 0.5, 0); c.lineTo(HW + 0.5, vh); c.stroke();
    c.font = `400 11px ${S.F.mono}`; c.fillStyle = ink3; c.textAlign = "center"; c.textBaseline = "middle";
    const step = (px) => { for (const s of [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]) if (s * cam.s >= px) return s; return 10000; };
    const sc = step(34), sr = step(18);
    const hc = S.hover?.cx, hr = S.hover?.cy;
    for (let x = Math.floor(x0 / sc) * sc; x < x1; x += sc) { if (x < 0) continue;
      if (sc === 1) { c.beginPath(); c.moveTo(X(x) + 0.5, 0); c.lineTo(X(x) + 0.5, HH); c.stroke(); }
      c.fillStyle = x === hc ? "#2d56ce" : ink3; c.fillText(colName(x), X(x + (sc === 1 ? 0.5 : 0)), HH / 2); }
    for (let y = Math.floor(y0 / sr) * sr; y < y1; y += sr) { if (y < 0) continue;
      if (Y(y) < HH) continue;
      c.fillStyle = y === hr ? "#2d56ce" : ink3; c.fillText(String(y + 1), HW / 2, Y(y + (sr === 1 ? 0.5 : 0))); }
    c.fillStyle = "#f6f5f8"; c.fillRect(0, 0, HW, HH);
    c.textAlign = "left"; c.textBaseline = "alphabetic";
  }

  function minimap() {
    const S = st.current, cv = mini.current; if (!cv || !S.L.H) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1), w = 180, h = Math.min(240, Math.max(60, w * S.L.H / S.L.W));
    if (cv.width !== w * dpr || cv.height !== Math.round(h * dpr)) { cv.width = w * dpr; cv.height = Math.round(h * dpr); cv.style.height = `${h}px`; }
    const c = cv.getContext("2d"), k = Math.min(w / S.L.W, h / S.L.H);
    c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, h);
    S.L.secs.forEach((s, i) => { c.fillStyle = s.kind === "mural" ? "#c9d6f6" : i % 2 ? "#dcd8e2" : "#cfcbd6";
      c.fillRect(s.x0 * k, s.y0 * k, Math.max(1, (s.x1 - s.x0) * k), Math.max(1, (s.y1 - s.y0) * k)); });
    const vw = wrap.current.clientWidth, vh = wrap.current.clientHeight, { cam } = S;
    c.strokeStyle = "#2d56ce"; c.lineWidth = 1.5;
    c.strokeRect(cam.x * k, cam.y * k, Math.max(3, vw / cam.s * k), Math.max(3, vh / cam.s * k));
    S.mk = k;
  }

  // ---- navigation
  const flyTo = useCallback((b, ms = 700) => {
    const S = st.current, vw = wrap.current.clientWidth, vh = wrap.current.clientHeight;
    const a = { ...S.cam }, dist = Math.hypot((b.x - a.x) * a.s, (b.y - a.y) * a.s) / Math.max(vw, vh);
    S.anim = { a, b, ms: Math.min(1400, ms + 120 * Math.log1p(dist)), dip: Math.min(3.5, Math.log1p(dist) * 0.9), vw, vh };
  }, []);
  const view = useCallback((x, y, w, h, maxS = 64) => {   // fit a world rectangle into the area right of / below the headers
    const vw = wrap.current.clientWidth, vh = wrap.current.clientHeight, HW = 46, HH = 22, pad = 16;
    const s = Math.min((vw - HW - 2 * pad) / w, (vh - HH - 2 * pad) / h, maxS);
    flyTo({ x: x + w / 2 - (HW + (vw - HW) / 2) / s, y: y + h / 2 - (HH + (vh - HH) / 2) / s, s });
  }, [flyTo]);
  const goBlock = useCallback((s, k, model, seed) => {
    const [bx, by] = blockXY(s, k);
    view(bx - (s.kind === "mural" ? 2 : 4), by - 1, s.sx + (s.kind === "mural" ? 4 : 8), s.sy + 1);
    if (model != null) st.current.pick = { cx: bx + seed * s.cw, cy: by + 1 + s.models.indexOf(model) * s.cw, size: s.cw };
  }, [view]);
  const go = useCallback((text) => {
    const S = st.current, t = (text || "").trim().toLowerCase(); if (!t) return false;
    const ref = parseRef(t);
    if (ref) { view(ref[0] - 10, ref[1] - 6, 20, 12); S.pick = { cx: ref[0], cy: ref[1], size: 1 }; return true; }
    for (const s of S.L.secs) {
      const names = s.idx.map((i) => (s.kind === "mural" ? mural.prompts[i] : meta.prompts[i].prompt).toLowerCase());
      let k = names.indexOf(t); if (k < 0) k = names.findIndex((n) => n.startsWith(t)); if (k < 0) continue;
      goBlock(s, k); return true;
    }
    for (const s of S.L.secs) { const k = s.idx.findIndex((i) => (s.kind === "mural" ? mural.prompts[i] : meta.prompts[i].prompt).toLowerCase().includes(t));
      if (k >= 0) { goBlock(s, k); return true; } }
    const s = S.L.secs.find((s) => s.title.toLowerCase().includes(t));
    if (s) { view(s.x0, s.y0, s.x1 - s.x0, s.y1 - s.y0); return true; }
    return false;
  }, [meta, mural, view, goBlock]);

  const suggestions = (() => {
    if (q == null || !meta) return [];
    const t = q.trim().toLowerCase(); if (t.length < 2) return [];
    const out = [];
    if (mural) for (const p of mural.prompts) if (p.includes(t) && out.length < 4) out.push({ text: p, kind: "Mural scene" });
    for (const p of meta.prompts) { if (out.length >= 10) break; if (p.prompt.includes(t)) out.push({ text: p.prompt, kind: catTitle(p.category) }); }
    return out;
  })();

  // ---- input: scroll pans, pinch / ctrl / cmd + scroll zooms, drag pans
  useEffect(() => {
    const el = wrap.current, S = st.current;
    const zoomAt = (px, py, f) => { const c = S.cam, s = Math.max(0.12, Math.min(96, c.s * f));
      S.cam = { x: c.x + px / c.s - px / s, y: c.y + py / c.s - py / s, s }; S.anim = null; S.dirty = true; };
    S.zoomMid = (f) => zoomAt(el.clientWidth / 2, el.clientHeight / 2, f);
    const onWheel = (e) => {
      e.preventDefault();
      const r = el.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
      if (e.ctrlKey || e.metaKey || e.deltaMode === 1) zoomAt(px, py, Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0085)));
      else { S.cam.x += e.deltaX / S.cam.s; S.cam.y += e.deltaY / S.cam.s; S.anim = null; S.dirty = true; }
    };
    const ptrs = new Map(); let pinch = null, moved = 0;
    const down = (e) => { el.setPointerCapture(e.pointerId); ptrs.set(e.pointerId, [e.clientX, e.clientY]); moved = 0; S.anim = null;
      if (ptrs.size === 2) { const [a, b] = [...ptrs.values()]; pinch = Math.hypot(a[0] - b[0], a[1] - b[1]); } };
    const move = (e) => {
      const r = el.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
      if (ptrs.has(e.pointerId)) {
        const [lx, ly] = ptrs.get(e.pointerId); ptrs.set(e.pointerId, [e.clientX, e.clientY]);
        if (ptrs.size === 2) { const [a, b] = [...ptrs.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
          zoomAt((a[0] + b[0]) / 2 - r.left, (a[1] + b[1]) / 2 - r.top, d / pinch); pinch = d; return; }
        moved += Math.abs(e.clientX - lx) + Math.abs(e.clientY - ly);
        S.cam.x -= (e.clientX - lx) / S.cam.s; S.cam.y -= (e.clientY - ly) / S.cam.s; S.dirty = true;
        el.style.cursor = "grabbing";
      }
      const cx = Math.floor(S.cam.x + px / S.cam.s), cy = Math.floor(S.cam.y + py / S.cam.s);
      const h = hit(S.L, cx, cy);
      const hv = h?.model ? { ...h, cx: blockXY(h.s, h.k)[0] + h.seed * h.s.cw, cy: blockXY(h.s, h.k)[1] + 1 + h.s.models.indexOf(h.model) * h.s.cw, size: h.s.cw }
        : { cx, cy, ...(h || {}) };
      if (S.hover?.cx !== hv.cx || S.hover?.cy !== hv.cy) { S.hover = hv; setHover(hv); S.dirty = true; }
    };
    const up = (e) => {
      ptrs.delete(e.pointerId); if (ptrs.size < 2) pinch = null; el.style.cursor = "";
      if (moved < 4 && e.button === 0 && S.hover?.model) { S.pick = S.hover; setPick(S.hover); S.dirty = true; }
      else if (moved < 4 && e.button === 0) { S.pick = null; setPick(null); S.dirty = true; }
      saveHash();
    };
    const leave = () => { S.hover = null; setHover(null); S.dirty = true; };
    let ht; const saveHash = () => { clearTimeout(ht); ht = setTimeout(() => {
      const c = S.cam; history.replaceState(null, "", `#x=${c.x.toFixed(1)}&y=${c.y.toFixed(1)}&s=${c.s.toFixed(2)}`); }, 400); };
    const key = (e) => {
      if (e.target.tagName === "INPUT") return;
      const vw = el.clientWidth / 2, vh = el.clientHeight / 2;
      if (e.key === "+" || e.key === "=") zoomAt(vw, vh, 1.4);
      else if (e.key === "-") zoomAt(vw, vh, 1 / 1.4);
      else if (e.key === "0") view(0, 0, S.L.W, S.L.H);
      else if (e.key === "Escape") { S.pick = null; setPick(null); S.dirty = true; }
      else if (e.key === "/") { e.preventDefault(); document.getElementById("namebox")?.focus(); }
      else return;
      saveHash();
    };
    const ro = new ResizeObserver(() => { S.dirty = true; });
    ro.observe(el);
    el.addEventListener("wheel", onWheel, { passive: false });
    el.addEventListener("pointerdown", down); el.addEventListener("pointermove", move);
    el.addEventListener("pointerup", up); el.addEventListener("pointerleave", leave);
    window.addEventListener("keydown", key);
    const tick = setInterval(() => { setZoom(S.cam.s);
      const h = hit(S.L, Math.floor(S.cam.x + el.clientWidth / 2 / S.cam.s), Math.floor(S.cam.y + el.clientHeight / 3 / S.cam.s));
      setCur(h?.s?.key || ""); }, 200);
    return () => { el.removeEventListener("wheel", onWheel); window.removeEventListener("keydown", key); ro.disconnect(); clearInterval(tick); };
  }, [view]);

  // ---- small sprite canvas for the inspector
  const Big = ({ m, j, size }) => {
    const ref = useRef(null);
    useEffect(() => { const d = st.current.data[m]; const c = ref.current; if (!d || d === "loading" || !c) return;
      const n = d.n, ctx = c.getContext("2d"), im = ctx.createImageData(n, n), off = j * n * n;
      for (let i = 0; i < n * n; i++) { const h = d.rgb[d.px[off + i]]; const [r, g, b] = [1, 3, 5].map((o) => parseInt(h.slice(o, o + 2), 16));
        im.data.set([r, g, b, 255], i * 4); }
      ctx.putImageData(im, 0, 0); }, [m, j]);
    const d = st.current.data[m];
    return <canvas ref={ref} width={d?.n || 1} height={d?.n || 1} style={{ width: size, height: size }} className="px" />;
  };

  const fname = (h) => {
    if (!h?.model) return h?.label ? `="${h.s.kind === "mural" ? mural.prompts[h.i] : meta.prompts[h.i].prompt}"` : h?.s ? `=SECTION("${h.s.title}")` : "";
    const p = h.s.kind === "mural" ? mural.prompts[h.i] : meta.prompts[h.i].prompt;
    return `=${h.s.kind === "mural" ? "SCENE" : "SPRITE"}("${p}", ${h.seed + 1}, "${label(h.model)}")`;
  };
  const total = meta ? Object.values(st.current.bufs || {}).reduce((a, b) => a + b.count, 0) : 0;
  const reviewOf = (h) => h?.s?.kind === "sprite" ? meta.review?.[h.model]?.[h.i] : null;
  const pickInfo = pick && meta ? (() => {
    const p = pick.s.kind === "mural" ? mural.prompts[pick.i] : meta.prompts[pick.i];
    return { prompt: typeof p === "string" ? p : p.prompt, p, r: reviewOf(pick) };
  })() : null;

  return (
    <div className="atlas">
      <div className="a-bar">
        <div className="a-name">
          <input id="namebox" aria-label="Name box: type a prompt, a section or a cell like K120" spellCheck={false}
            value={q ?? (hover?.model ? `${colName(hover.cx)}${hover.cy + 1}` : pick ? `${colName(pick.cx)}${pick.cy + 1}` : "Search")}
            onFocus={(e) => { setQ(""); }} onBlur={() => setTimeout(() => setQ(null), 150)}
            onChange={(e) => setQ(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") { if (go(suggestions[0]?.text || q)) { setQ(null); e.target.blur(); } } if (e.key === "Escape") e.target.blur(); }} />
          {suggestions.length > 0 && <ul className="a-sug">{suggestions.map((s) => (
            <li key={s.kind + s.text} onMouseDown={() => { go(s.text); setQ(null); }}><b>{s.text}</b><span>{s.kind}</span></li>))}</ul>}
        </div>
        <span className="a-fx">fx</span>
        <span className="a-f">{hover?.s ? fname(hover) : pick ? fname(pick) : "=ATLAS(every prompt, every seed, every model)   ·   scroll to pan · pinch or ⌘-scroll to zoom · / to search · 0 to see it all"}</span>
        <a className="a-link" href="/">Per-prompt view</a>
      </div>
      <div className="a-main" ref={wrap}>
        <canvas ref={glc} className="a-gl" />
        <canvas ref={ovc} className="a-ov" />
        {(status || err) && <div className="a-status">{err || status}</div>}
        <canvas ref={mini} className="a-mini" style={{ width: 180 }} onClick={(e) => {
          const S = st.current, r = e.currentTarget.getBoundingClientRect(), k = S.mk; if (!k) return;
          const x = (e.clientX - r.left) / k, y = (e.clientY - r.top) / k, vw = wrap.current.clientWidth, vh = wrap.current.clientHeight;
          flyTo({ x: x - vw / 2 / S.cam.s, y: y - vh / 2 / S.cam.s, s: S.cam.s }, 400); }} />
        {pickInfo && <aside className="a-card">
          <button className="x" onClick={() => { st.current.pick = null; setPick(null); kick(); }} aria-label="Close">×</button>
          <Big m={pick.model} j={pick.j} size={pick.s.kind === "mural" ? 288 : 192} />
          <h3>{pickInfo.prompt}</h3>
          <p className="mono">{label(pick.model)} · seed {pick.seed + 1}{pickInfo.p?.n_train != null ? ` · ${pickInfo.p.n_train.toLocaleString()} training captions` : ""}</p>
          {pickInfo.r && <p className="small">Reviewer: <b>{pickInfo.r.verdict}</b>{pickInfo.r.note ? ` · ${pickInfo.r.note}` : ""}</p>}
          <div className="a-strip">{pick.s.models.map((m) => (
            <figure key={m}><Big m={m} j={pick.j} size={pick.s.kind === "mural" ? 96 : 48} /><figcaption>{label(m)}</figcaption></figure>))}</div>
          <p className="small">Same prompt and seed, every model shown{pick.s.kind === "sprite" ? <>. <a href={`/?q=${encodeURIComponent(pickInfo.prompt)}`}>All 8 seeds × all 13 models →</a></> : "."}</p>
        </aside>}
      </div>
      <div className="a-tabs">
        <div className="a-tablist">{st.current.L.secs.map((s) => (
          <button key={s.key} className={cur === s.key ? "on" : ""} onClick={() => { const t = st.current.L.secs.find((x) => x.key === s.key);
            view(t.x0, t.y0, t.x1 - t.x0, Math.min(t.y1 - t.y0, (t.x1 - t.x0) * 0.75), 14); }}>
            {s.title}</button>))}</div>
        <div className="a-models">{meta && ORDER.filter((k) => meta.models[k]).map((k) => (
          <button key={k} className={sel.includes(k) ? "on" : ""} title={meta.models[k].desc} onClick={() =>
            setSel((s) => s.includes(k) ? (s.length > 1 ? s.filter((x) => x !== k) : s) : [...s, k])}>
            {meta.models[k].label.replace("Mosaic ", "M")}{sel.includes(k) && !loaded[k] ? "…" : ""}</button>))}</div>
        <span className="a-count">{total.toLocaleString()} on the sheet</span>
        <div className="a-zoom">
          <button onClick={() => st.current.zoomMid(1 / 1.5)} aria-label="Zoom out">−</button>
          <span>{Math.round(zoom / 24 * 100)}%</span>
          <button onClick={() => st.current.zoomMid(1.5)} aria-label="Zoom in">+</button>
          <button onClick={() => view(0, 0, st.current.L.W, st.current.L.H)} title="See the whole bank (0)">All</button>
        </div>
      </div>
    </div>
  );
}
