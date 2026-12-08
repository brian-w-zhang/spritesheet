"""Screen recording of the real bank atlas page for the MP3 video (gallery slide), frame by frame with a scripted camera.

All 13 models are switched on. The camera starts on "earth golem", pans right along the golem row for a few blocks,
then zooms out until the whole bank is in view. Needs the bank site running locally (npx next dev -p 3123 in
tools/bank-site) and Google Chrome.

  uv run --with playwright --with imageio-ffmpeg python scripts/deck_mp3_bankrec.py → docs/slides/mp3/img/bank_zoom.mp4
"""
import math, os, subprocess, sys

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "slides", "mp3", "img", "bank_zoom.mp4")
URL = os.environ.get("BANK_URL", "http://localhost:3123/atlas")
A = sys.argv[1] if len(sys.argv) > 1 else "earth golem"
PAN_BLOCKS = 4                              # blocks covered by the pan before the zoom-out takes over
W, H, FPS = 1920, 1080, 30
S_PAN = 52                                   # pixels per atlas cell while panning (model names show from 40)
T = dict(hold0=0.3, ramp=1.0, pan=4.0, drift0=2.8, drift=2.0, zoom0=4.2, zoom=5.8, end=11.0)   # s; ~10 s of narration after the cue
DRIFT_ROWS = 1.2                            # prompt-block rows the camera drifts down while the pan slows into the zoom
FF = os.environ.get("FFMPEG", "ffmpeg")
SKIP = {"v4skd256mb"}                       # Mosaic 8 stays out of the MP3 presentation (bank only)

def ease(u): return u * u * (3 - 2 * u)

with sync_playwright() as p:
    br = p.chromium.launch(channel="chrome", headless=True, args=["--use-angle=metal", "--enable-gpu"])
    pg = br.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
    pg.goto(URL, wait_until="networkidle")
    pg.wait_for_function("window.__atlas && window.__atlas.meta && window.__atlas.L.secs.length > 0", timeout=120_000)
    order = pg.evaluate("Object.keys(window.__atlas.meta.models)")
    # switch every model on (the chips are labelled M1, M4 Large, ...): click the ones not yet selected
    order = [k for k in order if k not in SKIP]
    for k in order:
        lab = pg.evaluate(f"window.__atlas.meta.models['{k}'].label").replace("Mosaic ", "M")
        on = pg.evaluate(f"window.__atlas.L.secs.some(s => s.kind === 'sprite' && s.models.includes('{k}'))")
        if not on:
            pg.get_by_role("button", name=lab, exact=True).click()
            pg.wait_for_function(f"window.__atlas.L.secs.some(s => s.kind === 'sprite' && s.models.includes('{k}')) && window.__atlas.data['{k}']", timeout=120_000)
    n = pg.evaluate("window.__atlas.L.secs.find(s => s.kind === 'sprite').models.length")
    print("models on:", n, flush=True)
    pg.add_style_tag(content="nextjs-portal { display: none !important; }")   # the dev-server badge
    pg.evaluate("""(skip) => { const L = skip.map(k => window.__atlas.meta.models[k].label.replace('Mosaic ', 'M'));
      document.querySelectorAll('button').forEach(b => { if (L.includes(b.textContent.trim())) b.style.display = 'none'; }); }""", list(SKIP))
    pg.mouse.move(W - 2, H - 2)              # keep the hover highlight out of frame
    geo = pg.evaluate("""(a) => {
      const S = window.__atlas, ps = S.meta.prompts, LEFT = 10;
      const at = (q) => { const i = ps.findIndex(p => p.prompt === q);
        for (const s of S.L.secs) { const k = s.idx.indexOf(i); if (s.kind === 'sprite' && k >= 0)
          return { x: s.x0 + LEFT + (k % s.per) * s.sx, y: s.yb + Math.floor(k / s.per) * s.sy, sx: s.sx, sy: s.sy }; } };
      const wrap = document.querySelector('canvas').parentElement.getBoundingClientRect();
      return { a: at(a), W: S.L.W, H: S.L.H, vw: wrap.width, vh: wrap.height };
    }""", A)
    a, vw, vh = geo["a"], geo["vw"], geo["vh"]
    print(f"view {vw:.0f}x{vh:.0f}, map {geo['W']}x{geo['H']} cells, pan {PAN_BLOCKS} blocks", flush=True)
    # camera in (centre x, centre y, scale): the pan keeps a block's left edge near the left of the frame
    cy = a["y"] + a["sy"] / 2
    c0 = (a["x"] - 3 + vw / 2 / S_PAN, cy)
    sf = min(vw / geo["W"], vh / geo["H"]) * 0.97
    c2 = (geo["W"] / 2, geo["H"] / 2)
    t5 = T["end"]
    # pan: eases in over `ramp` seconds, then keeps a steady speed and never stops; the zoom-out starts while it is
    # still moving, so the two blend into one move
    V = PAN_BLOCKS * a["sx"] / (T["pan"] - T["ramp"] / 2)        # cells per second once up to speed
    def panx(t):
        d = max(0.0, t - T["hold0"]); R = T["ramp"]
        return c0[0] + (V * d * d / (2 * R) if d < R else V * (d - R / 2))

    def cam(t):
        u = ease(min(1, max(0, (t - T["zoom0"]) / T["zoom"])))
        s = math.exp(math.log(S_PAN) * (1 - u) + math.log(sf) * u)
        v = (S_PAN / s - 1) / (S_PAN / sf - 1)                   # centre moves in step with the zoom, in screen terms
        x = panx(t)
        dy = DRIFT_ROWS * a["sy"] * ease(min(1, max(0, (t - T["drift0"]) / T["drift"])))   # a gentle turn downward
        y = cy + dy
        return (x + (c2[0] - x) * v, y + (c2[1] - y) * v, s)

    ff = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", "-movflags", "+faststart", OUT],
                          stdin=subprocess.PIPE)
    N = int(t5 * FPS)
    for f in range(N):
        x, y, s = cam(f / FPS)
        pg.evaluate("""([x, y, s, vw, vh]) => new Promise(r => { const S = window.__atlas;
          S.anim = null; S.cam = { x: x - vw / 2 / s, y: y - vh / 2 / s, s }; S.dirty = true;
          requestAnimationFrame(() => requestAnimationFrame(r)); })""", [x, y, s, vw, vh])
        ff.stdin.write(pg.screenshot(type="png"))
        if f % 30 == 0: print(f"frame {f}/{N}", flush=True)
    ff.stdin.close(); ff.wait(); br.close()
print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")
