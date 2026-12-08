"""Animated slide 5 ("How Mosaic 7 draws 'a red mushroom'") for the MP3 video, one frame per drawing step.

Frames come from the live-sheet Studio recording made by
  uv run --with playwright python scripts/deck_mp3_studio_rec.py --prompt "red mushroom" --seed 3 --out docs/slides/mp3/img/mush_steps
(the same sprite as the slide's static one, bank "red mushroom" seed 3; checked below, pixel for pixel). For step k the deck
itself (served on :8765) re-renders slide 5 with
  - the Sprite column showing only patches 1..k (the sheet draws in reading order), with patch k outlined;
  - the two rank examples in the "Pick" box replaced by the sheet's own Studio panel for step k: the 5 shapes it weighed
    most and their odds (a crop of the recorded frame, not redrawn).
Output: docs/slides/mp3/img/slide05_anim.mp4 (1920x1080, 8 steps a second, step 64 held 1.5 s; the video loops it).

  uv run --with playwright python scripts/deck_mp3_slide5_anim.py
"""
import base64, io, json, os, subprocess, tempfile, time

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECK = os.path.join(ROOT, "docs", "slides", "mp3")
STEPS = os.path.join(DECK, "img", "mush_steps")
OUT = os.path.join(DECK, "img", "slide05_anim.mp4")
TOP5 = (1300, 38, 2188, 205)      # x0, y0, x1, y1 of "the 5 shapes it weighed most" + odds, in a recorded frame (DSF 2)
SPRITE_L = (0, 38, 626, 616)       # the finished sprite panel (left) in a recorded frame
FPS_STEP, HOLD = 8, 1.5

def png_url(im):
    b = io.BytesIO(); im.save(b, "PNG"); return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

def main():
    frames = [Image.open(os.path.join(STEPS, f"s{k:02d}.png")).convert("RGB") for k in range(1, 65)]
    tmp = tempfile.mkdtemp(prefix="slide5_")
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome", headless=True)
        pg = br.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=1.2)
        pg.goto("http://localhost:8765/index.html", wait_until="networkidle"); time.sleep(2)
        sec = pg.locator("section.slide").nth(4); sec.scroll_into_view_if_needed(); time.sleep(0.3)
        # check: the recorded sprite (step 64, left panel, sampled at cell centres) is the slide's sprite
        sp = pg.evaluate("({g: SP.mush.g, pal: SP.mush.pal})")
        want = np.array([[[int(sp["pal"][v][i:i + 2], 16) for i in (1, 3, 5)] for v in row] for row in sp["g"]])
        L = np.asarray(frames[-1].crop(SPRITE_L)); n = len(sp["g"]); cw, ch = L.shape[1] / n, L.shape[0] / n
        got = np.array([[L[int((r + .5) * ch), int((c + .5) * cw)] for c in range(n)] for r in range(n)])
        bad = int((np.abs(got.astype(int) - want).max(-1) > 6).sum())
        print(f"recorded sprite vs slide sprite: {n * n - bad}/{n * n} pixels equal", flush=True)
        if bad: raise SystemExit("the recording is not the slide's sprite; record 'red mushroom' seed 3")
        pg.evaluate("""() => {
          const s = document.querySelector('#arch svg');
          const G = [...s.querySelectorAll('g')].find(g => (g.getAttribute('transform') || '').startsWith('translate(1100,70)'));
          const bg = SP.mush.pal[SP.mush.g[0][0]], ACC = getComputedStyle(document.documentElement).getPropertyValue('--acc').trim() || '#2f5bd3';
          const px = [...G.querySelectorAll('rect')].filter(r => r.getAttribute('fill') !== 'none');
          px.forEach(r => { r.dataset.fill = r.getAttribute('fill');
            r.dataset.patch = Math.floor(r.getAttribute('y') / 9.5 / 3) * 8 + Math.floor(r.getAttribute('x') / 9.5 / 3); });
          const box = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
          Object.entries({ width: 28.5, height: 28.5, fill: 'none', stroke: ACC, 'stroke-width': 2.5 }).forEach(([k, v]) => box.setAttribute(k, v));
          G.appendChild(box);
          // the two rank examples (and their arrows) sit in x 714..1030, y 158..212 of the Pick box
          [...s.children].forEach(e => { if (e === G) return; const b = e.getBBox();
            if (b.x >= 710 && b.x + b.width <= 1032 && b.y >= 155 && b.y + b.height <= 214) e.style.display = 'none'; });
          const head = [...s.querySelectorAll('text')].find(t => t.textContent.startsWith('THEN 64 SHAPES'));
          const img = document.createElementNS('http://www.w3.org/2000/svg', 'image');
          img.setAttribute('x', 714); img.setAttribute('y', 157); img.setAttribute('width', 300); img.setAttribute('height', 300 * 167 / 888);
          s.appendChild(img);
          window.__step = (k, url) => new Promise(res => {
            px.forEach(r => r.setAttribute('fill', +r.dataset.patch < k ? r.dataset.fill : bg));
            box.setAttribute('x', ((k - 1) % 8) * 28.5); box.setAttribute('y', Math.floor((k - 1) / 8) * 28.5);
            head.textContent = `STEP ${k} OF 64: THE 5 SHAPES IT WEIGHED`;
            img.onload = () => requestAnimationFrame(() => requestAnimationFrame(res)); img.setAttribute('href', url); });
        }""")
        for k in range(1, 65):
            pg.evaluate("([k, u]) => window.__step(k, u)", [k, png_url(frames[k - 1].crop(TOP5))])
            sec.screenshot(path=os.path.join(tmp, f"f{k:02d}.png"))
        br.close()
    subprocess.run([os.environ.get("FFMPEG", "ffmpeg"), "-y", "-loglevel", "error", "-framerate", str(FPS_STEP), "-i", os.path.join(tmp, "f%02d.png"),
                    "-vf", f"tpad=stop_mode=clone:stop_duration={HOLD},fps=30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", OUT], check=True)
    print("wrote", OUT, "| frames in", tmp)

if __name__ == "__main__":
    main()
