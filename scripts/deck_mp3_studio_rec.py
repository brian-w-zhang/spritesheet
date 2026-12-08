"""Studio step-through recordings for the MP3 video, from the live Mosaic 7 sheet. For one prompt and seed, the Studio step
cell (Prompt!B38, D-72) is typed from 1 to 64; after each step the sheet's own Studio!A1 must read the new step, then a
screenshot of the real sheet (view-only link, headless Chrome) is taken once the view stops changing. Frames are the Studio
region (sprite, attention overlay, top-5 shapes, certainty bars), the same crop as docs/slides/mp3/img/studio_crit.png.
If the sheet is on another prompt it is set first (waiting until Pixels is stable), and the sheet's prompt, seed and step
are restored afterwards. Writes stay under 60 a minute.

  uv run --with playwright python scripts/deck_mp3_studio_rec.py --prompt "cute jellyfish" --seed 1 --out docs/slides/mp3/img/studio_steps
  uv run --with playwright python scripts/deck_mp3_studio_rec.py --prompt "a red mushroom" --seed 3 --out docs/slides/mp3/img/mush_steps
Each run also writes <out>.mp4 (8 steps a second, last step held 1.5 s).
"""
import argparse, io, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

from spritesheet.pixcell import gates as G, sheets  # noqa: E402

SHEET, PROMPT_GID, MODEL = "v3", 1163932456, "artifacts/model/v4s_kd256mtl_sheet_mm"
CLIP = dict(x=367, y=230, width=1100, height=423)        # CSS px at 100% zoom; template-matched to studio_crit.png
DSF, FPS_STEP = 2, 8

ap = argparse.ArgumentParser()
ap.add_argument("--prompt", default="cute jellyfish"); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", default=os.path.join(ROOT, "docs", "slides", "mp3", "img", "studio_steps"))
a = ap.parse_args()

cl = sheets.Client(SHEET)
orig_in = [r[0] for r in cl.call("GET", "/values/'Prompt'!B2:B3")["values"]]
orig_step = cl.call("GET", "/values/'Prompt'!B38")["values"][0][0]
sid = json.load(open(os.path.expanduser("~/.config/spritesheet/config.json")))["sheet_ids"][SHEET]
os.makedirs(a.out, exist_ok=True)
last_write = 0.0
wb = None

def pace():
    global last_write
    time.sleep(max(0.0, 1.05 - (time.time() - last_write))); last_write = time.time()

def set_inputs(prompt, seed):
    global wb
    if wb is None:
        w, cfg, vocab, pal, _ = G.load_model(os.path.join(ROOT, MODEL)); wb = G.compile_any(w, cfg, vocab, pal, render=True)
    pace(); t0 = time.time(); sheets.set_prompt_and_read(prompt, seed, cl, wb, timeout=1800)
    print(f"inputs set to {prompt!r} seed {seed} ({time.time() - t0:.0f} s)", flush=True)

def set_step(k):
    pace(); cl.values_batch_update([{"range": "'Prompt'!B38", "values": [[k]]}], "USER_ENTERED")
    for _ in range(240):
        if cl.call("GET", "/values/'Studio'!A1")["values"][0][0] == str(k): return
        time.sleep(0.5)
    raise RuntimeError(f"step {k}: Studio!A1 never caught up")

try:
    if orig_in != [a.prompt, str(a.seed)]: set_inputs(a.prompt, a.seed)
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome", headless=True)
        pg = br.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=DSF)
        pg.goto(f"https://docs.google.com/spreadsheets/d/{sid}/edit#gid={PROMPT_GID}", wait_until="domcontentloaded")
        time.sleep(12)
        shot = lambda: np.asarray(Image.open(io.BytesIO(pg.screenshot(clip=CLIP))).convert("RGB"))
        prev = shot()
        for k in range(1, 65):
            set_step(k)
            t0, cur = time.time(), None
            while time.time() - t0 < 60:              # the view-only page updates by itself; wait until it settles
                time.sleep(0.6)
                b = shot()
                if cur is not None and np.array_equal(cur, b) and not np.array_equal(b, prev): break
                cur = b
            else:
                print(f"step {k}: view did not change/settle within 60 s; kept the last frame", flush=True)
            Image.fromarray(b).save(os.path.join(a.out, f"s{k:02d}.png")); prev = b
            print(f"step {k} ({time.time() - t0:.1f} s)", flush=True)
        br.close()
finally:
    if orig_in != [a.prompt, str(a.seed)]: set_inputs(orig_in[0], int(float(orig_in[1])))
    set_step(int(orig_step)); print("restored", orig_in, "step", orig_step)

subprocess.run([os.environ.get("FFMPEG", "ffmpeg"), "-y", "-loglevel", "error", "-framerate", str(FPS_STEP), "-i", os.path.join(a.out, "s%02d.png"),
                "-vf", "tpad=stop_mode=clone:stop_duration=1.5,fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-crf", "16", a.out.rstrip("/") + ".mp4"], check=True)
print("wrote", a.out.rstrip("/") + ".mp4")
