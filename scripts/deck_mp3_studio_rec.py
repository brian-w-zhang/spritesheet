"""Studio step-through recording for the MP3 video (critiques slide): the live Mosaic 7 sheet, "cute jellyfish" seed 1,
with the Studio step cell (Prompt!B38, D-72) typed from 1 to 64. Every frame is a screenshot of the real sheet (view-only
link, headless Chrome) cropped to the same region as docs/slides/mp3/img/studio_crit.png, so the clip can sit exactly on
top of that image in the video. Restores the step afterwards.

  uv run --with playwright --with numpy python scripts/deck_mp3_studio_rec.py → docs/slides/mp3/img/studio_steps/
  (then: ffmpeg builds studio_steps.mp4; see the bottom of this file)
"""
import io, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

from spritesheet.pixcell import sheets  # noqa: E402

OUT = os.path.join(ROOT, "docs", "slides", "mp3", "img", "studio_steps")
SHEET, PROMPT_GID = "v3", 1163932456
CLIP = dict(x=367, y=230, width=1100, height=423)        # CSS px at 100% zoom; template-matched to studio_crit.png
DSF = 2
STEPS = range(1, 65)
FPS_STEP = 8                                             # steps per second in the clip

cl = sheets.Client(SHEET)
inputs = cl.call("GET", "/values/'Prompt'!B2:B3")["values"]
assert inputs == [["cute jellyfish"], ["1"]], f"sheet is on {inputs}, not cute jellyfish seed 1"
orig = cl.call("GET", "/values/'Prompt'!B38")["values"][0][0]
sid = json.load(open(os.path.expanduser("~/.config/spritesheet/config.json")))["sheet_ids"][SHEET]
os.makedirs(OUT, exist_ok=True)
last_write = 0.0

def set_step(k):
    global last_write
    time.sleep(max(0.0, 1.05 - (time.time() - last_write)))          # stay under 60 writes a minute
    cl.values_batch_update([{"range": "'Prompt'!B38", "values": [[k]]}], "USER_ENTERED"); last_write = time.time()
    for _ in range(120):
        if cl.call("GET", "/values/'Studio'!A1")["values"][0][0] == str(k): return
        time.sleep(0.5)
    raise RuntimeError(f"step {k}: Studio!A1 never caught up")

try:
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome", headless=True)
        pg = br.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=DSF)
        pg.goto(f"https://docs.google.com/spreadsheets/d/{sid}/edit#gid={PROMPT_GID}", wait_until="domcontentloaded")
        time.sleep(12)
        shot = lambda: np.asarray(Image.open(io.BytesIO(pg.screenshot(clip=CLIP))).convert("RGB"))
        prev = shot()
        for k in STEPS:
            set_step(k)
            t0, a = time.time(), None
            while time.time() - t0 < 40:               # the view-only page updates on its own; wait until it settles
                time.sleep(0.6)
                b = shot()
                if a is not None and np.array_equal(a, b) and (k == int(orig) or not np.array_equal(b, prev)): break
                a = b
            else:
                print(f"step {k}: view did not settle, keeping the last frame", flush=True)
            Image.fromarray(b).save(os.path.join(OUT, f"s{k:02d}.png")); prev = b
            print(f"step {k} ({time.time() - t0:.1f} s)", flush=True)
        br.close()
finally:
    set_step(int(orig))
    print("restored step", orig)

# clip: each step held 1/FPS_STEP s, the last step held 1.5 s
mp4 = os.path.join(ROOT, "docs", "slides", "mp3", "img", "studio_steps.mp4")
subprocess.run([os.environ.get("FFMPEG", "ffmpeg"), "-y", "-loglevel", "error", "-framerate", str(FPS_STEP), "-i", os.path.join(OUT, "s%02d.png"),
                "-vf", f"tpad=stop_mode=clone:stop_duration=1.5,fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", mp4], check=True)
print("wrote", mp4)
