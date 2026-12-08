"""Bank zoom-out clip for the MP3 video (gallery slide): start on one prompt drawn by all 13 models (oldest → newest, seed 1),
zoom out and pan across every prompt in the bank.

  uv run --with imageio-ffmpeg python scripts/deck_mp3_bankzoom.py → docs/slides/mp3/img/bank_zoom.mp4

Pixels come from the generation bank (tools/bank-site/public/data), the same sprites the sheet draws. Model output only.
"""
import gzip, json, os, subprocess, sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BANK = os.path.join(ROOT, "tools", "bank-site", "public", "data")
OUT = os.path.join(ROOT, "docs", "slides", "mp3", "img", "bank_zoom.mp4")
START = sys.argv[1] if len(sys.argv) > 1 else "magic golem"
ORDER = ["v1", "v2", "v3", "v4s", "v4sb", "v4skd", "v4skd192", "v4skd256", "v4skd192m", "v4skd256m", "v4skd256m2", "v4skd256mt", "v4skd256mtl"]
SEED = 0                          # seed 1
W, H, FPS, SECS = 1920, 1080, 30, 11.0
S, G, PER = 48, 4, 31             # tile px (24-px sprites ×2 exactly; 32-px sprites ×1.5, box-filtered), gap, prompts per row (~16:9)
BG = np.array([243, 244, 247], np.uint8)

meta = json.load(open(os.path.join(BANK, "meta.json")))
P = len(meta["prompts"]); seeds = len(meta["seeds"]); K = len(ORDER)
idx = {p["prompt"]: i for i, p in enumerate(meta["prompts"])}
C = S + G; BW = K * C + 10        # block = one prompt, 13 tiles, 10 px between blocks
rows = -(-P // PER)
atlas = np.empty((rows * C + G, PER * BW + G, 3), np.uint8); atlas[:] = BG
def pos(i, k):
    r, c = divmod(i, PER); return G + r * C, G + c * BW + k * C
for k, mk in enumerate(ORDER):
    m = meta["models"][mk]; n = m["n"]
    pal = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in m["palette"]], np.uint8)
    px = np.frombuffer(gzip.open(os.path.join(BANK, f"sprites_{mk}.gz")).read(), np.uint8).reshape(-1, n, n)[SEED::seeds][:P]
    rgb = pal[px]                                          # P × n × n × 3
    if n == 24: tiles = rgb.repeat(2, 1).repeat(2, 2)
    else:       # 32 → 96 nearest, then 2×2 box → 48: uniform pixel widths, slight softening
        big = rgb.repeat(3, 1).repeat(3, 2).astype(np.uint16)
        tiles = ((big[:, 0::2, 0::2] + big[:, 1::2, 0::2] + big[:, 0::2, 1::2] + big[:, 1::2, 1::2]) // 4).astype(np.uint8)
    for i in range(P):
        y, x = pos(i, k); atlas[y:y + S, x:x + S] = tiles[i]
    print("placed", m["label"], flush=True)
AH, AW = atlas.shape[:2]
print(f"atlas {AW}x{AH}, {P} prompts x {K} models = {P * K} sprites", flush=True)

# camera keyframes (time s, centre x, centre y, view width): hold on the prompt, zoom out, pan across, then the whole bank
y0, x0 = pos(idx[START], 0)
c0 = (x0 + K * C / 2, y0 + S / 2); w0 = K * C / 0.8
wf = max(AW, AH * W / H) * 1.02
mid = AW * 0.22; my = min(max(c0[1], mid * H / W / 2), AH - mid * H / W / 2)
px0 = min(max(c0[0], mid / 2), AW - mid / 2); px1 = min(px0 + AW * 0.3, AW - mid / 2)
KEYS = [(0.0, *c0, w0), (1.2, *c0, w0), (4.2, px0, my, mid), (7.2, px1, my, mid * 1.15), (9.6, AW / 2, AH / 2, wf), (SECS, AW / 2, AH / 2, wf)]
ease = lambda u: u * u * (3 - 2 * u)
def cam(ts):
    for (t0, x0_, y0_, w0_), (t1, x1_, y1_, w1_) in zip(KEYS, KEYS[1:]):
        if ts <= t1:
            u = ease((ts - t0) / (t1 - t0)) if t1 > t0 else 1
            return x0_ + (x1_ - x0_) * u, y0_ + (y1_ - y0_) * u, w0_ * (w1_ / w0_) ** u
    return KEYS[-1][1:]
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 34)
font2 = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 28)

ff = subprocess.Popen([os.environ.get("FFMPEG", "ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                       "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "slow", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
N = int(SECS * FPS)
for f in range(N):
    ts = f / FPS; t = ts / SECS
    cx, cy, w = cam(ts); h = w * H / W
    x, y = cx - w / 2, cy - h / 2
    # crop with padding, then scale to the frame
    xi, yi, wi, hi = int(np.floor(x)), int(np.floor(y)), int(np.ceil(w)) + 1, int(np.ceil(h)) + 1
    crop = np.empty((hi, wi, 3), np.uint8); crop[:] = BG
    sx0, sy0, sx1, sy1 = max(0, xi), max(0, yi), min(AW, xi + wi), min(AH, yi + hi)
    if sx1 > sx0 and sy1 > sy0: crop[sy0 - yi:sy1 - yi, sx0 - xi:sx1 - xi] = atlas[sy0:sy1, sx0:sx1]
    im = Image.fromarray(crop)
    box = (x - xi, y - yi, x - xi + w, y - yi + h)
    im = im.resize((W, H), Image.NEAREST if w < W else Image.BOX, box=box)
    d = ImageDraw.Draw(im)
    a = int(255 * max(0, min(1, (1.6 - ts) / 0.5)))                      # prompt label fades out as we zoom
    if a:
        lab = Image.new("RGBA", im.size, (0, 0, 0, 0)); ld = ImageDraw.Draw(lab)
        ld.rounded_rectangle((60, 50, 60 + 24 + ld.textlength(f'"{START}" · seed 1 · Mosaic 1 → Mosaic 7, all 13 models', font=font), 112), 10, fill=(255, 255, 255, int(a * 0.92)))
        ld.text((72, 62), f'"{START}" · seed 1 · Mosaic 1 → Mosaic 7, all 13 models', font=font, fill=(29, 33, 38, a))
        im = Image.alpha_composite(im.convert("RGBA"), lab).convert("RGB"); d = ImageDraw.Draw(im)
    b = int(255 * min(1, max(0, (ts - 8.6) / 0.6)))           # scope caption fades in once the bank is wide
    if b:
        cap = f"{P:,} prompts × {K} models (seed 1 of 8 shown). The full bank: {P * K * seeds:,} sprites."
        lab = Image.new("RGBA", im.size, (0, 0, 0, 0)); ld = ImageDraw.Draw(lab)
        tw = ld.textlength(cap, font=font2)
        ld.rounded_rectangle((60, H - 112, 60 + 28 + tw, H - 56), 10, fill=(255, 255, 255, int(b * 0.92)))
        ld.text((74, H - 103), cap, font=font2, fill=(29, 33, 38, b))
        im = Image.alpha_composite(im.convert("RGBA"), lab).convert("RGB")
    ff.stdin.write(np.asarray(im).tobytes())
    if f % 30 == 0: print(f"frame {f}/{N}", flush=True)
ff.stdin.close(); ff.wait()
print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")
