"""Studio replay (D-69, D-71 track): step the live sheet's Studio step track from 1 to 64 (ticking boxes 1..k) and read
back, at every step, the overlay panel Google Sheets computed: the sprite up to this patch, with each earlier patch's
attention level (0-3) and the current patch marked. Renders the read-back values (not the Python reference) into
frames and an MP4 for the slides.

  uv run python scripts/studio_replay.py --model artifacts/model/v4s_kd256mtl_sheet_mm --sheet v3 \
      --prompt "a red potion" --seed 5 --out docs/slides/mp3/img/replay
Also checks every frame against reference_p (sprite pixels) and records the result in <out>.json.
"""
import argparse, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from spritesheet.pixcell import gates as G, sheets  # noqa: E402
from spritesheet.pixcell.emit_studio import CUR_RGB, TINT_ALPHA, TINT_RGB, track_values  # noqa: E402
from spritesheet.pixcell.sheets import render_spec  # noqa: E402
from spritesheet.pixcell.workbook import rng  # noqa: E402


def hexrgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sheet", default="v3")
    ap.add_argument("--prompt", default="a red potion")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wait", type=float, default=2.5)
    a = ap.parse_args()
    w, cfg, vocab, pal, src = G.load_model(a.model)
    wb = G.compile_any(w, cfg, vocab, pal, render=True)
    st, sp = wb.meta["studio"], render_spec(wb)
    colours = {int(k): hexrgb(hx) for k, hx in sp["classes"] if isinstance(k, (int, float))}
    colours[int(st["mask_class"])] = hexrgb(wb.meta.get("mask_colour", "#b9b4c2"))
    cl = sheets.Client(a.sheet)
    cur = cl.call("GET", "/values/'Prompt'!B2:B3")["values"]
    if cur[0][0] != a.prompt or float(cur[1][0]) != a.seed:
        cl.values_batch_update([{"range": "'Prompt'!B2:B3", "values": [[a.prompt], [float(a.seed)]]}], "USER_ENTERED")
        time.sleep(60)
    tr, o = st["track"], st["overlay"]
    n, tint = o["n"], st["tint"]
    ro = f"'Prompt'!{rng(o['r0'], o['c0'], o['r0'] + n - 1, o['c0'] + n - 1)}"
    rt = f"'Prompt'!{rng(tr['r'], tr['c0'], tr['r'], tr['c0'] + tr['n'] - 1)}"
    full = cl.call("GET", f"/values/'Pixels'!{rng(1, 1, n, n)}", params={"valueRenderOption": "UNFORMATTED_VALUE"})["values"]
    full = np.array(full, float)
    frames, log = [], []
    steps = st.get("steps", 64)
    Gd = int(round(steps ** 0.5))
    Pp = n // Gd
    for k in range(1, steps + 1):
        cl.values_batch_update([{"range": rt, "values": [track_values(st, k)]}], "USER_ENTERED")
        for _ in range(10):
            time.sleep(a.wait)
            got = cl.call("GET", "/values:batchGet", params={"ranges": [ro, "'Studio'!A1"], "valueRenderOption": "UNFORMATTED_VALUE"})
            vr = got["valueRanges"]
            if int(vr[1]["values"][0][0]) == k:
                break
        V = np.array(vr[0]["values"], float)
        cls, lvl = np.mod(V, tint), np.floor_divide(V, tint)
        q = (np.arange(n)[:, None] // Pp) * Gd + np.arange(n)[None, :] // Pp + 1
        ok = (bool(np.all(cls[q <= k] == full[q <= k])) and bool(np.all(V[q > k] == st["mask_class"]))
              and bool(np.all(lvl[q == k] == st["cur"])) and bool(np.all(lvl[q < k] <= 3)))
        log.append({"step": k, "partial_matches_full_sprite": ok,
                    "levels": {str(int(x)): int((lvl[q < k] == x).sum() // (Pp * Pp)) for x in range(4)}})
        frames.append((cls, lvl))
        print(k, ok, flush=True)
    os.makedirs(a.out, exist_ok=True)
    C = 14                                   # px per sprite pixel
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 22)
        small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = small = ImageFont.load_default()
    tint_rgb, cur_rgb = hexrgb(TINT_RGB), hexrgb(CUR_RGB)
    for k, (cls, lvl) in enumerate(frames, 1):
        W, Hh = 2 * n * C + 120, n * C + 110
        im = Image.new("RGB", (W, Hh), "white")
        d = ImageDraw.Draw(im)
        x0s = (40, 40 + n * C + 40)
        d.text((x0s[0], 18), f"Step {k} of {steps}: the sprite so far", fill=(29, 33, 38), font=font)
        d.text((x0s[1], 18), "Where it looked (green), this patch (amber)", fill=(29, 33, 38), font=font)
        for y in range(n):
            for x in range(n):
                c = colours.get(int(cls[y, x]), (255, 0, 255))
                d.rectangle([x0s[0] + x * C, 60 + y * C, x0s[0] + (x + 1) * C - 1, 60 + (y + 1) * C - 1], fill=c)
                L_ = int(lvl[y, x])
                top, al = (cur_rgb, TINT_ALPHA[L_]) if L_ == st["cur"] else (tint_rgb, TINT_ALPHA.get(L_, 0.0))
                oc = tuple(int(c0 * (1 - al) + t0 * al) for c0, t0 in zip(c, top))
                d.rectangle([x0s[1] + x * C, 60 + y * C, x0s[1] + (x + 1) * C - 1, 60 + (y + 1) * C - 1], fill=oc)
        d.text((x0s[0], Hh - 38), f'"{a.prompt}", seed {a.seed} · values read back from Google Sheets at each step', fill=(104, 112, 131), font=small)
        im.save(os.path.join(a.out, f"f{k:03d}.png"))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "6", "-i", os.path.join(a.out, "f%03d.png"),
                    "-vf", "tpad=stop_mode=clone:stop_duration=2,pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
                    a.out.rstrip("/") + ".mp4"], check=True)
    json.dump({"sheet": a.sheet, "model": a.model, "prompt": a.prompt, "seed": a.seed, "steps": steps,
               "all_frames_match_sheet_sprite": all(r["partial_matches_full_sprite"] for r in log), "log": log,
               "time": time.strftime("%Y-%m-%d %H:%M")}, open(a.out.rstrip("/") + ".json", "w"), indent=1)
    print("wrote", a.out.rstrip("/") + ".mp4")


if __name__ == "__main__":
    main()
