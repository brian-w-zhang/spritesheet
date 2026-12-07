"""Studio replay (D-69): step the live sheet's Studio "patch #" cell from 1 to 64 and read back, at every step,
the two panels Google Sheets computed: "the sprite up to this patch" and "attention to earlier patches". Renders
the read-back values (not the Python reference) into frames and an MP4 for the slides.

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
    sr, sc = st["sel_cell"]
    p, h, n = st["partial"], st["heat"], st["partial"]["n"]
    rp = f"'Prompt'!{rng(p['r0'], p['c0'], p['r0'] + n - 1, p['c0'] + n - 1)}"
    rh = f"'Prompt'!{rng(h['r0'], h['c0'], h['r0'] + n - 1, h['c0'] + n - 1)}"
    full = cl.call("GET", "/values/'Pixels'!A1:X24", params={"valueRenderOption": "UNFORMATTED_VALUE"})["values"]
    full = np.array(full, float)
    frames, log = [], []
    steps = st.get("steps", 64)
    for k in range(1, steps + 1):
        cl.values_batch_update([{"range": f"'Prompt'!{rng(sr, sc, sr, sc)}", "values": [[k]]}], "USER_ENTERED")
        for _ in range(10):
            time.sleep(a.wait)
            got = cl.call("GET", "/values:batchGet", params={"ranges": [rp, rh, "'Studio'!A1"], "valueRenderOption": "UNFORMATTED_VALUE"})
            vr = got["valueRanges"]
            if int(vr[2]["values"][0][0]) == k:
                break
        P = np.array([[v if v != "" else np.nan for v in (row + [""] * (n - len(row)))] for row in vr[0]["values"]], float)
        Hm = np.array([[v if v != "" else np.nan for v in (row + [""] * (n - len(row)))] for row in (vr[1].get("values") or [[]] * n)] + [[np.nan] * n] * (n - len(vr[1].get("values") or [])), float)[:n]
        q = (np.arange(n)[:, None] // 3) * 8 + np.arange(n)[None, :] // 3 + 1
        ok = bool(np.all(P[q <= k] == full[q <= k])) and bool(np.all(P[q > k] == st["mask_class"]))
        log.append({"step": k, "partial_matches_full_sprite": ok})
        frames.append((P, Hm))
        print(k, ok, flush=True)
    os.makedirs(a.out, exist_ok=True)
    C = 14                                   # px per sprite pixel
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 22)
        small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = small = ImageFont.load_default()
    for k, (P, Hm) in enumerate(frames, 1):
        W, Hh = 3 * n * C + 160, n * C + 110
        im = Image.new("RGB", (W, Hh), "white")
        d = ImageDraw.Draw(im)
        hv = np.nan_to_num(Hm, nan=0.0)
        hmax = max(1e-9, hv[hv >= 0].max() if (hv >= 0).any() else 1)
        x0s = (40, 40 + n * C + 40, 40 + 2 * (n * C + 40))
        d.text((x0s[0], 18), f"Step {k} of {steps}: the sprite so far", fill=(29, 33, 38), font=font)
        d.text((x0s[1], 18), "Attention to earlier patches", fill=(29, 33, 38), font=font)
        d.text((x0s[2], 18), "Overlay: where it looked", fill=(29, 33, 38), font=font)
        for y in range(n):
            for x in range(n):
                c = colours.get(int(P[y, x]), (255, 0, 255))
                d.rectangle([x0s[0] + x * C, 60 + y * C, x0s[0] + (x + 1) * C - 1, 60 + (y + 1) * C - 1], fill=c)
                v = Hm[y, x]
                if v == -1:
                    hc = (29, 27, 32)
                elif np.isnan(v):
                    hc = (255, 255, 255)
                else:
                    t = v / hmax
                    hc = tuple(int(a0 + (b0 - a0) * t) for a0, b0 in zip((244, 241, 246), (31, 122, 69)))
                d.rectangle([x0s[1] + x * C, 60 + y * C, x0s[1] + (x + 1) * C - 1, 60 + (y + 1) * C - 1], fill=hc)
                # overlay: sprite pixel, tinted green by the attention it got; the current patch outlined
                t = 0 if (np.isnan(v) or v < 0) else 0.75 * v / hmax
                oc = tuple(int(c0 * (1 - t) + g0 * t) for c0, g0 in zip(c, (31, 122, 69)))
                d.rectangle([x0s[2] + x * C, 60 + y * C, x0s[2] + (x + 1) * C - 1, 60 + (y + 1) * C - 1], fill=oc)
        qy, qx = divmod(k - 1, 8)
        for x0 in (x0s[0], x0s[2]):
            d.rectangle([x0 + qx * 3 * C - 2, 60 + qy * 3 * C - 2, x0 + (qx + 1) * 3 * C + 1, 60 + (qy + 1) * 3 * C + 1], outline=(45, 86, 206), width=3)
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
