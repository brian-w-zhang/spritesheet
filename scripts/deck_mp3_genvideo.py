"""A 1080p video for the MP3 recording: the same 50 prompts (seed 1, not picked) redrawn by Mosaic 1 → 7.

  uv run python scripts/deck_mp3_genvideo.py → docs/slides/mp3/img/generations.mp4 (frames in the scratchpad dir given by --tmp)
"""
import argparse, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deck_mp3_figs import sprite, GEN, CELL  # noqa: E402  (also rewrites the deck figures; same output every run)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = ["anchor", "jellyfish", "wagon wheel", "lamp", "torch", "beetle", "ice cube", "crystal", "rainbow", "bear cub",
     "fire", "heart", "apple", "blue slime", "candle", "tree stump", "fern frond", "acorn", "pouch", "wooden crate",
     "cart wheel", "copper coin", "crystal shard", "barrel", "fence", "brick", "flare", "water drop", "rope coil", "crystal geode",
     "golden crown", "moth", "flesh golem", "wraith", "coral", "galaxy", "geode", "pine cone", "maple leaf", "book cover",
     "frog", "anvil", "red potion", "crab", "mushroom", "owl", "bell", "pear", "tree root", "woven basket"]
TERM = ["MP2", "MP2", "MP2 demo", "MP3", "MP3 · distillation", "MP3 · scaling teacher drawings", "MP3 · size adjectives · in the sheet"]
ap = argparse.ArgumentParser(); ap.add_argument("--tmp", required=True); a = ap.parse_args()
os.makedirs(a.tmp, exist_ok=True)
S, G = 144, 22
f1 = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 54); f2 = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 30)
x0, y0 = (1920 - (10 * S + 9 * G)) // 2, 190
for k, g in enumerate(GEN):
    im = Image.new("RGB", (1920, 1080), "white"); d = ImageDraw.Draw(im)
    d.text((x0, 60), f"Mosaic {k + 1}", fill=(29, 33, 38), font=f1); d.text((x0 + 330, 78), TERM[k], fill=(104, 112, 131), font=f2)
    d.text((x0 + 10 * S + 9 * G, 78), "50 prompts · seed 1", fill=(154, 161, 174), font=f2, anchor="ra")
    for i, p in enumerate(P):
        a_ = Image.fromarray(sprite(g, p, 1)).resize((S, S), Image.NEAREST)
        im.paste(a_, (x0 + (i % 10) * (S + G), y0 + (i // 10) * (S + G)))
    im.save(os.path.join(a.tmp, f"gen{k + 1}.png"))
lst = os.path.join(a.tmp, "list.txt")
with open(lst, "w") as fh:
    for k in range(7):
        fh.write(f"file 'gen{k + 1}.png'\nduration {4.0 if k == 6 else 1.6}\n")
    fh.write("file 'gen7.png'\n")
out = os.path.join(ROOT, "docs", "slides", "mp3", "img", "generations.mp4")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-crf", "18", out], check=True)
print(out, os.path.getsize(out))
