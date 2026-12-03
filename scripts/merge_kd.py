"""Merge teacher-sample files (scripts/gen_teacher_codes.py output) into one KD file for train_patchgpt --kd.

  uv run python scripts/merge_kd.py --out data/build/v3/kd_2m.npz data/build/v3/kd_a.npz data/build/v3/kd_b.npz
"""
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("files", nargs="+")
a = ap.parse_args()
zs = [np.load(f) for f in a.files]
cap = np.concatenate([z["caption"] for z in zs])
codes = np.concatenate([z["codes"] for z in zs])
meta = " + ".join(f"{f}: {z['meta']}" for f, z in zip(a.files, zs))
np.savez(a.out, caption=cap, codes=codes, meta=np.array(meta))
print("wrote", a.out, len(cap), "samples from", len(zs), "files")
