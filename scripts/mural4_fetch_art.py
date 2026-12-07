"""Fetch Mural 4 art data: CC0 public-domain artworks from the Cleveland Museum of Art Open Access API (D-68).

  uv run python scripts/mural4_fetch_art.py [--max 20000] [--workers 4]

1. Metadata: every artwork with cc0 = 1 and an image (official API, paged). → data/raw/mural4/cma_meta.jsonl
2. Images: the 'web' rendition of each, shrunk on arrival to a 160 px thumbnail (longest side) and saved as PNG; the
   full file is never written to disk. Paintings first, then other types, until --max. Colourless images (mean
   saturation below a small threshold, e.g. etchings) are skipped. → data/raw/mural4/img/<id>.png
Resumable; polite (a few workers, a pause per request, an honest user agent). data/raw/ is never committed.
(The Art Institute of Chicago image server refuses scripted downloads, so its metadata in data/raw/mirage/ is unused.)
"""
import argparse, io, json, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "raw", "mural4")
UA = {"User-Agent": "spritesheet-course-project"}
API = "https://openaccess-api.clevelandart.org/api/artworks/"
FIELDS = "id,title,type,technique,department,culture,creation_date,description,tombstone,images"
ORDER = ["Painting", "Print", "Drawing", "Photograph", "Textile", "Miniature", "Manuscript", "Ceramic"]


def get(url, tries=4):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except Exception:  # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(3 + 4 * k)


def meta():
    path = os.path.join(OUT, "cma_meta.jsonl")
    if os.path.exists(path):
        return [json.loads(x) for x in open(path)]
    rows, skip = [], 0
    while True:
        d = json.loads(get(f"{API}?cc0=1&has_image=1&limit=1000&skip={skip}&fields={FIELDS}"))
        for r in d["data"]:
            img = ((r.get("images") or {}).get("web") or {}).get("url")
            if img:
                rows.append({k: r.get(k) for k in FIELDS.split(",") if k != "images"} | {"img": img})
        skip += 1000
        print("meta", skip, len(rows), flush=True)
        if skip >= d["info"]["total"]:
            break
        time.sleep(1)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
    rows = meta()
    rank = {t: i for i, t in enumerate(ORDER)}
    rows.sort(key=lambda r: (rank.get(r.get("type"), len(ORDER)), r["id"]))
    print("artworks", len(rows), flush=True)
    state = {"kept": len(os.listdir(os.path.join(OUT, "img"))), "grey": 0, "bad": 0, "bytes": 0}

    def one(r):
        if state["kept"] >= a.max:
            return
        p = os.path.join(OUT, "img", f"{r['id']}.png")
        if os.path.exists(p):
            return
        try:
            b = get(r["img"])
            im = Image.open(io.BytesIO(b)).convert("RGB")
        except Exception:  # noqa: BLE001
            state["bad"] += 1
            return
        state["bytes"] += len(b)
        im.thumbnail((160, 160), Image.LANCZOS)
        sat = np.asarray(im.convert("HSV"), np.float32)[..., 1].mean()
        if sat < 28:                                   # near-greyscale (etchings, photos): little to learn colour from
            state["grey"] += 1
            return
        im.save(p)
        state["kept"] += 1
        if state["kept"] % 250 == 0:
            print(f"kept {state['kept']} grey {state['grey']} failed {state['bad']} "
                  f"downloaded {state['bytes'] / 1e9:.2f} GB", flush=True)
        time.sleep(0.2)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, rows))
    json.dump(state | {"source": "openaccess-api.clevelandart.org (CC0)", "time": time.strftime("%Y-%m-%d %H:%M")},
              open(os.path.join(OUT, "fetch.json"), "w"), indent=1)
    print("done", state, flush=True)


if __name__ == "__main__":
    main()
