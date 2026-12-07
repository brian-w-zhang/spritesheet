# Mural: how the scene models work

SpriteSheet has two model families, Mosaic and Mural, and Mural 4 is a new kind of Mural. All three use **the same transformer (PatchGPT)** and **the same compiler (Pixcell)**, and all of them run as pure Google Sheets formulas. They differ in what a "token" is and where the training data comes from.

| | Mosaic (sprites) | Mural 1–3 (scenes from tiles) | Mural 4 (pixel-art painter, in progress) |
|---|---|---|---|
| Output | 24×24 sprite | 96×96 scene | 64×64 pixel-art picture (128×128 next) |
| Token | a 3×3 pixel patch (1,024 learned) | an 8×8 tile (115, drawn by us in code) | an 8×8 pixel patch (learned) |
| Grid | 8×8 = 64 tokens | 12×12 = 144 tokens | 16×16 = 256 tokens |
| Training data | ~1M captioned sprites (distilled from a teacher) | a scene generator we wrote (unlimited, captioned) | CC0 public-domain art (Cleveland Museum of Art) + teacher drawings |
| What limits it | sprite size | the generator only knows a few scene types | data and model size |

## Mural, step by step

1. **Tiles (our own art).** `src/spritesheet/mural/tiles.py` draws 45 tiles as 8×8 character maps, for example a roof half, a wall with a window, a tower top, water, a star or a cactus. Each tile has one colour variant per time of day where needed (day, sunset, night), which gives 115 tile tokens and 100 colours. **Mural does not use Mosaic's sprites or Mosaic's model.**
2. **Training data (synthetic).** `mural/scene.py` samples a scene: time of day, ground (grass, snow, sand), water (lake, sea), mountains, a subject (house, village, castle, tent, lighthouse, boat, forest), extras (trees, fences, flowers), and since Mural 3 also hills, counts, castle sizes and a second subject. It places the tiles on a 12×12 grid and writes a caption that names some of the attributes ("two boats on the lake at sunset"). Attributes the caption leaves out are random, so the model learns which word controls what. A fresh batch is generated at every training step, so the model never sees the same scene twice.
3. **The model (attention).** The same PatchGPT as Mosaic:
   - The 12 prompt words become rows built from pretrained word vectors.
   - The scene is generated **one tile at a time, left to right and top to bottom (144 picks)**.
   - Each pick uses causal attention (4 layers, 4 heads, width 128) over every prompt word and every tile already placed. That is how it composes a scene: a roof lands on its wall, and a boat sits on water and not on sand.
   - The model has 0.59M parameters.
4. **Sampling.** Gumbel-max with integer noise that both the spreadsheet and Python can reproduce exactly, so a seed is one fixed scene.
5. **In the sheet.**
   - Pixcell compiles the whole model into 26,409 formulas.
   - The 144 picks are one causal grid of rows, not 144 copies.
   - Drawing is a lookup: pixel = tile[token][offset]. The display spills as one array formula at 6 px per cell, so the whole 96×96 scene fits on screen.
   - On the real Google Sheet, Mural 2 is pixel-exact to Python on 4/4 scenes, the Studio checks pass 3/3, and a warm prompt edit redraws in about 7 s (first edit 21 s). Sources: `parity_sheets_mural2_probe.json`, `studio_sheet_mural2_probe.json`, `latency_browser_mural2.json`.
6. **Scoring.** `mural/detect.py` reads the drawn tile grid back (time, ground, water, intact houses, castles, boats, counts, hills, castle widths) and checks it against what the caption named. Shuffled captions give the chance level.

| | Named attributes drawn | Chance | Source |
|---|---|---|---|
| Mural 1 | 0.997 on the first generator | 0.34 | `mural1_eval.json` |
| Mural 2 | 0.996 on the first generator | 0.35 | `mural2_eval.json` |
| Mural 2 | 0.860 on the Mural 3 generator | 0.29 | `mural2_eval_gen3.json` |
| Mural 3 | **0.990** on the Mural 3 generator | 0.30 | `mural3_eval_gen3.json` |

**Why every Mural looks alike.** The model can only use the tiles and layouts the generator knows: one horizon, a few dozen tiles, and a handful of subjects. A bigger model would not fix that. Mural's ceiling is set by its data, and that ceiling is why Mural 4 learns from real pictures.

## Mural 4: a pixel-art painter with a learned vocabulary (D-68, in progress)

Instead of hand-drawn tiles, Mural 4 **learns its tiles from real pictures**, the same way Mosaic learned its 3×3 patches from sprites.

- **Target.** 64×64 output: a 16×16 grid of learned 4×4 patches (256 picks, 1,024 codes, 64 colours). The tokenizer test (docs/09) chose this: 8×8 patches at 128 px rebuild pictures at mean RGB error 17.0, 4×4 patches at 12.9, and palette alone at 7–8. 128×128 with 4×4 patches (1,024 picks) is the follow-up.
- **Art data.** CC0 public-domain artworks from the Cleveland Museum of Art Open Access API (`scripts/mural4_fetch_art.py`). Near-greyscale images are skipped. Images are kept only as 160 px thumbnails in `data/raw/mural4/`, which is never committed. The Art Institute of Chicago's image server refuses scripted downloads, so it is not used.
- **Teacher data, for range.** SD-Turbo draws "pixel art of …" for thousands of combinatorial prompts across nature, animals, places, interiors, objects, people, fantasy, space and abstract (`src/spritesheet/mural4/teacher.py`).
- **Captions.** For the art: museum metadata, optionally rewritten as one-line descriptions by a local vision-language model. For the teacher drawings: their prompts.
- **Evaluation.** A fixed set of 1,000 held-out prompts (seed 999, never trained on) × seeds, scored with CLIP against shuffled captions and reviewed by eye on contact sheets.

Results go in `docs/09-experiment-log.md`.

## Names

- **Mosaic:** sprites, built from many small patches.
- **Mural:** a scene built from tiles.
- Mural 4 keeps the Mural name as a new generation rather than a new family (owner's decision).
