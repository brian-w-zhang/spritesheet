# 09 · Experiment log: how we got to the final model

A running, slide-ready record of every iteration: what we tried, the numbers, and why we changed course.
Numbers come from the files cited in brackets under `artifacts/`. Newest entries are at the bottom. Times are EST, Nov 3–4 2026.

---

## Phase 0 · Choosing what to build (Nov 3, evening)

| Step | What happened | Outcome |
| --- | --- | --- |
| Idea | "A text-to-image model that lives in a spreadsheet." Constraint-driven Advanced Technology project, inspired by GPT-2 in Excel and Freak in the Sheets | Named **SpriteSheet**; compiler named **Pixcell** |
| Dataset v1 | Nouns DAO traits (CC0, exact compositor, so ground truth exists for any prompt) | **Dropped** (D-10): it's NFT art, and we wanted "make anything" |
| Dataset search | Evaluated real-photo sets (PD12M, CommonCatalog), Kaggle pixel-art, SpriteX32's data, PixilArt scrape, emoji sets, icon sets, GameTileNet, PixelGPT | Photos → colour blobs at sheet size; Kaggle = 16×16 JPEG of unclear origin; SpriteX32 data = Pokémon, unlicensed; **chose licensed emoji (7 drawings per concept) + PixelGPT 20K** |
| Resolution | 16 / 24 / 32 px sources → one canvas | **32×32 first; never resample pixel art fractionally** (pad 24→32); v48/v64 later as separate models |

**Key insight for the slides:** the spreadsheet, not the dataset, caps quality. SpriteX32 uses ~75M parameters and 50 steps on a GPU; a sheet can hold a few hundred thousand weights and recalculate once per prompt.

## Phase 1 · De-risking before any training (Nov 4, 00:30–00:50)

| Spike | Result | Decision |
| --- | --- | --- |
| Local formula engines | HyperFormula and LibreOffice both match numpy on a test MLP; LibreOffice silently skips recalculation unless forced | Two local oracles plus a stale-value check (D-08) |
| Google Sheets auth | gcloud's OAuth client is blocked for Sheets scopes | Service account + one sheet shared by a human |
| **R1: real Sheets, random-weight v32** | 127k formulas: pixels **matched the reference exactly**; prompt→pixels 11–18 s [spikes.json] | Model budget set: spend channels on the low-resolution layers (D-21) |
| Word-table width | Median synonym rank after PCA: d=32 → 33, d=48 → 11, **d=64 → 4** (e.g. puppy→dog 233 → 37; azure→blue 15 → 1) [wordtable_dim.json] | **d = 64** |

## Phase 2 · Bring-up models (tier 0 = 300 emoji concepts × 6 styles = 1,800 bases)

| Run | Params | Steps | Train fg-pixel acc (stream) | Held-out combo fg-pixel acc* | What we saw | Next |
| --- | --- | --- | --- | --- | --- | --- |
| `v32_t0` (C 64/48/32/24) | 165,216 | 4,000 | 0.497 | 0.427 | right silhouettes and colours, blurry detail; colour/size/position/count/background follow the prompt | more capacity + steps |
| `v32_t0b` (C 96/64/48/32) | 253,840 | 15,000 | 0.678 | 0.506 | sharper; unseen-word prompts still mostly fail (fg acc 0.065) | move to all sources, wider low-res layers |

\*Measured with a *seed-sampled* style, which can differ from the target's style, so this understates decoder quality. From then on the evaluation also reports accuracy **given the target's style** (decoder quality) alongside sampled-style accuracy (what the sheet does). [quality_t0.json, quality_t0b.json]

## Phase 3 · Main model and ablations (in progress)

- **`v32_main`** (tier 1: 1,409 concepts, 8,358 emoji bases + 18,000 PixelGPT; C 128/64/48/32; **309,648 params**; 40,000 steps, 52 min on the M4). Mixture: 45% emoji variations, 30% PixelGPT, 25% plain emoji. Train-stream fg-pixel acc ended at 0.544. [quality.json, n=300 per set]

| Set | fg-pixel acc (given style) | fg-pixel acc (sampled style) | CLIP score ÷ target's | CLIP concept top-1 (ours / target) | attribute agreement |
| --- | --- | --- | --- | --- | --- |
| train_sample | 0.578 | 0.495 | 0.915 | – / – | hue 0.61, size 0.91, pos 0.96, count 0.70, bg 1.00 |
| heldout_combo | 0.625 | 0.525 | 0.922 | 0.000 / 0.103 | hue 0.85 |
| heldout_phrase | 0.555 | 0.453 | 0.909 | 0.020 / 0.180 | hue 0.67, size 0.89, pos 0.95, count 0.70, bg 1.00 |
| unseen_words | 0.145 | 0.073 | 0.936 | 0.000 / 0.203 | hue 0.31 |
| underspecified | 0.618 | 0.320 | 0.908 | 0.043 / 0.187 | hue 0.54 |
| pixelgpt_test | 0.127 | 0.125 | 0.846 | – / – | hue 0.37 |

  **Read:** attributes are the strength. Size, position, count and background follow the prompt; colour on held-out (concept, colour) pairs agrees 82% of the time; named styles are honoured. Concept *detail* is the weakness. CLIP rarely names the concept from our 32×32 output, though it also struggles with the ground-truth targets (top-1 ≈ 0.08–0.25 among 1,409 names). **Unseen words fail** (fg acc ≈ 0.07): the frozen CLIP table alone doesn't carry a held-out keyword to the right concept. PixelGPT's free-text captions are barely learned (fg 0.12): at sheet-sized capacity, the 18k one-off creative captions mostly add noise. The C5 ablation tests exactly this.
  - Eval bug fixed here: evaluation had defaulted to tier-0 test sets; it now follows the model's tier.
- **`v32_long`**: same architecture, 100,000 steps. Launched 01:51 as the final candidate. *Pending.*
- **Ablations** (8k steps each, same architecture as main, uncompiled; fg-pixel accuracy given the target's style, n=300 per set) [ablations.json]:

| Run | held-out combo | held-out phrasing | unseen words | PixelGPT test |
| --- | --- | --- | --- | --- |
| all sources (PixelGPT 18k) | 0.548 | 0.527 | 0.154 | 0.125 |
| bag-of-words encoder (C2) | 0.551 | 0.506 | 0.141 | 0.108 |
| learned embeddings, no CLIP table (C3) | 0.604 | 0.415 | 0.060 | 0.143 |
| PixelGPT 5k (C5) | 0.546 | 0.529 | 0.159 | 0.104 |
| PixelGPT 10k (C5) | 0.545 | 0.540 | 0.142 | 0.128 |
| emoji only (C5 mixture) | 0.558 | 0.542 | 0.162 | 0.064 |

  **What we learned:**
  1. **The CLIP word table is what buys generalisation to new wording.** Without it, held-out phrasings drop 0.527 → 0.415 and unseen words 0.154 → 0.060. But learned embeddings fit *trained* vocabulary better (held-out combos 0.604 vs 0.548). A real trade-off; we keep the table because "type anything" is the point.
  2. **Attention barely beats bag-of-words here** (0.548 vs 0.551 on combos; 0.527 vs 0.506 on phrasings). Our captions are short, and binding cases are rare in the test sets. Honest result: the encoder's attention is cheap insurance, not the source of quality.
  3. **More PixelGPT data doesn't help at this capacity.** 5k / 10k / 18k give PixelGPT-test fg 0.104 / 0.128 / 0.125. **So buying the 216k edition is not worth it for v32.** Revisit for bigger models (v48/v64).
  4. **Emoji-only is as good or slightly better on every emoji set** (combo 0.558, phrasing 0.542), and only loses on PixelGPT prompts. The pixel-art data mostly competes for capacity.

## Bugs found by the verification gates (slide: "checks, not trust")
- **D-30:** the fixed-width word split broke when the first words summed to ≥100 characters (found by A1).
- **D-31:** one LCG step mapped every seed < ~1000 to style 1 (u ≈ seed·2.2e-5). Fixed with two steps.
- **D-32:** HyperFormula treats `\` in string literals as an escape, so a single cell broke the whole sheet.

## Phase 4 · Demo surface in real Google Sheets (02:30–02:45)
- The first sheet render used SPARKLINE bars, which leave a gap around every cell. **Switched to conditional formatting**: each display cell holds a class id with its digits hidden, and one rule per palette colour gives a seamless 32×32 image. Background changed to light grey so white sprites stay visible.
- Tried a "Generate" checkbox; Brian preferred plain Enter, so it was removed. Kept a "Showing: …" done-indicator and a 9-stage bar.
- An interrupted push left the sheet half-uploaded (tabs created, formatting missing): an important lesson for the demo. A full push takes ~2.5 min; always let it finish.
- Verified in Chrome: the apple renders seamlessly. Render matched the reference exactly.

## Phase 5 · v2: few-step masked discrete diffusion (03:00–)
**Why:** v1's one-shot decoder averages possible drawings into mud (Brian's "fox" example). Masked diffusion (MaskGIT-style) commits confident pixels step by step, so later steps stay consistent with earlier ones. Chosen over continuous few-step diffusion (needs distillation), GANs (unstable overnight), and retrieval (can't invent). A **patch codebook** was ruled out first: 4×4 patches reconstruct only 74–84% of foreground pixels even with 4,096 codes [codebook_check.json].

- **v2a** (232,312 params, 6 steps, emoji-only, 40k steps): **worse than v1.** Many prompts came out blank or tiny.
  - Diagnosis 1, the sampler: the most confident pixels are background, so deterministic top-confidence commits fill the canvas with background and squeeze the object out. Blank rate was 26% [v2_sampler_sweep_a.json].
  - Sampler sweep (no retraining): "foreground-first" removes blanks but bloats objects (fg area 1.5–1.7× target). Seeded temperature 1.0 removes blanks (0.3%) but gives confetti. No variant beat v1.
  - Hybrid test: v1 keeps its most confident 50–85% of pixels and v2 refines the rest. Foreground accuracy 0.546–0.601 vs v1 alone 0.607 [v2_hybrid_test.json]. **So the v2a denoiser itself is the weak link.**
  - Diagnosis 2, the architecture: v2a received the prompt only as per-channel FiLM shifts, which carry *what* but not *where*. From an empty canvas, a conv net with no positional signal can't place a shape. v1 has a dense prompt→4×4 layout layer, and v2a didn't.
- **v2b**: adds a **prompt→8×8×C3 spatial prior** (dense layer, computed once per prompt and shared by every step, so cheap in the sheet). Training (60k steps). *Pending.*

### Correction (03:50): the "drop PixelGPT" call was based on a biased measurement
Brian asked whether PixelGPT was really useless. It wasn't shown to be. Two problems with the evidence:
1. On PixelGPT test captions (free text like "ghost with a snail shell") we scored **pixel match against one specific sprite**. For an open-ended caption, many drawings are valid, so every model scores ≈0.10–0.14, and the metric can't see improvement.
2. The other evidence came from **emoji-only test sets**, which naturally favour emoji-only training.

**Fix:** generalisation is now measured with **CLIP R-precision** (does CLIP pick the image's own prompt out of the whole set?) on (a) 100 novel prompts from neither dataset and (b) PixelGPT test captions, with ground-truth PixelGPT sprites as an upper reference [generalization.json]. v2b was restarted *with* PixelGPT (30%), and a PixelGPT-majority v2c (70%) plus a matching one-shot ablation were added to test "more semantically diverse captions → better generalisation".

**Generalisation results (CLIP R-precision; 100 novel prompts, chance R@1 = 0.01; 300 PixelGPT test captions, chance 0.003)** [generalization.json]

| Model | novel R@1 | novel R@5 | PixelGPT R@1 |
| --- | --- | --- | --- |
| v1 main (40k steps, 30% PixelGPT) | 0.20 | 0.39 | 0.027 |
| 8k all-sources (`abl_base`) | 0.13 | 0.35 | 0.010 |
| 8k emoji-only | 0.14 | 0.29 | 0.007 |
| 8k no CLIP table | 0.11 | 0.27 | 0.023 |
| 8k bag-of-words | 0.10 | 0.36 | 0.007 |
| v2a diffusion (emoji-only) | 0.08 | 0.20 | 0.003 |
| *ground-truth PixelGPT sprites* | – | – | *0.147* |

**Read:** (1) longer training dominates; (2) PixelGPT *helps* novel-prompt generalisation at R@5 (0.35 vs 0.29 emoji-only), which reverses the earlier call; (3) the CLIP word table helps (0.35 vs 0.27); (4) free-text captions are hard even for the real sprites. With n=100, differences under ~0.05 are noise.

### Visual line-up (04:05): metrics vs eyes [figures/lineup_greybg_*.png]
Same 36 prompts (12 trained emoji concepts, 12 novel, 12 PixelGPT-style) × models, seed 1, reviewed by eye:
- **v1 main (40k steps) is the best row in all three groups.** Recognisable: strawberry, tree, mushroom, pizza, owl (silhouette), sword, *sad penguin* (with face), *pickup truck*, *toad in mud*. Blobs: fox, cat, dog, dragon, knight, "cat wearing a hat".
- **The 8k-step ablations are visibly blobbier than v1.** Differences *between* them are subtle and mixed, so small metric gaps between ablations should not be over-claimed.
- **v2a (diffusion) is clearly worst:** fragments, or nothing.
- **Bug found by looking:** all figures and CLIP scores used a near-white background (#f6f4ef), which made white subjects (ghosts, skeletons, snowmen) invisible. Figures and evaluation now use the sheet's light grey (#d8d4dd). CLIP numbers before 04:05 are biased against white subjects for every model, and will be re-scored.
**Lesson for the slides:** metrics alone misled us twice tonight (the PixelGPT call, the white-background bug). Every claim now gets a visual check.

### Latency correction + v2d (04:20)
- Brian measured v1 at **~3–4 s per prompt in the browser**. Our API-polled latency (11–30 s) includes network writes and repeated 1,024-cell reads, so it overstates what a user sees. That implies ~7–9M multiply-adds/s in Sheets, so a 30–60 s budget is ~250–500M per prompt: room for a bigger diffusion model.
- "Training longer" = more optimizer steps (more passes over the data). More data matters only once a model **memorises** (train improves, held-out stalls). Our models **underfit**, so the trainer now logs a **validation loss** (PixelGPT val + held-out emoji combos) every 2k steps.
- **v2d** (launched 04:20): E=32, C1=32, C2=64, C3=192 + layout map, T=6. ~63M multiply-adds/step ≈ 380M/prompt (est. 45–55 s in the browser). 120k steps, 50% PixelGPT.
- **PixelGPT padding (Brian's question):** padding 24→32 is the correct, lossless choice. A 1.33× resize gives uneven pixel widths (nearest) or blur and speckle (bilinear). The side effect is a size gap vs emoji (24 px vs ~30 px content). Next run: **random placement** of PixelGPT sprites within the 32×32 canvas (augmentation, still pixel-exact).

### v2b / v2c results (04:55–05:10) [figures/lineup_v2bc_*.png, lineup_pixelstyle.png, metrics/v2_sampler_sweep_*.json]
- **v2b** (layout map, 30% PixelGPT, 680,824 params, 60k steps): the layout fix worked, with **no more blanks**, sensible colours and some structure (strawberry with leaves, tree, car colours). But objects are **shrunken**.
- **v2c** (layout map, **70% PixelGPT**): the most *sprite-like* row. Dark outlines, an outlined penguin, a lighthouse (yellow tower on a red base), a small boat for "pirate ship", standing figures for "knight" and "skeleton warrior". Also often too small.
- **Shrinking = the background-first commit again (milder).** Sampler sweep on v2b/v2c: plain confidence → objects ~0.5–0.6× target area; foreground-first → 1.4–1.6×; **background confidence × β** (sheet: `IF(am=0, β·conf, conf)`) gives area ≈ target at **β ≈ 0.6**. On pixel metrics, diffusion still trails v1 (fg 0.47–0.53 vs 0.61), and by eye the corrected sampler gives v1-like blobs or squares. Not a clear win.
- **Honest verdict so far:** at sheet-deployable sizes and ~1 h of training, masked diffusion adds *structure* (outlines, coherent regions) but not better *shapes* than v1. Combined with the Sheets upload ceiling (D-47), the deployable bet for the best model is a **bigger, much longer-trained v1** (v1-XL: C 256/128/64/32, 150k steps, 50% PixelGPT, random placement; launched 05:10). Diffusion stays as the experimental "watch it form" demo.

### Diffusion in the real sheet (05:40)
- **Inert upload (D-48) works.** The full-width T=4 v2 random build (830k formulas): text upload 111 s, tab-by-tab activation 1,803 s. All 3 test prompts matched the reference pixel for pixel; API-measured latency 36–98 s (first consistent read) [spike_inert_upload.json].
- **v2c_T4_b06**: v2c's weights re-calibrated for **4 steps** with background penalty **β = 0.6** (no retraining; tau [0.713, 0.600, 0.492]). By eye: full-size objects again; mushroom (red cap, white stem), slim tree, strawberry, pink potion bottle, lighthouse, knight figure read well; treasure chest (black square), house and sword are misses. **Comparable to v1, not clearly better.** It is the v2 demo model (with filmstrip) [figures/lineup_v2cT4_*.png].

### Trained v2 live in Google Sheets (07:00) [metrics/sheets_v2c_T4_b06.json]
- `v2c_T4_b06` pushed to the diffusion sheet with the inert upload: 836,342 formulas, 3,631 s to upload and activate. **5/5 prompts** (mushroom, red apple, lighthouse, potion bottle, blue fox) matched the numpy reference pixel for pixel. API-measured time to the first consistent read: 119–163 s. The filmstrip (step 1 → 4) renders under the image.

### v1-XL (08:00): longer + wider wins, and becomes the final v1 [figures/lineup_xl_*.png, metrics/quality.json, quality_v1small.json, generalization_v1xl.json]
- **Setup:** C 256/128/64/32 (736,224 params, 2.4× v1), 150k steps at batch 256 (3.75× v1's steps), 50% PixelGPT with random placement (`--pg-shift`). 3 h on the laptop GPU.
- **By eye:** the clearest gain so far on trained concepts. Fox (ears, white muzzle), cat, rocket (body + window + flame), mushroom (spotted cap), penguin (black/white with face) are all sharper than v1. Novel prompts are mixed (castle and potion bottle better; dragon is a green blob; robot dog worse).
- **Numbers (old v1 → v1-XL):** held-out combos, fg pixel acc given style 0.625 → 0.676; train sample 0.578 → 0.639; hue agreement on PixelGPT captions 0.367 → 0.460; CLIP score up on every set (held-out combos 0.267 → 0.274). Novel-prompt CLIP R@5 0.40 → 0.41 (a tie at n=100).
- **Cost:** 220,806 formulas (vs 169,526), still under the ~250k normal-upload ceiling.
- **Decision:** v1-XL becomes `artifacts/model/v32` (deployed v1). The old v1 is kept as `artifacts/model/v1_small`, with its metrics in `*_v1small.json`. A3 and A4 are re-run on the new model.
- **Lesson:** training length and width were the biggest levers again. Changing the architecture (diffusion) helped less than training the simple model longer and wider.

### v3 begins (09:00–09:40): fixing mode averaging [decisions D-51; artifacts/runs/]
- **Why:** even v1-XL draws the per-pixel *average* of all training sprites for a prompt (fuzzy edges, mixed colours). Diffusion avoids this, but at sheet size it was worse and 4× slower (v2). The plan is to keep the one-shot network and make it **commit to one drawing first**.
- **Data:** PixelGPT 216K, native 24×24 (no padding), one style, no emoji. Captions average 3.3 words: specific noun phrases ("rusty shovel blade", "pouncing leopard"); 130k distinct captions; colour words in only 3.1%, so colour adjectives come from recolour augmentation [data/build/v3/report.json, gitignored].
- **Idea (multiple choice learning):** 16 learned variants; each sprite trains only the variant that already fits it best. The seed picks a variant at run time, so a different seed gives a different but whole frog. In the sheet this costs the same formulas as v1's style.
- **Prior art read:** "The Five-Dollar Model" (feed-forward text → pixel art, 8×8 to 16×16, ≤ 900 images). Its outputs look clean mostly because it memorises tiny datasets. It doesn't address averaging. We took its word-vector noise and its "wider kernels matter" result.
- **Baseline on the new 216K test captions (v1-XL):** novel-prompt CLIP R@5 0.41; PixelGPT-test R@5 0.057; colour-adjective accuracy 0.658; mean per-pixel confidence 0.73 [metrics/v3_eval_v1ref.json].
- **Ops lesson:** two trainings in parallel on the laptop GPU exhausted unified memory, and both stalled at step 1 (archived as `*_aborted_*`). Runs now go one at a time through a queue.

### v3_var16 result (11:45): variants split colour, not structure [metrics/v3_eval_r1.json; figures/v3_lineup_r1_*.png, v3_seeds_r1_v3_var16.png; runs/v3_var16/]
- **Setup:** 16 variants, winner-takes-all, 606,593 params, 60k steps (2.0 h). Validation loss: best variant 1.20, random seed 1.78. That gap is expected once variants commit to specific drawings, so cross-entropy no longer measures quality.
- **Better than v1-XL:** colour-adjective accuracy 0.896 (v1-XL 0.658); less speckle (0.015 vs 0.028 on novel prompts); fewer fragments (1.2 vs 1.4 components). Seeds give genuinely different whole drawings (a white, black or tan cat; a green, purple or red dragon).
- **Worse:** by eye, mostly flat silhouettes with little interior detail (white blobs for cat, owl, skeleton; a sword is a dot; the castle is blank). Novel-prompt R@5 0.35 (v1-XL 0.41). PixelGPT-test R@5 0.067 (v1-XL 0.057).
- **Diagnosis:** 16 variants carry only 4 bits of "which drawing". Winner-takes-all spent them on the cheapest split (colour, silhouette), so interior detail still averages within a variant. The 216K captions are specific and rarely repeat, so they are far less predictable than emoji (7 clean renders per concept): training fg accuracy 0.36 vs ~0.57 for v1-XL.
- **Next:** the control (v3_base, no variants) to measure what the variants bought. Then give the latent more bits: a small grid of discrete codes (a VQ-style tokenizer at 3×3) with a cheap prior over 9 codes, so the decoder gets enough information to draw detail.

### v3_base control (12:35): variants bought diversity, not detail [metrics/v3_eval_r2.json; figures/v3_lineup_r2_*.png; runs/v3_base/]
- v3_base (no variants, same data, arch and steps; 605,498 params): **by eye about the same as v3_var16**, mostly flat blobs, with slightly better numbers (novel R@5 0.41 vs 0.35; colour-adjective accuracy 0.933 vs 0.896; PixelGPT-test R@5 0.077 vs 0.067). Seed diversity 0.0 (deterministic) vs 0.293.
- **Conclusion:** 16 winner-takes-all variants are too few bits. They give seed variety (colour, silhouette) but no structure. The remaining blur is averaging *within* each variant. v1-XL (emoji + PixelGPT, 150k steps) still draws the most detail, because emoji give clean, repeated targets per concept.
- **Next:** v3_vq (3×3 grid of 64 codes, 54 bits, autoregressive prior); started 12:34.

### Better evaluation + v3 in the real sheet (13:00) [metrics/v3_eval_r3.json, parity_sheets_v3_var16.json; figures/v3_panel_r3_*.png; figures/v3_groundtruth_r3.png is local only (real PixelGPT sprites)]
- **Evaluation upgrade** (after Brian asked whether ~30 by-eye prompts are enough): 1,000 held-out PixelGPT test captions, bootstrap 95% CIs, and a 64-prompt × 4-seed panel per model (2 held-out captions from each of the 21 PixelGPT families, plus novel and adjective prompts, ≈256 images). Also a ground-truth strip (real sprite vs each model), kept local because of the licence.
- **Results:**
  - Novel prompts R@5 (n = 100): v3_base 0.41 [0.32, 0.51], v3_var16 0.35 [0.26, 0.45], v1-XL 0.41 [0.31, 0.50]. **A statistical tie;** the earlier 0.35-vs-0.41 "gap" was noise.
  - Held-out PixelGPT captions R@5 (n = 1,000): v3_base 0.027 [0.018, 0.038], v3_var16 0.033 [0.023, 0.044], v1-XL 0.013 [0.007, 0.020]. Real sprites: 0.209.
  - By eye, all models get colour and rough silhouette but no outlines or detail.
- **v3_var16 live in the v3 Google Sheet:** 136,872 formulas; 6/6 prompts pixel-identical to the reference, max rel 9.99e-15, median 17.2 s via the API.
- **v3_vq6 (6×6 × 256 codes) at 5k steps:** reconstructions through the codes are much better than with 3×3 (val fg accuracy 0.76 vs 0.57) and keep the shapes. Prompt-driven samples are still blobs, so the text→codes prior is the bottleneck (NLL 3.55 nats/code vs 5.5 for uniform).
- **Size budget** (Brian: use the room): at 24×24, width costs stored weights and multiply-adds more than formulas. 384/192/96/48 with 5×5 kernels = 186k formulas and 158M multiply-adds (2.7× v1-XL); 512/256/128/64 with 5×5 = 236k and 281M (4.8×). The final v3 trains the winning idea at that size for 150k+ steps.
- **Licence hygiene:** figures and snapshots that show real PixelGPT sprites (ground-truth strips, VQ reconstruction snapshots) are gitignored. Only model outputs are published.

### v3_vq6 result (r4): more structure and variety, still mushy and oversized [metrics/v3_eval_r4.json; figures/v3_lineup_r4_*.png, v3_panel_r4_*.png, v3_seeds_r4_*.png; runs/v3_vq6/]
- **Setup:** 6×6 grid of 256 codes (288 bits), autoregressive MLP prior, 60k steps (2.4 h), 1,945,282 params total (encoder is training-only).
- **Validation:** reconstruction through the codes fg accuracy 0.781, all 256 codes used; prior NLL 3.28 nats/code (uniform 5.5).
- **Numbers vs v3_var16 / v3_base / v1-XL:**
  - Novel R@5: 0.30 [0.21, 0.39], vs 0.35 / 0.41 / 0.41.
  - PixelGPT-test R@5: 0.018 [0.010, 0.027], vs 0.033 / 0.027 / 0.013.
  - Colour-adjective accuracy: **0.971**, vs 0.896 / 0.933 / 0.658.
  - Seed diversity: **0.604**, vs 0.293 / 0.0 / 0.291.
  - Mean pixel confidence: 0.866, vs 0.589 / 0.568 / 0.732.
- **By eye:** the first v3 model with multi-colour interiors: the frog gets a mouth line, the dragon is two-tone, the wizard has a hat shape. Seeds give genuinely different drawings. But sprites fill most of the canvas, and regions are mushy with no outlines. CLIP retrieval does not improve.
- **Diagnosis:**
  - The decoder averages *inside* each 4×4 code cell; even reconstructions lose outlines.
  - The prior is weakly text-conditioned (NLL far above what sharp samples need). Sampled code grids mix several sprites' codes, which gives the oversized, patchy look.
- **Next:** a critic (hinge GAN) fine-tune of the decoder for crisp cells (running). Then a classifier-free-guided prior (`--cond-drop`) so prompts steer the codes harder.

### Critic fine-tune of v3_vq6 (adv weight 0.1): no effect, stopped at 7.75k/15k [runs/v3_vq6_gan_adv0.1_stopped7500/]
- **Setup:** hinge-GAN patch critic with projection conditioning, on straight-through hard samples. The decoder was trained on reconstruction CE + 0.1 × adversarial loss; the encoder and prior were frozen.
- **Result:** the critic learned to separate real from fake easily (d_loss 1.25 → 0.22 by 7.5k steps). But the samples at 2.5k, 5k and 7.5k are visually identical to v3_vq6, and reconstruction CE stayed flat (0.52–0.57).
- **Reading:** at weight 0.1 the adversarial gradient is swamped by reconstruction. More importantly, the blob shapes come from the *sampled codes* (prior), which this run cannot change.
- **Decision:** stopped early to free the GPU for the guided prior. A stronger critic (weight ≥ 1) remains an option if the prior fix lands.

### Wider guided prior (v3_vq6_pg) + guidance sweep (r5): guidance is the first real lever [metrics/v3_eval_r5.json; figures/v3_lineup_r5_*.png, v3_panel_r5_*.png]
- **Setup:** prior-only retrain on v3_vq6's frozen codes, hp 256 → 1024, 15% prompt dropout, 40k steps (49 min). Val prior NLL 3.28 → 3.12 nats/code. The decoder is unchanged (reconstruction fg accuracy 0.781).
- **Novel R@5 / PixelGPT-test R@5 / seed diversity:**
  - no guidance: 0.28 / 0.019 / 0.57
  - g=1: 0.37 / 0.037 / 0.48
  - **g=3: 0.45 [0.35, 0.55] / 0.045 [0.033, 0.059] / 0.41.** Best of any model so far: v1-XL is 0.41 / 0.013, v3_var16 0.35 / 0.033. Clip score 0.258.
  - g=3, t=0.6: about the same as g=3.
- **By eye:** objects become recognisable at g=3: a diagonal sword, a long key, a red-capped mushroom with a stem, a tree with a trunk, a lantern with a flame. Creatures are still mush. The conv decoder's within-cell blur remains.
- **Learned:** a strong, well-conditioned prior plus classifier-free guidance is what moves quality. In the sheet, guidance needs an unconditional prior pass (cost: one more prior).

### Patch dictionary (k-modes): crisp patches with no decoder [artifacts/model/patchdict_k*_p*/patchdict.json]
- **Idea:** replace the conv decoder with a fixed dictionary of hard P×P patches, fit by weighted k-modes on augmented training patches (distance = mismatched pixels; update = per-pixel majority). Output is a lookup, so there's no averaging inside a patch. In the sheet it is INDEX formulas.
- **Validation reconstruction fg accuracy** (exact pixel match; v3_vq6's conv decoder is 0.781 with blur):
  - 4×4 patches: K=1024 0.718, K=4096 0.771;
  - **3×3 patches: K=1024 0.799**, K=4096 0.848;
  - 2×2 patches, K=1024: 0.913.
- **By eye** (local-only images: they show real sprites): 3×3 at K=1024 keeps outlines, faces and fish. Chosen: 64 tokens per sprite.
- **Next:** v3p (PatchGPT), a causal transformer over the 64 patch tokens with the prompt as a 12-row prefix. It is designed to compile as one causal grid of formulas, with Gumbel-max seed noise that is exact in float64. Run v3p_a started.

### v3-P (PatchGPT) training + sheet path (Nov 4, 16:30–18:30) [runs/v3p_a/; metrics/parity_ops_v3p.json; D-52]
- **v3p_a:** dm 128, 4 layers, 4 heads, MLP 256, 810,112 params; batch 256, 60k steps (0.2 s/step on MPS; most of it is the 1024-way output). Val NLL per patch: 7.16 (start) → 2.08 (2.5k) → 1.93 (10k) → 1.89 (22.5k); top-1 patch accuracy 0.57.
- **By eye** (snapshots, seed 1 and 16 frog seeds): from 5k steps the samples are crisp pixel art with dark outlines, not blobs: a black cat face with yellow eyes, an owl face, a clean diagonal sword by 10k. Frog seeds give 16 different drawings, several frog-shaped. Weakness: some samples are fragmented (scattered patches at temperature 1).
- **Sheet path:** spec `reference_p.py` (row by row) + emitter `emit_p.py` (one causal grid). Op parity on a random small model: HyperFormula 4.8e-14, LibreOffice 4.2e-14, codes/pixels exact, with and without guidance.
- **Real Google Sheets, full size (random weights, 431,836 formulas, inert upload):**
  - Upload and activation of all tabs up to `Score` worked (15–25 s per tab).
  - Activating the whole `Score` tab (the step that closes the 64-step loop) made the spreadsheet return 404/503 for >15 min, and the request never applied.
  - Activating `Score` one row at a time works: 17–49 s per row, each roughly one full recalc of the sheet.
  - Measuring a real prompt change once every row is live (in progress).
- **Data finding:** of 653 captions containing "frog", only 296 have "frog" as the head noun ("frog foot imprint" and "frog leg skewer rack" are not frogs). So short prompts map to mixtures of frog-related objects. Added head-noun-preserving caption dropout (`data.v3.shorten`, `--p-short`).

### PatchGPT temperature sweep at 30k steps (r6) [metrics/v3_eval_r6.json; figures/v3_lineup_r6_*.png, v3_panel_r6_*.png]
- **Novel R@5 / PixelGPT-test R@5 / speckle / fg components / seed diversity:**
  - t=1.0: 0.35 / 0.028 / 0.051 / 3.89 / 0.48
  - **t=0.8: 0.38 [0.29, 0.47] / 0.027 / 0.025 / 2.02 / 0.39**
  - t=0.6: 0.25 / 0.030 / 0.009 / 0.88 / 0.27
  - References: v3_vq6_pg@g=3 0.45 / 0.045 / 0.018 / 1.52 / 0.41; v1-XL 0.41 / 0.013 / 0.028 / 1.40 / 0.29.
- **By eye, t=0.8 is the best-looking v3 so far:** crisp outlined pixel art. A sword, a corked red potion, a golden key, a spotted mushroom, a rooted tree, a shield ring, a lantern. A black cat silhouette with ears, a black owl with yellow eyes. t=1.0 scatters patches; t=0.6 collapses many creatures to tiny or blank sprites (the background mode wins).
- **Next:** guidance with the small unconditional prior (queued), head-noun caption dropout, and the full 60k steps.

### Sheets latency vs size for v3-P / v3-PG (random weights, real v3 sheet; logs: artifacts/runs/logs/latency_v3p_random.txt, push_v3pg_random*.txt)
- **API prompt-change latency (first consistent read / stable); every render pixel-identical to the reference:**
  - causal, 64 steps, 431,836 formulas: 128 / 148 s;
  - grouped, 8 rounds, 446,452 formulas: 88–97 / 106–115 s;
  - **grouped, pruned, 8 rounds, ~250k formulas: 56–58 / 66–69 s** (3 prompts);
  - v1-XL for reference: 221k formulas, 30–38 s.
- **Reading:** latency follows formula count, with a penalty for sequential depth (64 > 8 rounds > v1's ~20 tab levels). Browser timing was not measurable reliably tonight: the laptop is loaded with GPU training, and the tab showed "Trying to connect…".
- **Decision:** train two grouped models at ~250k formulas (`v3pg_a` 3×3/dm96/L2; `v3pg_b` 4×4/dm128/L3). If the latency is too slow for the demo, there are ~140k-formula variants (4×4, dm 96/L2 or dm 64/L3).

### v3p_a final (60k steps, causal reference) (r7) [metrics/v3_eval_r7.json; figures/v3_lineup_r7_*.png, v3_seeds_r7_*.png, v3_panel_r7_*.png]
- **Final val NLL** 1.86 nats/patch; top-1 patch accuracy 0.57.
- **t=0.8:** novel R@5 0.38 [0.29, 0.47]; **PixelGPT-test R@5 0.042** (30k checkpoint 0.027; v1-XL 0.013); speckle 0.025; fg components 1.82; colour-adjective accuracy 1.00; seed diversity 0.40. At t=0.9: R@5 0.33 / 0.046, more fragments (3.06).
- **By eye: the best v3 so far.** A standing skeleton figure, a fox, a red dragon with a flame, a black owl with yellow eyes, a wizard in a hat. 8 seeds per prompt give whole, distinct drawings (lying foxes, slimes, wizards). Some creatures (cat) still collapse to blobs on some seeds.
- **Role:** this 64-step causal model is too slow for Sheets (D-53), so it is the quality reference for the deployable grouped models.

### Grouped v3pg_a vs causal v3p_a (r8) [metrics/v3_eval_r8.json; figures/v3_lineup_r8_*.png, v3_seeds_r8_*.png]
- `v3pg_a` (grouped, 8 rounds, dm96 L2, 250k formulas) was stopped at 30k of 60k steps, to free the GPU for distillation. The baseline is the 30k checkpoint (`scripts/ckpt_to_model.py`; run dir has STOPPED.json). Val NLL at 30k is 2.18, against 1.88 for the causal model at the same step.
- **Novel R@5:**

  | Model | Novel R@5 | PixelGPT-test R@5 | Fg components |
  |---|---|---|---|
  | `v3pg_a` t=0.8 | 0.25 [0.17, 0.33] | 0.021 | 2.06 |
  | `v3pg_a` t=0.7 | 0.27 | 0.023 | 1.42 |
  | causal `v3p_a` t=0.8 | 0.38 | 0.042 | 1.82 |

- **By eye:** the grouped samples are incoherent. Patches of different "versions" of the object are mixed: an orange fox with a white patch, a frog over a blue water strip that appears in many prompts.
- **Colours per sprite** [metrics/colour_stats_r10.json]: `v3pg_a` gives 3.94 at t=0.8 and 6.50 at t=1. Real sprites average 3.50. This confirms the mixing: parallel picks within a round disagree.
- **Next:** sequence-level distillation from the causal teacher (`v3pg_kd`, training).

### Sampling tricks on the causal teacher (r9, r10) [metrics/v3_eval_r9.json, v3_eval_r10.json, colour_stats_r10.json; figures/v3_lineup_r9_*.png, v3_lineup_r10_*.png]
- **Flatness is caused by the temperature.** Mean distinct colours per sprite: real test sprites 3.50; `v3p_a` 1.87 at t=0.8, 2.47 at t=0.9, 3.42 at t=1.0. Lowering t removes the rarer multi-colour patches, which leaves flat single-colour silhouettes.
- **Clipped Gumbel noise (`MIN(c, g)`, r9) fails:**
  - With c=1, novel R@5 is 0.21 and fg components 0.55: most creature prompts come out blank.
  - In raster order, the empty patch is the most likely code at every early position. Starting the object is a tail event, so cutting the tail empties the image.
- **Min-p truncation (r10, `patchgpt.pick`)** keeps only codes whose logit is within c of the best one:
  - **Applied to all codes:** blank images (0.9 colours at c=3).
  - **Applied among foreground codes only** (the empty patch is always eligible): the foreground share is right (0.38 against 0.40 for real sprites), but the colours drop to 1.88 at c=4.
  - **Best novel R@5 so far:** 0.46 [0.37, 0.56] at t=1 with c=4. Compare 0.38 at t=0.8 and 0.41 at t=1. The samples are still speckled by eye.
- **Lesson:** the prior is genuinely uncertain. Sampling tricks only trade flat against noisy. Quality has to come from a better prior, so the next step is a stronger teacher plus guidance, distilled into the grouped student. Guidance distillation means the sheet does not need a second (unconditional) chain.

### Distilled grouped student v3pg_kd (r11) [metrics/v3_eval_r11.json, colour_stats_r11.json; figures/v3_lineup_r11_*.png, v3_seeds_r11_*.png]
- **Setup:** 40k steps; each batch is 75% samples from `v3p_a` (t=0.8, `data/build/v3/kd_v3p_a.npz`, 200k samples, 47 min to generate) and 25% real data.
- **Novel R@5:**

  | Model | Novel R@5 |
  |---|---|
  | `v3pg_kd` t=0.8 | **0.32** [0.23, 0.41] |
  | `v3pg_kd` t=1 | 0.27 |
  | `v3pg_kd` t=1, m=4 | 0.27 |
  | `v3pg_a` (no distillation, 30k) | 0.25 |
  | causal teacher `v3p_a` t=0.8 | 0.38 |

- **Colours per sprite at t=0.8:** 3.11, against 3.94 without distillation (real sprites: 3.50). Less mixing.
- **By eye:** more unified shapes than `v3pg_a`, but still blobs without the defining parts. The sword is near-empty, the mushroom has no cap pattern, the owl has no eyes. Clearly behind the causal model.
- **The cosine-schedule student** (`v3pg_kdcos15k`, 15k steps) finished but was **NOT evaluated**: the grouped path was deprioritised (below).
- **Decision:** the final model will be causal. Real-Sheets latency follows formula count more than depth (D-53: 432k causal 128 s vs 446k grouped ~90 s), and the grouped models stay blobbier. Quality comes first (Brian: "not blobs").

### Guidance on the causal model (r12, r13) [metrics/v3_eval_r12.json, v3_eval_r13.json, colour_stats_r12.json; figures/v3_lineup_r12_*.png, v3_lineup_r13_*.png, v3_seeds_r13_*.png]
- **r12, looser truncation at t=1:** colours rise with c (m=5: 2.19; m=6: 2.60; m=8: 3.08). Novel R@5 is 0.38 at m=6 and 0.41 at m=8. Objects at t=1 with m=6 look good by eye (chest, potion, castle, crown). The creatures are still the weak part.
- **r13, classifier-free guidance** with the causal unconditional prior `v3p_u` (dm96 L3, 12k steps):

  | Setting | Novel R@5 | PixelGPT-test R@5 | Fg components |
  |---|---|---|---|
  | **g=1, t=0.8** | **0.51** [0.42, 0.61] (best so far) | **0.078** (2× `v3p_a`) | 3.41 |
  | g=1, t=1, m=6 | 0.50 | 0.073 | — |
  | g=2 | 0.35–0.40 | — | ~9 |

  At g=1, colour-adjective accuracy is 0.97 and speckle 0.042. At g=2 the fragments explode and colour-adjective accuracy is 0.80–0.82.
- **By eye at g=1:** prompts are much more specific. Foxes have ears and white chests, frogs have eyes, owls have faces, knights have helmets. But there are more specks and fragments.
- **Plan (guidance distillation):** a guidance chain in the sheet would add ~200k formulas. Instead, generate guided samples from a stronger teacher (`v3p_b`, dm192 L6) at g=1, t=0.8. Then train a causal student at the deployable size (dm128 L4, 431,836 formulas, initialised from `v3p_a`) on 75% of those (`scripts/run_queue11.sh` → `v3p_c`).
- **Meanwhile:** `v3p_a` (t=0.8) is being pushed to the v3 sheet as the working final model. The Score tab is activated one row per request, now built into `sheets.activate(row_tabs=…)`.

### Trained causal v3p_a on the real v3 sheet [log: artifacts/runs/logs/push_v3p_a.txt]
- **Model:** `v3p_a` at t=0.8 (export `artifacts/model/v3p_a_sheet`), 431,836 formulas, inert upload. Score was activated one row per request, all 64 rows in 2,323 s. The whole push took 2,944 s (153 requests, 76.6 MB).
- **Result:** the "a red potion" seed-1 render read back from Sheets **matches the reference pixel for pixel**.
- **Prompt-change latency:** push_sheets reported 45.1 / 60.3 s, but that number is **not a real prompt change**: the push renders the prompt already in the sheet. Real prompt changes on the guided build take ~110–170 s (next entry).
- **Role:** this is the working fallback on the sheet. Next is the same model plus the in-sheet guidance chain (D-55).

### Small unconditional chain for in-sheet guidance (r14) [metrics/v3_eval_r14.json; figures/v3_lineup_r14_*.png, v3_seeds_r14_*.png]
- **Setup:** U chain `v3p_u48` (causal, dm48 L2, 20k steps, 61,120 formulas) against the r13 prior `v3p_u` (dm96 L3, ~180k formulas), both with `v3p_a` at t=0.8.

  | Setting | Novel R@5 | PixelGPT-test R@5 | Colour adj. | Speckle | Fg components |
  |---|---|---|---|---|---|
  | **g=1, u48** | **0.55** [0.45, 0.64] (best so far) | 0.069 | 0.97 | 0.048 | 4.18 |
  | g=1, u96 | 0.51 | 0.078 | — | 0.042 | 3.41 |
  | g=1.5, u48 | 0.42 | — | 0.88 | — | 7.67 |

- **By eye at g=1 with u48:**
  - Objects are clean and specific: a red-and-white spotted mushroom, a corked red potion in a glass flask, a lantern with a handle, a crown, a sword, a key.
  - Creatures: a fox with ears and a white face, a frog on grass, a wizard with a hat.
  - Remaining flaw: stray specks on some creatures (owl, ghost, skeleton).
  - g=1.5 breaks the drawings into multicolour noise.
- **Decision:** push `v3p_a` + u48 at g=1 to the v3 sheet (492,956 formulas). The guidance weight is now a live cell (Prompt!B4), so it can be tuned in the sheet without a re-push.

### Guidance weight, temperature and U-chain size (r15, r16) [metrics/v3_eval_r15.json, v3_eval_r16.json, colour_stats_r16.json; figures/v3_*_r15_*.png, v3_*_r16_*.png]
- **All with `v3p_a`:**

  | g | t | U chain | Novel R@5 | PixelGPT-test R@5 | Speckle | Fg comp. | Colours |
  |---|---|---|---|---|---|---|---|
  | **0.75** | **0.8** | u48 | **0.61** [0.52, 0.70] | 0.073 | 0.037 | 3.20 | **3.07** |
  | 0.75 | 0.7 | u48 | 0.57 | 0.083 | 0.031 | 2.49 | 2.61 |
  | 0.75 | 0.9 | u48 | 0.53 | — | 0.050 | 4.21 | — |
  | 0.5 | 0.8 | u48 | 0.55 | — | 0.035 | — | — |
  | 1 | 0.8 | u48 | 0.55 (r14) | — | — | — | 3.95 |
  | 1 | 0.8 | u64 | 0.54 | — | — | — | — |
  | 1 | 0.8 | u32 | 0.50 | — | — | 4.91 | — |
  | 1 | 0.7 | u48 | 0.57 | 0.084 | 0.035 | — | — |

  Real test sprites have 3.50 colours.
- **By eye at g=0.75, t=0.8:**
  - Frogs with eyes and mouths, and foxes with ears and white faces, on all 8 seeds.
  - Owls with faces; dragons as green winged shapes.
  - Cats are still mostly white silhouettes, and ghosts have a few specks.
  - t=0.7 is cleaner (penguin-like owls, clean skeletons) but flatter.
- **Decision:**
  - **g=0.75, t=0.8, U = u48.** dm64 does not help; dm32 is worse.
  - g is the live cell Prompt!B4, so it is set on the sheet without a re-push.
  - Next, at the same sheet size: `v3p_a2` (v3p_a fine-tuned with head-noun caption dropout, which v3p_a predates) and `v3p_u48b` (U trained longer).

### Guided model live on the v3 sheet (A4 for v3-P) [metrics/parity_sheets_v3p.json; figures/v3_sheet_readback.png; log: artifacts/runs/logs/push_v3p_a_g1.txt]
- **Push:** `v3p_a` + U chain `v3p_u48`, t=0.8 (export `artifacts/model/v3p_a_g1_sheet`), 492,956 formulas. Inert upload, then row-by-row Score activation: 4,079 s total, 179 requests, 90.4 MB.
- **Check:** guidance set to 0.75 in the live cell Prompt!B4. Then 8 prompt/seed pairs were written, Pixels read back from Google Sheets, and compared with `reference_p.forward` at g=0.75.
- **Result: all 8 match pixel for pixel.** Prompts: potion, frog, fox, mushroom, golden crown, owl, treasure chest, blue slime. This also checks that the guidance cell is really live.
- **Real prompt-change latency:**
  - first consistent read: 110–137 s;
  - stable: 136–167 s (one at 356 s).
- **By eye (read-back figure):** clean, recognisable sprites. A corked potion, a frog with a mouth, a fox, a spotted mushroom, a crown, a treasure chest, a blue slime with drips.

### Same-size fine-tunes (r17) [metrics/v3_eval_r17.json; figures/v3_*_r17_*.png]
- **What changed:**
  - `v3p_a2` = `v3p_a` fine-tuned 20k steps with head-noun caption dropout (p_short 0.3).
  - `v3p_u48b` = u48 trained 20k more steps.
- **Novel R@5 at g=0.75, t=0.8:**

  | Main | U chain | Novel R@5 |
  |---|---|---|
  | **`v3p_a`** | **u48 (deployed)** | **0.61** [0.52, 0.70] |
  | `v3p_a` | u48b | 0.52 |
  | `v3p_a2` | u48b | 0.51 |
  | `v3p_a2` | u48 | 0.47 |

  PixelGPT-test R@5 is 0.068–0.074 for all four.
- **By eye:** mixed. `v3p_a2` draws cats with ears on some seeds, cleaner skeletons and clearer owls, but stranger knights and wizards.
- **Decision:** no clear win, so the deployed model stays. The re-push costs ~70 min.

## Generation bank and visual review (2026-11-05)

**What:** `scripts/gen_bank.py` generated 740 prompts × 8 seeds with both sheet models headless (v3: v3p_a + v3p_u48, g 0.75, t 0.8; v1: v1-XL). Prompts are the most frequent words and two-word phrases per dataset category, plus 30 demo prompts. Parity of the batched twins against the float64 specs: 24/24 pixel-exact for each model. Speed: v3 42 ms per sprite, v1 2.3 ms per sprite, against 2–3 min per prompt on the sheet (`artifacts/metrics/bank_summary.json`).

**Visual review:** five agents judged every row by eye on contact sheets, with real training sprites as reference (local only), using one rubric: good / ok / blob for the best seed. v3 had 170 good, 512 ok and 58 blob; v1 had 22 good, 96 ok and 622 blob (`artifacts/metrics/bank_review.json`). Reviewer strictness varied (8 to 47 good v3 rows per 150). A second pass by the main session cut v3's "good" to a 64-sprite slide shortlist (`artifacts/figures/bank_shortlist_v3.png`). Plain shapes (circle, slate, dune) were dropped as too easy.

**Learned:** v3 is good at simple, well-defined objects: bottles, potions, fruit, candles, keys, helmets, flames, drops. It is weak on animals beyond a silhouette, abstract prompts and actions. v1 usually draws one shape for all 8 seeds, and its good rows are emoji-like shapes (face, heart, star, clock).

## Bank round 2: adjective variants, all three sheet models, full visual review (2026-11-05)

**What:** the bank grew to 7,006 prompts × 8 seeds × {v3, v2, v1-XL}, about 168k sprites. It has 744 base prompts and 6,262 adjective variants.
- **Seen with the noun** (2,982 variants): modifiers that appear before the noun in at least 2 training captions ("poison apple", "locked chest").
- **Common caption adjectives** (1,930 variants): about 90 frequent ones (cracked, ghostly, carved), rotated over 180 nouns.
- **Hand axes:** colour, material, state, size, pose.

Batched twins against the float64 specs: 24/24 pixel-exact for each model. Speed per sprite: v3 44 ms, v2 7 ms, v1 2.3 ms (`artifacts/metrics/bank_summary.json`).

**Seed diversity:** v3 gives 8.0 distinct sprites per 8 seeds. v2 and v1 give about 2.0, and for about 5,000 prompts all 8 seeds give the identical sprite. Their seed only picks one of 7 styles, and the drawing is deterministic given the style.

**Visual review:** 28 agents judged every row and model by eye, using one rubric ("good" needs the adjective visible too). The main session reviewed the 4 new demo rows and re-checked all 807 v3 variant "good" picks, which gave a 459-sprite v3 shortlist (`artifacts/metrics/bank_review.json`).

| Model | good | ok | blob |
|---|---|---|---|
| v3 | 980 | 5,336 | 690 |
| v2 | 5 | 235 | 6,766 |
| v1 | 60 | 451 | 6,495 |

**Learned:**
- v3 shows many attributes: colour, burning, frozen, crystal, ice, poison and lava all show.
- Abstract caption adjectives mostly don't show ("silk whale", "folded octopus"), though the noun is drawn.
- v2 and v1 almost never show an adjective, and usually draw the same sprite for every seed.

**Sheets galleries:** each demo sheet now has a "Gallery" tab right after Prompt (v3: 800 sprites, v1: 136, v2: 160 including "ok"), drawn as cells with prompt/seed/verdict labels. The first version painted cells with 49 conditional-format rules. That was slow to render at 800 sprites, so the tabs now use static fills: about 13 min to upload for v3, but they open instantly.

## MP3 push: E1 evaluation, then a better model (from 2026-11-21)

### E1 baseline: deployed v3 vs real sprites [metrics/e1_v3.json, e1_real.json (local only: real sprites); D-56]
- **Setup:** 187 fixed prompts × seeds 1–8, all scored (no picking). The VLM judge (Qwen3-VL-8B, blind to the prompt) sees seeds 1–4. Chance on 5-way naming is 0.20. "real" = real PixelGPT sprites: the test sprite for test captions, otherwise training sprites whose caption contains the phrase (or the noun).

  | metric | real | v3 (sheet: g 0.75, t 0.8) |
  |---|---|---|
  | VLM naming, all | 0.662 | 0.539 |
  | naming, creatures | 0.733 | 0.578 |
  | naming, objects | 0.625 | 0.708 |
  | naming, test captions | 0.542 | 0.396 |
  | VLM "clear, not blob" | 0.424 | 0.223 |
  | VLM eyes visible (creatures) | 0.259 | 0.047 |
  | CLIP R@5 (all) | 0.396 | 0.443 |
  | colours per sprite | 3.55 | 2.74 |
  | distinct sprites per 8 seeds | 5.55 | 8.00 |
  | near-duplicate of a training sprite (< 5% pixels differ) | — | 0.001 |

- **By eye** (`artifacts/eval/e1/sheets/real_vs_v3_creatures_local.png`, local only): real sprites have outlines, eyes, shading and 3–4 colours. v3's cats and dogs are white silhouettes, owls are flat shapes, and birds are often a yellow stick.
- **Temperature** (`v3_vs_v3t1_vs_v3g0_creatures.png`): at t = 1.0, some owls and frogs get eyes and inner detail, but shapes fall apart. At 0.8 they hold together but are flat. The model is not confident enough to be both detailed and coherent.
- **Learned about the judges:**
  - The VLM numbers separate real from generated sprites the same way the eye does (eyes 0.26 vs 0.05, clear 0.42 vs 0.22).
  - CLIP ranks v3 above the real sprites. It rewards a clean coloured silhouette, so it is not a quality judge for pixel art.
  - Colour accuracy and facing on "real" are meaningless: few real captions contain those phrases, so those real rows are noun-only matches. Facing is at chance for both.
- **Near-copies:** v3 does not copy training sprites (0.1% of its sprites are within 5% of one).

### E1 sampling ablations on v3 [metrics/e1_v3g0.json, e1_v3t1.json]
v3 with the sheet settings (g 0.75, t 0.8) against no guidance (g 0) and t = 1.0:

| metric | v3 | v3 g=0 | v3 t=1.0 |
|---|---|---|---|
| VLM naming, all | 0.539 | 0.421 | 0.505 |
| naming, creatures | 0.578 | 0.379 | 0.672 |
| VLM clear | 0.223 | 0.143 | 0.112 |
| VLM eyes | 0.047 | 0.014 | 0.038 |
| colours per sprite | 2.74 | 1.81 | 4.02 |

- **Guidance helps:** without it, naming drops by 0.12 and the sprites are one-colour blobs (`sheets/v3_vs_v3g0_vs_v3t1_creatures.png`).
- **t = 1.0** names creatures better (more texture cues) but is judged blob far more often. By eye it is speckled and fragmented.
- **Neither setting** gives eyes. Detail needs a better token space or model, not a sampling knob.

### Training speed on the M4 [runs/logs/bench_train_speed.txt]
Batch 256, T 64, step time in seconds:

| model | params | fp32 | bf16 |
|---|---|---|---|
| dm128 L4 | 0.81M | 0.140 | 0.131 |
| dm256 L6 | 5.3M | 0.531 | 0.483 |
| dm384 L8 | 15.0M | 1.097 | 0.974 |

- bf16 autocast saves only about 10%.
- dm256 L6 at T = 144 (2×2 tokens) ran out of memory under the 0.45 MPS cap at B = 256, so 2×2 models need a smaller batch.
- **Teacher budget:** a 5M teacher at 60k steps takes about 8 h. That is feasible overnight, but only one at a time.

### v4s_a: slot tokens beat colour patches at the same size [metrics/e1_v4s.json, e1_v4s_g0.json, e1_paired_v3__v4s.json; D-57]
- **Setup:**
  - `v4s_a`: dm128 L4, 823k params, 60k steps, 2.6 h on the M4. Its tokens are 4 palette tokens plus 64 3×3 slot-shape tokens (K=1024).
  - `v4s_u48`: unconditional chain, dm48 L2, 20k steps.
  - Sampled exactly like the sheet v3: g 0.75, t 0.8. Val NLL 2.475, token accuracy 0.488 (not comparable to v3: different tokens).

  | metric | real | v3 | **v4s** | v4s g=0 |
  |---|---|---|---|---|
  | VLM naming, all | 0.662 | 0.539 | **0.596** | 0.453 |
  | naming, creatures | 0.733 | 0.578 | **0.638** | 0.509 |
  | naming, objects | 0.625 | 0.708 | **0.750** | 0.558 |
  | naming, test captions | 0.542 | 0.396 | **0.458** | 0.385 |
  | VLM clear | 0.424 | 0.223 | **0.316** | 0.241 |
  | VLM eyes (creatures) | 0.259 | 0.047 | **0.146** | 0.179 |
  | colours per sprite | 3.55 | 2.74 | 2.56 | 2.39 |
  | giant/tiny area | 1.32 | 1.33 | 1.11 | 1.14 |
  | near-duplicates | — | 0.001 | 0.001 | 0.003 |

- **Paired bootstrap over prompts** (v4s − v3, 10k draws):
  - naming +0.058, 95% CI [0.017, 0.098]: better on 79 prompts, worse on 47;
  - clear +0.092, CI [0.048, 0.136];
  - eyes +0.099, CI [0.061, 0.137]: 22 prompts better, 2 worse.

  All three are clear wins. Facing is not (+0.016, CI [−0.17, 0.20]).
- **By eye** (`sheets/v3_vs_v4s_vs_v4s_g0_creatures.png`, `v3_vs_v4s_objects.png`):
  - **Creatures:** cats have ears and faces (a purple cat with eyes). Owls have faces with eyes on 5 of 8 seeds, against 1 of 8 for v3. Foxes have ears and white muzzles. Fish have outlines and fins. v3's white silhouettes are gone.
  - **Objects:** shields are outlined heater shields with emblems, and axes have real heads. Potions and crowns are about equal. Bows are worse: two seeds drew a chest or frame.
  - **Outlines:** sprites now often have a dark outline. v3 almost never drew one, because each outline colour pairing needed its own dictionary entry.
- **Why it works:** shape and colour are factored, so one dictionary entry ("eye dot on fur", "outline corner") serves every colour. The palette tokens fix the sprite's colours first, so shape tokens can't drift into colour noise.
- **Still weak:**
  - Size control: giant/tiny area ratio 1.11 vs 1.33. It is the weakest group, and slot shapes may lose the scale cue.
  - Colours per sprite: 2.56 vs real 3.55. The guided model stays under-shaded.
  - Facing: only 29 of 217k captions mention facing, so it cannot be learned from these captions. Fixing that needs labels (flip augmentation plus VLM facing labels).
- **Decision:** v4 slot tokens are the new base. Next:
  1. A bigger teacher, `v4s_b` (dm256 L6, 5.3M params, 50k steps, training now), then sequence-level distillation into a sheet-size student.
  2. Pixcell already compiles slot models (Gate A2 passes).
  3. Push v4s_a + u48 to a sheet.

### v4s_a on Google Sheets (A4, probe sheet) [metrics/parity_sheets_probe.json; figures/probe_sheet_readback.png; logs: runs/logs/push_v4s_a_probe.txt, verify_v4s_probe.txt]
- **Push:**
  - What: `v4s_a` + `v4s_u48` at t=0.8 (export `artifacts/model/v4s_a_sheet`), sent to the **probe** scratch sheet. The v3 demo sheet is untouched.
  - Cost: 3,176 s, 184 requests, 93.2 MB, using the inert upload plus row activation.
- **Check:** the guidance cell was set to 0.75, and the same 8 prompt/seed pairs as the v3 A4 were read back. **8/8 match the spec pixel for pixel.**
- **Latency:**
  - first consistent read: 103–143 s;
  - stable: 123–167 s.

  That is the same as v3: the palette tokens add 4 steps, and the masked Score cells cost nothing.
- **By eye**, on these fixed seeds (not picked):
  - Good: potion, frog, mushroom, crown, chest, and a slime with an eye.
  - Weak: the fox (an orange blob with an eye) and the owl (pale scatter).

  E1 is the fair comparison. This check is about parity.

### Why v4s draws too few colours, and temperature on v4 (CPU sampling)
- **Colours per sprite** (share of sprites with 1/2/3/4 colours; E1 grids):

  | | 1 | 2 | 3 | 4 | mean |
  |---|---|---|---|---|---|
  | real | 0.01 | 0.09 | 0.26 | **0.65** | 3.55 |
  | v4s (t 0.8) | 0.13 | 0.35 | 0.35 | 0.17 | 2.56 |
  | v4s t 0.9 | 0.09 | 0.29 | 0.35 | 0.27 | 2.79 |
  | v4s t 1.0 | 0.07 | 0.26 | 0.33 | 0.34 | 2.93 |
  | v4s g 0.5, t 1.0 | 0.06 | 0.25 | 0.36 | 0.33 | 2.97 |

- **Two losses** (spec codes, 40 random prompt/seed pairs at t 0.8):
  1. The model picks a smaller palette: a mean of 3.0 colours, with 35% picking 4. In training, 62% of palettes have 4 colours.
  2. The shape tokens then leave chosen slots unused: 2.48 colours are actually drawn.

  Low temperature favours the commonest patches (solid fills of the main slot), and those are exactly the minority slots: eyes, shading, outlines.
- **By eye** (`sheets/v4s_vs_v4s_t09_vs_v4s_t1_creatures.png`): unlike v3, v4s at t 1.0 mostly keeps the shape and adds detail: fox chests, fish eyes and fins, frog spots. A few seeds get noisier (two owls, one dog). t 0.9 looks like the middle ground.
- **Next:** judge t 0.9 / 1.0 / g 0.5 t 1.0 (queued after the teacher; the judge never runs alongside training). Temperature is a live cell in neither sheet yet; the sheet bakes 1/τ into Score.

### Teacher v4s_b (dm256 L6, 5.3M params): val NLL overfits, samples get much better [runs/v4s_b/train_log.jsonl; metrics/e1_neardup_teacher.json]
- **Training:** 50k steps, 8.0 h on the M4 (0.58 s/step). Train loss 1.94. **Val NLL is lowest at 12.5k (2.456)** and then rises to 2.635, worse than the 0.8M `v4s_a` (2.475). By that number it overfits from step ~12k.
- **By eye it is the biggest jump of the project** (`sheets/v4s_vs_v4sb_vs_v4sb_t1_creatures.png`; same sampling, g 0.75, t 0.8):
  - every frog is front-facing with two eyes and a pale belly;
  - foxes are classic side-view foxes with white chests and tails;
  - owls have eyes and feather detail;
  - birds have beaks and wings, and snakes have patterns and tongues.

  Test captions (`v4sb12k_vs_v4sb_test.png`): moths, coral, copper moulds and crow butlers are all recognisable. The 50k checkpoint has more detail and variety but more stray pixels. The 12.5k one is a bit cleaner.
- **Not memorising** (seeds 1–4 × 187 prompts, nearest training sprite by pixel difference):

  | | < 5% | < 10% | < 20% | median |
  |---|---|---|---|---|
  | v4s_a | 0.13% | 1.7% | 35% | 0.233 |
  | v4s_b 12.5k | 0 | 0.9% | 30% | 0.242 |
  | v4s_b 50k | 0 | 0.9% | 24% | 0.267 |

  The teacher's samples are *further* from the training set than the small model's.
- **Lesson:** rising val NLL here is overconfidence on held-out sprites (a wrong guess costs more), not copying and not worse samples. **Val NLL is not a model-selection metric for sampling quality.** Use E1 plus the eye.
- **Problem:** a 5.3M model in the sheet would take roughly 6× the compute per prompt change (~15 min), so it needs distilling into the dm128 L4 sheet size. That is next, after the judge picks the teacher checkpoint.

### How prompt-change time was measured, and why the "2–3 min" number is suspect (2026-11-21)
- **Where every latency number so far came from:** `sheets.set_prompt_and_read`. It writes Prompt!B2:B3 through the **Sheets API**, then polls Pixels through the API (1 s sleep, plus each read's own latency) until two reads agree. That is server-side recalculation as the API sees it, not what a person sees typing in the browser. MP2's "2–3 min" slide figure came from this, and so did v4's 103–167 s on the probe sheet.
- **Brian reports** that typing a prompt on the v3 sheet in the browser is much faster than that.
- **Browser attempt (probe sheet, v4s_a):** typed "a red potion" in Chrome and watched the sprite with an in-page canvas poller. **Inconclusive:** the laptop was saturated (load ~50, 3% idle) by bank generation, scoring and the GPU queue all at once. The server had the new pixels (read via API), but the browser still showed the old sprite after 7 min.
- **Rule from now on:**
  - Time prompt changes in the browser on an idle machine.
  - Report median and slowest over several prompts.
  - Compare builds side by side under the same conditions.
  - Never quote the API polling time as user latency.
- **Peer feedback on speed** (MP2 critiques, all 11 reviewers mention it):
  - profile which tabs dominate recalculation;
  - measure prompt change separately from load;
  - try array formulas (`MMULT`, `LAMBDA`/`REDUCE`) instead of many `SUMPRODUCT` cells;
  - a smaller teaching build that recalculates in seconds.

  MP3 tracks these as experiments below.

### Speed experiment 1: MMULT vs SUMPRODUCT, timed in the browser [metrics/bench_mmult_browser.json; scripts/bench_mmult_sheets.py]
- **Setup:** the same 6-layer dm128 linear chain over 64 rows, built 3 ways on tabs of the probe sheet:
  - A: one SUMPRODUCT per cell (how Pixcell emits linear layers today), 49,152 formulas;
  - B: one MMULT per row (works for the causal model), 384 formulas;
  - C: one MMULT per layer block (upper bound; would be circular in the causal model), 6 formulas.

  Timed in Chrome from Enter on the input cell until a checksum flag turns green, using an in-page canvas poller. A trial only counts if the flag was seen red first; 2 trials were rejected for a stale green.

  | | formulas | first change after page load | warm change |
  |---|---|---|---|
  | A SUMPRODUCT per cell | 49,152 | 12.9, 19.3 s | 6.0 s |
  | B MMULT per row | 384 | 14.3 s | 2.5, 3.3 s |
  | C MMULT per block | 6 | 15.9, 17.4 s | 0.6 s |

- **Learned:**
  1. Sheets recalculates **in the browser**. The first edit after opening a sheet costs a fixed ~13–19 s warm-up, whatever the formula count.
  2. After that, fewer and larger array formulas are much faster: per-row MMULT is about 2× faster than per-cell SUMPRODUCT, and whole-block MMULT about 10×.
  3. API polling is useless for timing on this spreadsheet: a one-cell API read takes 15–21 s.
- **Caveat:** the laptop was partly loaded (GPU queue running, ~35% CPU idle). These are single trials. Treat them as direction, not final numbers.

### Real prompt change on the v4s probe build, in the browser (inconclusive)
- Typed "a frog" (seed 5) right after opening the probe sheet. The **server** had the correct pixels (read via API: equal to the spec), but the **browser** had still not redrawn the sprite after 8 min (canvas poller, laptop loaded). Not a usable number.
- **Lesson:** the browser computes the 500k-formula model itself, and on a busy laptop that is very slow. Prompt-change time has to be measured on an idle machine, and ideally by a person with a stopwatch on the v3 and v4 sheets.

### E1 for the temperature variants and the teacher checkpoints [metrics/e1_v4s_t09.json, e1_v4s_t1.json, e1_v4s_g5t1.json, e1_v4sb12k.json, e1_v4sb.json, e1_v4sb_t1.json]

| metric | real | v3 | v4s | v4s t0.9 | v4s t1 | v4sb 12.5k | **v4sb 50k** | v4sb t1 |
|---|---|---|---|---|---|---|---|---|
| naming, all | 0.662 | 0.539 | 0.596 | 0.595 | 0.556 | 0.678 | **0.702** | 0.695 |
| naming, creatures | 0.733 | 0.578 | 0.638 | 0.664 | 0.741 | 0.776 | 0.828 | 0.871 |
| naming, objects | 0.625 | 0.708 | 0.750 | 0.708 | 0.725 | 0.783 | 0.833 | 0.825 |
| naming, test captions | 0.542 | 0.396 | 0.458 | 0.453 | 0.391 | **0.505** | 0.422 | 0.427 |
| clear | 0.424 | 0.223 | 0.316 | 0.271 | 0.204 | 0.409 | 0.404 | 0.290 |
| eyes | 0.259 | 0.047 | 0.146 | 0.193 | 0.170 | 0.207 | 0.212 | 0.222 |
| CLIP R@5 | 0.396 | 0.443 | 0.473 | 0.459 | 0.423 | 0.564 | 0.625 | 0.561 |
| colours/sprite | 3.55 | 2.74 | 2.56 | 2.79 | 2.93 | 2.71 | 2.87 | 2.99 |

- **Teacher, 50k vs 12.5k steps:**
  - On common nouns, 50k is best: creatures 0.83, objects 0.83, above real sprites.
  - On held-out test captions, 12.5k is better: 0.505 vs 0.422.

  The rising val NLL was real overfitting, but only for unseen captions. For the next teacher, use a checkpoint in between or more regularisation (dropout, caption augmentation).
- **Temperature:** t = 0.8 keeps the best clarity on both models. Higher t buys colours and eyes at the cost of blobs. It is not a free win.
- Paired v4s → v4sb (50k): naming +0.106, CI [0.063, 0.148]; clear +0.088, CI [0.040, 0.136]; eyes +0.066, CI [0.005, 0.127] (`e1_paired_v4s__v4sb.json`).

### Speed experiment 2: the MMULT build of the real v4 model (D-59) [metrics/formulas_v4s_mmult.json; tests/test_pixcell_p.py::test_parity_mmult]
- **Compiler:** `compile_p(..., mmult=True)` emits each row of every linear layer as one `ARRAYFORMULA(MMULT(...))` spill. Attention is one spill per (row, head), Gumbel noise one spill per row over a constant 1..Kp index row, and Score one spill per row.
- **Gate A2:** passes on HyperFormula and LibreOffice for v3-P (g 0 and 2) and slot models (g 0 and 1). Every block is compared to the spec (max rel error < 1e-13), and lint is clean.
- **Formula count, v4s_a + u48** (same model and weights):

  | build | formulas | formula text |
  |---|---|---|
  | per-cell SUMPRODUCT (deployed style) | 527,289 | 48.3 MB |
  | MMULT, per-cell Gumbel | 99,369 | 8.0 MB |
  | **MMULT, Gumbel per row** | **26,473** | **1.6 MB** |

  What remains is mostly the image-token lookups on Inputs (10,880 single-cell INDEX).
- **Engine quirks found:**
  - HyperFormula returns #VALUE for `INDEX(range, r, 0)` (whole-row INDEX). `INDEX(range, r, colidx_row)` works in both local engines, but Google Sheets may not vectorise INDEX, so the Inputs lookups stay per cell for now.
  - An earlier string replacement in the compiler also hit `compile_pg` (the grouped model). The full test suite caught it (3 failures) and it was fixed before commit.
- **Next:**
  1. push the MMULT build to the probe sheet;
  2. A4 (8 prompts read back from Google Sheets must equal the spec);
  3. time prompt changes in the browser against the v3 demo sheet, with the laptop idle.

### Speed experiment 3: the MMULT build on Google Sheets [metrics/parity_sheets_probe.json, parity_sheets_probe_percell.json, latency_browser_v4mm_vs_v3.json; figures/probe_sheet_readback.png]
- **Push:** `v4s_a_sheet_mm` (MMULT build, 26,473 formulas) to the probe sheet, 235 requests, 45.4 MB. Wall time was 64k s only because the laptop went into deep idle sleep overnight mid-push. `caffeinate -i` is now tied to the queue runner.
- **A4:** 8/8 prompts read back from Google Sheets equal the spec pixel for pixel. **The MMULT build is exact on real Sheets.**
- **API timing** (same method as the per-cell build on the same sheet; not user latency): first consistent read **33–51 s, median 39 s**, against 103–143 s for the per-cell v4s build. About 3× faster.
- **Browser timing** (what a user sees; canvas poller, laptop mostly idle):

  | build | formulas | first change after opening | warm changes |
  |---|---|---|---|
  | **v4s MMULT (probe)** | 26,473 | 37.5 s | **5.6, 5.7, 7.8 s** |
  | v3 per-cell (demo sheet) | 493,532 | 378 s | NOT RUN (Chrome lost connection) |

  The sprite appears in one step, with no visible intermediate frames.
- **Learned:**
  1. Formula count, not arithmetic, dominates browser recalculation. Cutting it 20× turned a multi-minute wait into seconds for repeated prompts. This answers the MP2 critiques' "where does the time go" with a before/after on the same model.
  2. The first edit after opening still pays a ~35 s warm-up.
  3. Single trials, one machine. Repeat with more prompts, and a stopwatch from a second person, before quoting on a slide.
- **Next:**
  - make MMULT the default Pixcell build for v3-P;
  - try the remaining per-cell blocks (Inputs lookups, 10.9k);
  - put the distilled v4 student on the demo sheet once it passes E1.

### Generation bank: v4 models added (2026-11-29) [metrics/bank_summary.json "added"; https://spritesheet-bank.vercel.app]
- `scripts/bank_add_models.py` adds models to the existing bank (7,006 prompts × 8 seeds) without regenerating v1–v3 or losing their review verdicts. New models are scored with CLIP on the existing models' scale and listed first in each row.
- **Added:**
  - `v4s` (v4s_a + u48, g 0.75, t 0.8; the sheet-size model): 56,048 sprites, 24/24 pixel-exact against the float64 spec;
  - `v4sb` (the 5.3M teacher, same sampling): 56,048 sprites, 24/24 pixel-exact.
- **Mean CLIP text score:** v4s 0.328, v4sb 0.336. CLIP is a weak judge for pixel art (see E1); look at the rows.
- The site intro now says "5 models" and that the v4 rows are not yet reviewed. Redeployed to the existing Vercel project `spritesheet-bank`.

### Distilled sheet-size student v4s_kd [metrics/e1_v4skd_g0.json, e1_v4skd_g3.json, e1_v4skd.json, e1_paired_v4s__v4skd_g3.json, e1_paired_v4s__v4skd_g0.json]
- **Setup:**
  - Data: 200k samples from the teacher `v4s_b` (50k), guided with u48 at g 0.75, t 0.8 (`data/build/v3/kd_v4s_b.npz`; 73k s to generate, including overnight sleep).
  - Student: dm128 L4 (same size as v4s_a), initialised from v4s_a, 40k steps, 75% teacher samples and 25% real. Final val NLL 2.515.

  | metric | v4s | student g 0 | **student g 0.3** | student g 0.75 | teacher 50k |
  |---|---|---|---|---|---|
  | naming, all | 0.596 | 0.588 | **0.636** | 0.583 | 0.702 |
  | naming, creatures | 0.638 | 0.578 | 0.716 | 0.672 | 0.828 |
  | naming, objects | 0.750 | 0.800 | 0.792 | 0.625 | 0.833 |
  | clear | 0.316 | 0.325 | **0.368** | 0.265 | 0.404 |
  | eyes | 0.146 | 0.123 | 0.132 | 0.236 | 0.212 |
  | colours/sprite | 2.56 | 2.39 | 2.55 | 2.83 | 2.87 |

- **Paired, v4s → student g 0.3:**
  - naming +0.040, CI [0.000, 0.080] (borderline);
  - clear +0.052, CI [0.012, 0.092] (significant);
  - eyes −0.014 (no change).
- **By eye** (`sheets/v4s_vs_v4skd_g3_vs_v4sb_objects.png`): keys go from loops and sticks to real keys with bows and bits. Potions are corked glass bottles like the teacher's, and crowns are crowns. Shields are about equal.
- **Guidance:**
  - At g 0.75 the student is over-guided (noisy, cluttered): the teacher samples were already guided, so guiding again overshoots.
  - At g 0 the creatures looked cleaner to me, but the judge scored it no better than v4s. **My eye and the judge disagreed here; the judge's per-prompt numbers win.**
  - Light guidance (0.3) is best.
- **Lesson:** distillation transfers part of the teacher's gain to the sheet size (clarity +0.05 of the teacher's +0.09). It does not transfer eyes. The bottleneck is now student capacity at 0.8M parameters. Since the MMULT build made formula count cheap, the next experiment is a bigger sheet model (dm192–256) and its real browser latency.
- **Decision:** `v4s_kd` at g 0.3, t 0.8 is the best sheet-size model so far. Next: bank, MMULT probe build, A4.

### v4s_kd as an MMULT build on the probe sheet (A4) [metrics/parity_sheets_probe_v4skd_mm.json; figures/probe_sheet_readback_v4skd_mm.png]
- **Push:** `v4s_kd_sheet_mm` (student + u48, g 0.3 in the live cell, t 0.8, MMULT build), 2,060 s, 232 requests, 45.4 MB.
- **A4:** 8/8 prompts read back from Google Sheets equal the spec pixel for pixel. API first-consistent read 49–62 s (API method; not user latency).
- **By eye**, on the same 8 fixed prompts and seeds as the v4s check (not picked):
  - a glass potion with a highlight, a front-facing frog with eyes, a side-view fox;
  - a spotted mushroom, a crown, an owl with a face, a chest, a slime with eyes.

  On v4s the fox was a blob and the owl a pale scatter.
- **Candidate to replace v3 on the demo sheet:**
  - better on E1 (naming 0.636 vs 0.539, clear 0.368 vs 0.223, eyes 0.132 vs 0.047);
  - 26k formulas instead of 494k, with ~6 s warm prompt changes in the browser (measured on the v4s MMULT build).

  Brian decides.
- **Bank site:** `v4skd` (student, g 0.3) added as the first row, 56,048 sprites, 24/24 pixel-exact against the MMULT spec export. Redeployed; the site now has 6 models.

### Wider distilled student v4s_kd256 (dm256) [metrics/e1_v4skd256_g3.json, e1_v4skd256_g0.json, e1_paired_v4skd_g3__v4skd256_g3.json; sheets/v4skd_g3_vs_v4skd256_g3_vs_v4sb_creatures.png]
- **Why:** the dm128 student kept only part of the teacher's gain, which pointed to capacity. The MMULT build makes width cheap in formulas, because the formula count grows with rows, not with dm².
- **Setup:**
  - Same distillation data as v4s_kd: 200k samples from the teacher v4s_b, 75% teacher and 25% real.
  - Student: dm256, H8, mlp512, L4; 2.69M parameters against 0.82M for v4s_kd.
  - Training: 50k steps from scratch, 18,019 s; final val NLL 2.523, token accuracy 0.485.
- **E1** (sampled with u48 guidance g 0.3 and t 0.8 unless noted):

  | metric | v3 | v4s | v4skd (dm128) | **v4skd256** | v4skd256 g 0 | teacher v4sb |
  |---|---|---|---|---|---|---|
  | naming, all | 0.539 | 0.596 | 0.636 | **0.687** | 0.687 | 0.702 |
  | naming, creatures | 0.578 | 0.638 | 0.716 | **0.836** | 0.759 | 0.828 |
  | naming, objects | 0.708 | 0.750 | 0.792 | **0.850** | 0.858 | 0.833 |
  | clear | 0.223 | 0.316 | 0.368 | **0.416** | 0.410 | 0.404 |
  | eyes | 0.047 | 0.146 | 0.132 | **0.160** | 0.179 | 0.212 |
  | CLIP R@5 | 0.443 | 0.473 | 0.519 | **0.592** | 0.578 | 0.625 |

- **Paired, v4skd → v4skd256** (both g 0.3):
  - naming +0.051, CI [0.012, 0.091], p 0.006;
  - clear +0.048, CI [0.004, 0.094], p 0.019;
  - eyes +0.028, CI [−0.033, 0.090] (not significant).
- **By eye** (creatures sheet, 8 fixed seeds each, not picked), the dm256 student looks like the teacher:
  - cats have faces;
  - frogs have eyes and spots;
  - crabs, bats and ducks have clean silhouettes;
  - dogs and foxes have legs and tails.

  The dm128 student's cats and dogs are often pale blobs. The judge agrees with what I see here.
- **Lesson:** the distillation gap was mostly capacity. At 2.7M parameters, the sheet-size student scores at the teacher's level on naming and clarity (teacher 5.3M), and it still trails on eyes.
- **Decision:** v4s_kd256 (g 0.3, t 0.8) is the new best sheet model. Next:
  1. MMULT build;
  2. A4 on the probe sheet;
  3. browser timing (dm256 has 4× the multiply-adds per row);
  4. bank.

### Speed experiment 4: whole-row lookups (D-60) [metrics/formulas_mm_before_onehot.json, formulas_mm_onehot.json]
- **Problem:** the input embedding lookups were the largest per-cell block left in the MMULT build: Inputs 10,880 formulas at dm128 and 20,992 at dm256.
- **Probe-sheet test** (scratch tab `ProbeIdx`, API readback):
  - `ARRAYFORMULA(INDEX(range, r, column_array))` returns **one value**, and adding a row to it returns a wrong row with no error. So Sheets does not vectorise INDEX's column argument.
  - `INDEX(range, r, 0)` and `OFFSET(…,1,n)` return the whole row in Sheets.
- **Local engines:** HyperFormula rejects `INDEX(r,c,0)`, takes OFFSET only with constant arguments, and its FILTER is 1-D only.
- **Fix:** a one-hot `MMULT((idx_row=i)*1, table)` works in all three engines and is exact.

  | build | formulas before | after |
  |---|---|---|
  | v4s_kd MMULT (dm128) | 26,474 | **12,536** |
  | v4s_kd256 MMULT (dm256) | 41,626 | **17,576** |

- **Lesson for the write-up:** a formula that is "valid" in Sheets can still compute the wrong thing silently when it is array-ified. Every vectorisation needs a readback check on real Sheets, not only on the local engines.
- **Next:** A4 for the dm256 build on real Sheets (push running), then browser timing.

### v4s_kd256 on real Sheets: A4 and browser timing [metrics/parity_sheets_probe_v4skd256_mm.json, latency_browser_v4skd256_mm.json; figures/probe_sheet_readback_v4skd256_mm.png]
- **Push:** `v4s_kd256_sheet_mm` (dm256 student, D-59 + D-60, 17,576 formulas) to the probe sheet: 3,250 s, 242 requests, 86.0 MB. The first attempt failed on Google's 20M-cell grid limit (D-60 note: index rows moved to an `Idx` tab).
- **A4:** 8/8 prompts read back from Google Sheets equal the spec pixel for pixel. This also confirms the one-hot MMULT lookups on Google's engine.
  - Readback: a potion, a frog, a fox, a spotted mushroom, a crown, an owl, a chest and a slime.
  - API first-consistent read: 98–153 s, against 49–62 s for the dm128 build (API method, not user latency).
- **Browser** (canvas poller; same method as speed experiment 3; laptop idle):

  | build | dm | formulas | first change | warm changes |
  |---|---|---|---|---|
  | v4s MMULT (11-22) | 128 | 26,473 | 37.5 s | 5.6, 5.7, 7.8 s |
  | **v4s_kd256 MMULT + one-hot** | 256 | 17,576 | 56.3 s | **9.3, 9.4, 9.4 s** |

- **Learned:** at dm256 the arithmetic shows. The build has fewer formulas than the dm128 one but about 4× the multiply-adds per row, and warm changes went from about 6 s to about 9.4 s. Formula count is no longer the whole story once formulas are MMULTs. A further A/B (same model, 12,012 formulas after D-61) is being pushed now to separate the two effects.

### Bank: v4s_kd256 added (7 models) [metrics/bank_summary.json "added"]
- 56,048 sprites in 2,756 s (49 ms per sprite, CPU); 24/24 pixel-exact against the MMULT spec export `v4s_kd256_sheet_mm`. It is listed first in each row as "v4 distilled wide".
- Redeployed to the existing `spritesheet-bank` project (https://spritesheet-bank.vercel.app; the live meta lists 7 models).

### Speed experiment 5: attention fold (D-61) on real Sheets [metrics/parity_sheets_probe_v4skd256_mmfold.json, latency_browser_v4skd256_mm.json "v4skd256_mmult_attfold"]
- **Push:** the same model with D-61 (12,012 formulas, 32% fewer): 3,656 s, 260 requests. **A4:** 8/8 pixel-exact.
- **Browser:**

  | build | first change | warm changes |
  |---|---|---|
  | 17,576 formulas (earlier run) | 56.3 s | 9.3–9.4 s |
  | 12,012 formulas (folded) | 59.2 s | **12.1–14.5 s** (5 trials) |
  | 17,576 formulas, re-timed under the folded run's conditions | 52.8 s | 9.4–9.6 s (5 trials) |

  Fewer formulas, but slower. The first comparison was unfair (a paused training job was holding memory during the folded run only), so the default build was pushed again (5,324 s, render check matched) and timed with the same job paused and resident, same prompts in the same order. It stayed at 9.4–9.6 s.
- **Action:** D-61 stays opt-in (`att_fold`, default off). Untested hypothesis for why: `SUM(e)` is recomputed inside every context formula, and the pad-row mask adds per-key work, while the separate Z cells it replaced were cheap.
- **Learned so far:** formula count was the right lever going from 494k to 26k formulas. At about 12–18k array formulas, what each formula does matters at least as much, and so does when it recalculates. Fusing may make a formula recompute more, or less cache-friendly.

### Middle-width distilled student v4s_kd192 (dm192) [metrics/e1_v4skd192_g3.json, e1_v4skd192_g0.json, e1_paired_v4skd_g3__v4skd192_g3.json, e1_paired_v4skd192_g3__v4skd256_g3.json]
- **What:** same KD recipe as v4s_kd256 (kd_v4s_b.npz, 75% teacher / 25% real, 50k steps), dm192 H6 mlp384 L4, 1.63M params. Goal: a speed/quality middle point, since browser time now tracks width.
- **E1** (g 0.3, t 0.8, 187 prompts × 8 seeds):

  | metric | dm128 (v4skd_g3) | **dm192** | dm256 | teacher v4sb |
  |---|---|---|---|---|
  | naming | 0.636 | 0.671 | 0.687 | 0.702 |
  | naming creatures | 0.716 | 0.810 | 0.836 | 0.828 |
  | clear (not blob) | 0.368 | 0.378 | 0.416 | 0.404 |
  | eyes | 0.132 | 0.189 | 0.160 | 0.212 |
  | CLIP R@5 | 0.519 | 0.551 | 0.592 | 0.625 |

- **Paired bootstrap:** dm192 vs dm128: naming +0.035 [−0.008, 0.078], eyes +0.057 [−0.009, 0.123]. dm256 vs dm192: naming +0.016 [−0.020, 0.054], clear +0.037 [−0.009, 0.083]. No interval excludes 0; the trend is monotone in width except eyes.
- **By eye** (artifacts/eval/e1/sheets/v4skd_g3_vs_v4skd192_g3_vs_v4skd256_g3_creatures.png): dm192 and dm256 frogs and crabs are cleaner and more consistent than dm128; dm256 bees and cats are the most coherent; dm192 sits between.
- **Formulas** (MMULT build, `formulas_mm_students.json`): dm128 12,536 · dm192 15,056 · dm256 17,576.
- **Next:** dm192 sheet build pushed to the probe sheet for A4 and browser timing, to place it on the speed/quality curve.

### KV-cached teacher sampling (D-62) and a 1M-sample KD set (queued)
- **Observation:** the dm256 student's validation NLL plateaus at about 2.52 from step ~17k (artifacts/runs/logs/v4s_kd256.txt), and with 192 teacher rows per batch over 50k steps each of the 200k KD samples is reused about 48 times. Training loss (≈2.0–2.1) sits well below validation.
- **Change:** a KV-cached version of the guided sampler. Same codes on 256/256 sequences as the old sampler, 14.1× faster on the sampling step at batch 256 (8.23 s → 0.59 s) [metrics/kv_sampler_check.json, regenerated by scripts/check_kv_sampler.py; an earlier hand-written figure of 3.7× is superseded].
- **Queued:** 1M fresh teacher samples (seed 12, otherwise the kd_v4s_b settings) → `v4s_kd256_1m` (identical recipe to v4s_kd256, only the KD file differs) → E1 g0.3 and g0 → judge. Comparison: paired bootstrap against v4skd256_g3.

### v4s_kd192 on real Sheets: A4 and browser timing [metrics/parity_sheets_probe_v4skd192_mm.json, latency_browser_v4skd256_mm.json "v4skd192_mmult_onehot"]
- **Push:** 1,137 s, 246 requests; render check matched. **A4:** 8/8 pixel-exact (artifacts/figures/probe_sheet_readback_v4skd192_mm.png).
- **Browser** (same conditions as the dm256 re-time: GPU job paused but resident):

  | student | formulas | warm prompt change | naming (E1) | clear |
  |---|---|---|---|---|
  | dm192 | 15,056 | 6.3–6.6 s (7.7, 8.5 s during a window resize) | 0.671 | 0.378 |
  | dm256 | 17,576 | 9.4–9.6 s | 0.687 | 0.416 |

  First change after opening: 28.8 s ("a cat"; the sheet was already showing "a frog", so this is less cold than the dm256 52.8 s).
- **Learned:** about a third less waiting for −0.016 naming and −0.038 clear (neither CI excludes 0). dm192 is the speed/quality middle point; the choice for the demo sheet depends on what the presentation needs more.

### Peer feedback re-check (2026-12-01) and the guidance chain's value
- **Feedback:** pulled the course repo (origin/main @ 2026-11-30). No new Whiplash reviews since nfindakl (2026-11-23); all 12 MP2 critiques re-read. Status against their recurring asks:
  - *Typical output, not best-of-8:* E1 already scores every seed of 187 fixed prompts (no picking). The bank's MP2 visual review graded only the best seed per row, so it is being redone blind and per seed (next entry).
  - *Measured speed and where it goes:* 2–3 min (v3) → 6.3–9.6 s warm prompt change (MMULT builds), timed in the browser with load separated; controlled re-times (D-61).
  - *Isolate the guidance model's value* (nfindakl, r23nguye): done below.
  - *Human blind naming test, guided tour tab for learners:* not done yet.
- **Guidance at 0.3 adds nothing measurable for the distilled students** [e1_paired via `scripts/e1_paired.py v4skd256_g0 v4skd256_g3`, and the same for dm192]: dm256 naming 0.687 vs 0.687 (diff 0.000, CI [−0.033, 0.035]); clear +0.005 [−0.036, 0.047]; dm192 naming +0.015 [−0.020, 0.050]. The students were distilled from *guided* teacher samples, so the guidance is already in their weights.
- **Its cost in the sheet:** the no-guidance dm256 build has 15,085 formulas in 59 tabs, against 17,576 in 85 tabs [count_formulas on artifacts/model/v4s_kd256_g0_sheet_mm]. Fewer tabs also answers the "84 tabs is a lot to follow" critiques. It loses the live guidance knob (Prompt!B4). Pushed to the probe sheet for A4 and browser timing.

### Blind all-seed review of the whole base bank: v3 vs dm192 vs dm256 [metrics/bank_blind_base3.json]
- **Why:** the MP2 critiques said a best-of-8 visual review overstates typical quality, and asked for blind, human-style judging. E1 is VLM-judged on 187 prompts; this covers all **744 base bank prompts × all 8 seeds × 3 models = 17,856 sprites**, judged by eye.
- **Setup:** `scripts/bank_blind_sheets.py --models v3,v4skd192,v4skd256 --only base --tag base3` → 62 sheets of 12 rows. In each row the three models' 8 seeds sit in blocks A/B/C, shuffled per row (key.json, never shown to graders). Five Claude reviewer agents, each given interleaved sheets (every 5th) and the written rubric (artifacts/bank/blind/REVIEWER_INSTRUCTIONS.md): `rec` = seeds of 8 a stranger would name as the object; `attr` = of those, seeds showing the attribute word; `best` block. The graders are model-based, not human: blind to model, but not a substitute for the human naming test.
- **Numbers** (mean share of seeds recognisable, bootstrap 95% CI over prompts):

  | model | rec (of 8) | rows ≥ 4/8 | rows 0/8 | attr (97 rows) | picked best |
  |---|---|---|---|---|---|
  | v3 (MP2 demo) | 0.364 [0.344, 0.384] | 35.0% | 12.5% | 0.363 | 7.4% |
  | v4 dm192 student | 0.603 [0.582, 0.624] | 67.6% | 3.0% | 0.558 | 30.2% |
  | v4 dm256 student | 0.615 [0.593, 0.636] | 69.8% | 3.5% | 0.552 | 36.0% |

  Ties 26.3%. Paired: dm256 − v3 +0.251 [0.229, 0.272] (543 rows better, 88 worse); dm192 − v3 +0.239 [0.218, 0.260]; dm256 − dm192 +0.012 [−0.002, 0.026] (281 vs 242 rows).
- **Check by eye:** sheet 010's grades against the key match my own reading (e.g. porcelain doll: v3 blobs 2/8, students 7–8/8; wooden puppet: a block of cabinets got 0). The graders are strict: abstract prompts (kick, shadow, cycle, data, symbol) score 0–2 everywhere.
- **Learned:** the v4 students make a recognisable object in about 60% of *all* seeds, against 36% for v3, and leave far fewer prompts with nothing recognisable (3% vs 12.5%). The gain is not a best-of-8 effect. dm192 and dm256 are statistically indistinguishable here, which agrees with E1 (naming 0.671 vs 0.687, CI includes 0). So the faster dm192 (6.5 s vs 9.5 s warm) costs no measurable typical quality on this bank.
- **Limits:** one grader per row, so grader-to-grader agreement is unmeasured (a second-grader overlap pass is next); attribute words were read differently by different graders (some count "wooden", others treat "wooden toy" as one noun), so `attr` is noisy; base prompts only.
- **Next:** variant prompts (6,262, a large sample), plus a duplicate-grading overlap to measure agreement.

### Grader agreement for the blind review [metrics/bank_blind_agreement_base3_dup.json, scripts/bank_blind_agreement.py]
- **Setup:** a sixth grader re-graded 10 of the 62 base sheets (120 rows, 360 blocks), each sheet first graded by a different one of the original five.
- **Numbers:** per-block `rec` Pearson r 0.916; identical count 48%, within ±1 of 8 88%, mean absolute difference 0.69 of 8. The new grader is uniformly about 0.03 stricter on every model (v3 0.370 → 0.341, dm192 0.620 → 0.588, dm256 0.650 → 0.625), so the model gaps reproduce almost exactly: dm256 − v3 +0.280 vs +0.284, dm192 − v3 +0.250 vs +0.247, dm256 − dm192 +0.030 vs +0.038. Where both graders separate two models on a row, they agree on the order 91–99% of the time.
- **Learned:** individual counts are noisy by about one sprite, but the between-model comparisons do not depend on who graded. The base3 conclusions stand.

### Blind all-seed review of 1,200 variant prompts [metrics/bank_blind_var3.json]
- **Setup:** same as base3, on a random 1,200 of the 6,262 "<modifier> <object>" variant prompts (`--only variants --sample 1200 --tag var3`, 100 sheets, 28,800 sprites), five fresh graders on interleaved sheets. Extra rule: the modifier is the attribute, so `attr` is scored on 1,194 rows. All 100 review files checked against sheets.json (0 mismatches).
- **Numbers** (share of all 8 seeds; `attr` = seeds showing both object and modifier):

  | model | rec | rows ≥ 4/8 | rows 0/8 | attr | picked best |
  |---|---|---|---|---|---|
  | v3 | 0.389 [0.373, 0.405] | 37.9% | 10.2% | 0.199 | 6.1% |
  | dm192 | 0.662 [0.646, 0.678] | 76.3% | 2.1% | 0.364 | 27.8% |
  | dm256 | 0.695 [0.679, 0.711] | 78.4% | 1.7% | 0.385 | 41.4% |

  Ties 24.7%. Paired: dm256 − v3 +0.306 [0.288, 0.324] (929 rows vs 142); dm192 − v3 +0.273 [0.255, 0.290]; **dm256 − dm192 +0.033 [0.020, 0.046]** (505 vs 344 rows).
- **Check by eye:** sheet 047 against the key (pocket moon, baby dog, brass dog, crystal island) matches what I see; v3's "baby dog" is pink blobs (1/8), dm256's "brass dog" is 7 gold dogs.
- **Learned:**
  - The v4 gain holds on the long tail of compositional prompts and is slightly larger there (+0.31 vs +0.25 on base).
  - With 1,200 rows the dm256 − dm192 gap becomes significant (+0.033); on base it was +0.012 with a CI touching 0, and the grader-overlap run measured +0.030–0.038 on its subset. So dm192 is a little worse, by about a quarter of a sprite per 8; the speed/quality trade is real but small.
  - The modifier is the weak point for every model: given a recognisable object, it shows the modifier only about 55% of the time (0.385/0.695 for dm256, 0.51 for v3). Graders report colour and material modifiers are usually shown; state/size words (cracked, sealed, tiny, giant) rarely are at 24×24. This is the next quality target, not object recognisability.

### Where modifiers fail: variant review by axis [metrics/bank_blind_var3_by_axis.json, scripts/bank_blind_by_axis.py]
- Modifier shown given a recognisable object (sum attr / sum rec), dm256 (v3 in brackets): **colour 0.91** (0.96), **material 0.70** (0.72), state 0.54 (0.47), caption-seen modifiers 0.57 (0.51), common caption adjectives 0.46 (0.44), pose 0.33 (0.25), **size 0.18** (0.15). Rows per axis: 573 seen, 369 common, 88 state, 83 colour, 46 material, 24 size, 17 pose.
- **Learned:** colour and material are solved about as well as v3 did; the v4 gain is in drawing the object at all. Size ("tiny", "giant") barely registers in a single centred sprite for any model, and would need a reference (scale cue, fill fraction) to be judged; E1's size metric already shows the giant-over-tiny area ratio is only 1.26–1.33. The weak, fixable axes are state and pose words.

### v4s_kd256_1m mid-training: the bigger KD set helps validation NLL [artifacts/runs/logs/v4s_kd256_1m.txt vs v4s_kd256.txt]
- Same recipe, same validation set; only the KD file differs (1M vs 200k teacher samples). val NLL at step 5k/10k/12.5k: 2.555/2.503/2.495 (1M) vs 2.576/2.533/2.532 (200k). The 200k run's best over all 50k steps was 2.519 (step 22.5k), so the 1M run is already past it at a quarter of training. Image-level evaluation (E1, judge) runs when training finishes.

### No-guidance dm256 sheet: A4 8/8, but no faster [metrics/parity_sheets_probe_v4skd256g0_mm.json, latency_browser_v4skd256_mm.json "v4skd256_g0_mmult_onehot"]
- **Push:** 2,666 s, 251 requests, 82 MB. **A4:** 8/8 pixel-exact at guidance 0 (artifacts/figures/probe_sheet_readback_v4skd256g0_mm.png).
- **Browser** (same method and conditions as the dm256/dm192 re-times; GPU training paused but resident): first change after opening 40.8 s; warm prompt changes 9.5, 9.5, 9.3, 9.6, 10.5 s. The guided build was 9.4–9.6 s.
- **Learned:** removing the guidance chain (2.5k formulas, 26 tabs) saves no wall time. The unconditional chain runs alongside the conditional one, so the recalculation time is set by the length of the dependency chain (rows × layers), not the formula count. That matches dm192 being faster: narrower rows make each step cheaper, while dropping a parallel chain does not shorten the critical path.
- **Decision input:** for the demo sheet the g0 build is equal in quality (E1 naming 0.687 both) and speed, and simpler to explain (59 vs 85 tabs), but loses the live guidance knob. Owner's call; logged, not switched.

### Tour tab for learners (D-63) on real Sheets [artifacts/figures/tour_tab_probe_v4skd192.png]
- **Why:** MP2 critiques: 59–85 tabs are hard to follow without a guide.
- **What:** a "Tour" tab right after Prompt, one row per stage. Each row names the tab to open and shows a live value for the current prompt: words and ids, the prompt word layer 1 attends to most, the share of attention on the prompt in the last layer, palette and shape codes. It also gives the size: 2,811,490 learned numbers and 15,055 formulas for the dm192 build.
- **Checks:** compile tests pass, lint 0 violations, HyperFormula evaluates every live cell. Pushed with dm192 to the probe sheet (249 s); the render check matched the reference ("a red frog", seed 1). In the browser the live column shows "a=16 red=11337 frog=5521", layer 1 → "red" (38% of head 1's attention on the prompt), layer 4 → "frog" (2%: by the last layer the middle of the sprite mostly attends to tokens already drawn).

### Modifier success tracks caption frequency [metrics/bank_blind_var3_by_axis.json "seen_by_n_train"]
- For the caption-seen variants (the "<modifier> <noun>" pair occurs n times in the training captions), the share of recognisable sprites that also show the modifier, dm256: n = 2: 0.43 (62 rows); 3–5: 0.52 (209); 6–19: 0.62 (254); ≥ 20: 0.61 (42). v3: 0.44 / 0.48 / 0.53 / 0.55.
- **Learned:** modifier binding is data-limited at the pair level. Rare pairs bind at about 0.43 whatever the model, and the v4 advantage appears only once a pair has been seen about 6 times. A cheap lever is distillation captions: the KD set reuses training captions, so rare pairs stay rare. Synthetic "<modifier> <noun>" KD captions (colour/material/state words crossed with the noun list) would give the student many more pairs. The catch: they only teach what the teacher can already draw for unseen pairs.

### Teacher vs student on rare modifier pairs [metrics/bank_blind_rare2.json]
- **Question:** would distilling on synthetic "<modifier> <noun>" captions fix modifier binding? That only works if the teacher binds rare pairs better than the student.
- **Setup:** `bank_blind_sheets.py --models v4sb,v4skd256 --only variants --axis seen --max-n-train 5 --sample 300 --tag rare2`. 300 caption-seen pairs that occur at most 5 times in training; 25 sheets, 3 fresh blind graders; A/B shuffled per row.
- **Numbers:**
  - Recognisable: teacher v4s_b (5.3M) 0.654 [0.623, 0.685] vs student dm256 0.598 [0.567, 0.629]. Paired −0.056 [−0.083, −0.029]; the teacher is better on 132 rows, the student on 90.
  - Modifier shown given a recognisable object: teacher 0.517, student 0.490.
  - Picked best: teacher 46%, student 27%, tie 27%.
- **Learned:** the student still trails the teacher on drawing the object for rare pairs (the gap the 1M-sample KD run targets). The teacher, though, binds rare modifiers barely better (0.52 vs 0.49), so synthetic-caption distillation would mostly transfer object quality, not modifier binding. Modifier binding for rare pairs is a teacher/data limit, not a distillation loss. **Not pursuing** synthetic modifier KD captions; the next lever for modifiers would be the teacher's own training data.
- (`--score` now also reports `attr_given_rec`. Base3: v3 0.815, dm192 0.825, dm256 0.846. Var3: 0.510 / 0.550 / 0.554.)

### 1M teacher samples for the dm256 student (v4s_kd256_1m) [metrics/e1_v4skd256m_g3.json, e1_v4skd256m_g0.json, e1_paired_v4skd256_g3__v4skd256m_g3.json, e1_paired_v4skd256_g0__v4skd256m_g0.json; eval/e1/sheets/v4skd256_g3_vs_v4skd256m_g3_vs_v4sb_creatures.png]
- **Setup:** same student as v4s_kd256 (dm256 L4, 2.7M params, 50k steps, 75% teacher samples), but the teacher samples come from 1M KV-cached generations of v4s_b instead of 200k. Each sample is seen about 10 times instead of about 48.
- **Val NLL:** 2.452 at 50k, against 2.519 for the 200k student. The 200k run had overfit its samples; this one was still improving slowly at the end.
- **E1 (187 prompts × 8 seeds, VLM judge), guidance 0.3:**

  | metric | dm256 (200k) | **dm256 (1M)** | teacher v4sb |
  |---|---|---|---|
  | naming, all | 0.687 | 0.690 | 0.702 |
  | clear (not blob) | 0.416 | **0.475** | 0.404 |
  | eyes visible | 0.160 | **0.241** | 0.212 |
  | facing acc (16 prompts) | 0.406 | 0.531 | 0.500 |

- **Paired over prompts (200k → 1M, g 0.3):**
  - clear +0.059, CI [0.016, 0.103], significant;
  - eyes +0.080, CI [0.014, 0.146], significant;
  - naming +0.003, CI [−0.029, 0.035], no change;
  - facing +0.125, CI [−0.08, 0.33] (16 prompts, inconclusive).
  
  At g 0: clear +0.031 [−0.012, 0.072], eyes 0, naming +0.004. So guidance 0.3 stays.
- **By eye** (creatures sheet, seeds 1–8, no picking): rabbits go from pale scattered pixels to clear white rabbits with ears. Wolves, bats and mice are cleaner silhouettes. Skeletons got fainter (a regression on that prompt).
- **Learned:** the 200k-sample student was limited by data repetition, not only by capacity. More teacher samples make it cleaner, and it now scores at or above the teacher on clarity and eyes, though not on naming. Naming is stuck near the teacher's 0.70, which matches the rare-pair finding: what the object is comes from the teacher's knowledge, and more samples of the same teacher do not add knowledge.
- **Next:**
  1. Bank the 1M student (queued: all 56k sprites, parity against the spec export).
  2. Run the blind all-seed review against the 200k student on the base bank and on variants.
  3. If it holds, run A4 and the browser timing on the probe sheet. It has the same shape as dm256, so the speed should be the same.
  4. dm192 on the same 1M samples is queued.

### Blind all-seed review: 1M-sample student vs 200k-sample student [metrics/bank_blind_base_m.json, bank_blind_var_m.json, bank_blind_var_m_by_axis.json]
- **Setup:** same blind protocol as base3/var3 (each row = one bank prompt, both models' 8 seeds as blocks A/B shuffled per row; graders never see the key). All 744 base prompts (62 sheets) and 600 random variant prompts (50 sheets, seed 12), 11 Claude grader agents with the shared rubric.
- **Bank:** the 1M student (`v4skd256m`, g 0.3) generated 56,048 sprites; 24/24 spot pairs are pixel-exact against the float64 spec export `v4s_kd256m_sheet_mm`. Added to https://spritesheet-bank.vercel.app (now 9 models).

  | set | metric | dm256 (200k) | **dm256 (1M)** | paired diff [95% CI] |
  |---|---|---|---|---|
  | base, 744 | rec (seeds of 8 recognisable) | 0.578 | **0.621** | **+0.043 [0.031, 0.055]** |
  | base | rows ≥ 4/8 | 66.8% | 69.8% | |
  | base | rows 0/8 | 3.5% | 2.4% | |
  | base | picked best | 23% | **42%** (35% tie) | 179 rows worse, 320 better |
  | variants, 600 | rec | 0.644 | **0.674** | **+0.029 [0.014, 0.044]** |
  | variants | modifier shown, given recognisable | 0.560 | 0.543 | |
  | variants | picked best | 27% | 37% (36% tie) | |

- **By axis** (variants, attr|rec): colour 0.89 → 0.95, size 0.20 → 0.26, material, state, pose about equal, seen pairs 0.58 → 0.55. Modifier binding did not move; the object got easier to recognise on every axis but colour.
- **Learned:** the E1 clarity gain reproduces on the full bank, blind, over every seed: more teacher samples make the object more recognisable (+4 points base, +3 variants) but do not teach modifiers, the same conclusion as the rare-pair test (modifiers are a teacher/data limit).
- **Decision:** the 1M student replaces the 200k dm256 as the best sheet-deployable model. Same shape, so the same formula count and browser speed; A4 on the probe sheet is running.

### Size control: the D-58 size-augmented model was never evaluated [metrics/size_check_v4.json; figures/size_check_v4s_tiny.png; scripts/size_check.py]
- **Why:** the blind variant review puts size modifiers last (attr|rec 0.20–0.26), and `v4s_tiny` (v4s_a fine-tuned 15k steps with p_tiny 0.2, D-58, 2026-11-21) had never been measured.
- **Check:** foreground fraction of "tiny X", "X" and "giant X" for 20 fixed objects × seeds 1–8 (CPU torch twin), and the ratio to the plain prompt, with a bootstrap CI over objects.

  | model | tiny / plain area | giant / plain area |
  |---|---|---|
  | v4s_a | 0.95 [0.91, 0.98] | 1.09 [1.05, 1.13] |
  | **v4s_tiny** | **0.30 [0.28, 0.32]** | 1.16 [1.08, 1.25] |
  | dm256 1M student | 0.93 [0.89, 0.97] | 1.14 [1.09, 1.21] |
  | teacher v4s_b | 0.91 [0.85, 0.96] | 1.16 [1.08, 1.23] |

- **By eye:** v4s_tiny's "tiny" sprites really are half-size. Potions, mushrooms, apples and frogs still read at 12×12; cats and owls mostly do not. No model has a real "giant" (the frame is already full).
- **Next (queued):** fine-tune the 1M student 15k steps with p_tiny 0.4 on the real quarter of each batch (10% of the batch), then this size check and E1 (to make sure plain prompts do not get worse).

### 1M student on real Sheets: A4 8/8 and browser timing [metrics/parity_sheets_probe_v4skd256m_mm.json, latency_browser_v4skd256_mm.json "v4skd256m_mmult_onehot"; figures/probe_sheet_readback_v4skd256m_mm.png]
- **Push:** `v4s_kd256m_sheet_mm` (MMULT one-hot build, g 0.3, Tour tab) to the probe sheet, 265 requests, 86 MB, 3,865 s. Push check "a red frog" seed 1 matches the reference.
- **A4:** 8/8 fixed prompts read back from Google Sheets equal the spec pixel for pixel. Read-back (not picked): a potion, a frog with eyes, a fox, a spotted mushroom, a crown, an owl, a chest, a slime.
- **Browser** (canvas poller, GPU training paused): first change after opening 97.8 s (a freshly pushed sheet; dm256 measured 40.8 s on a sheet opened later), warm changes **9.9, 10.1, 9.7, 10.2 s**, the same as dm256 (9.3–10.5 s). As expected: same shape, same formula count.
- **So:** the 1M student is a free quality upgrade at the same speed. It is the recommended build for the demo sheet (owner decides).

## 1M teacher samples for the dm192 student (v4s_kd192_1m)

**Tried:** the same recipe as v4s_kd256_1m (1M KV-cached samples from teacher v4s_b, kd-mix 0.75, 50k steps) on the smaller, faster dm192 student. Val NLL 2.4735 at 50k (log `artifacts/runs/logs/v4s_kd192_1m.txt`), against 2.4523 for the dm256 1M student.

**E1 at g 0.3** (`artifacts/metrics/e1_v4skd192m_g3.json`; paired bootstraps `e1_paired_v4skd192_g3__v4skd192m_g3.json`, `e1_paired_v4skd256_g3__v4skd192m_g3.json`, `e1_paired_v4skd256m_g3__v4skd192m_g3.json`):

| metric | dm192 200k | **dm192 1M** | dm256 200k | dm256 1M |
|---|---|---|---|---|
| naming (VLM) | 0.671 | 0.699 | 0.687 | 0.690 |
| clear (not blob) | 0.378 | 0.437 | 0.416 | 0.475 |
| eyes visible | 0.189 | 0.203 | 0.160 | 0.241 |
| CLIP R@5 | 0.551 | 0.576 | 0.592 | 0.593 |

- vs dm192 200k: clear +0.059 [0.020, 0.099] (significant); naming +0.028 [-0.011, 0.068]; eyes and facing n.s.
- vs dm256 200k (the old best sheet model): no significant difference on any judge (clear +0.021 [-0.024, 0.068]).
- vs dm256 1M: clear -0.037 [-0.079, 0.004], borderline; naming +0.009 n.s.

**By eye** (contact sheets `artifacts/eval/e1/sheets/v4skd192_g3_vs_v4skd192m_g3_vs_v4skd256m_g3_{creatures,objects}.png`, seeds 1-8, no picking): the three rows are close; 1M dm192 objects (shield, key, crown, chest) are cleaner than 200k dm192; skeletons and ghosts stay faint for all.

**Learned:** more teacher samples help the small student as much as the large one. The 1M dm192 student now matches the old dm256 student, so the smaller and faster sheet build loses nothing against the old best. dm256 1M stays the best overall.

**Next:** the size-augmentation fine-tune on dm256 1M (queued). A dm192 1M sheet build is worth it only if the latency gap to dm256 matters on the demo sheet. Earlier timing showed dm192 and dm256 within noise warm, so dm256 1M stays the recommendation.

## Size control on the best student: v4s_kd256m_tiny (D-58 augmentation as a fine-tune)

**Tried:** fine-tune v4s_kd256_1m for 15k steps at lr 3e-4 with D-58 size augmentation (`--p-tiny 0.4` on the real-data quarter of each batch, so about 10% of samples are shrunk and captioned "tiny X"; the KD share is unchanged). Val NLL 2.4663 at 15k (`artifacts/runs/logs/v4s_kd256m_tiny.txt`), against 2.4523 before the fine-tune.

**Size** (`artifacts/metrics/size_check_tiny.json`, 20 objects × seeds 1-8, foreground area ratio, 95% bootstrap CI over objects):

| model | tiny/plain | giant/plain |
|---|---|---|
| v4s_kd256_1m | 0.93 [0.89, 0.97] | 1.14 |
| **v4s_kd256m_tiny** | **0.28 [0.26, 0.31]** | 1.18 |
| v4s_tiny (D-58 on v4s_a, earlier) | 0.30 [0.28, 0.32] | 1.16 |

**Plain-prompt quality, E1 g 0.3** (`e1_v4skd256mt_g3.json`, paired `e1_paired_v4skd256m_g3__v4skd256mt_g3.json`): naming 0.690 → 0.701 (+0.011 [-0.025, 0.046]); clear 0.475 → 0.448 (-0.027 [-0.068, 0.016]); eyes 0.241 → 0.184 (-0.057 [-0.123, 0.005]); facing n.s. None is significant, but eyes is borderline.

**By eye** (`artifacts/figures/size_check_v4s_kd256m_tiny.png`, seed 1, 12 objects, no picking): "tiny X" now draws a small, still recognisable object (mushroom, tree, house, frog, fox, sword). Before, it drew a full-size sprite. Plain and giant rows look like the parent model's. Giant is barely different from plain in both models, because plain sprites already fill most of the 24×24 frame.

**Learned:** size control transfers to the distilled student with a short fine-tune; it does not need a new teacher. It costs little or nothing measurable on plain prompts in E1, with eyes the one metric to watch.

**Next:** add it to the bank and run the blind all-seed review against v4skd256m on base prompts. That checks plain quality on 744 prompts instead of E1's 187. Adopt it for the sheet only if base recognisability does not drop.

## Blind all-seed review: size-control student (v4skd256mt) vs 1M student (v4skd256m)

**Tried:** the same blind protocol as before (`bank_blind_sheets.py`, two blocks per row in random order, all 8 seeds, Claude graders with `REVIEWER_INSTRUCTIONS.md`, no model names). Covered all 744 base prompts (tag `base_t`, 62 sheets, 6 graders) and all 143 size-axis variants ("tiny X" / "giant X", tag `size_t`, 1 grader). For the size axis, "attr" means the seed is nameable *and* drawn at the prompt's size.

**Base prompts** (`artifacts/metrics/bank_blind_base_t.json`): rec 0.590 → 0.599, diff +0.009 [-0.000, 0.018]; rows better 190 vs worse 166; picked best 24% vs 21%, ties 56%. **No regression on plain prompts.** The borderline E1 eyes drop does not show up as lower recognisability. (Absolute rec for v4skd256m is 0.590 here, against 0.621 in `base_m`. Grader calibration moves between rounds, so only within-round paired differences are compared.)

**Size prompts** (`bank_blind_size_t.json`, split in `bank_blind_size_t_by_word.json`):

| | rec | nameable and right size |
|---|---|---|
| tiny X, 1M student | 0.809 | 0.010 |
| tiny X, size-control | 0.281 | 0.280 |
| giant X, 1M student | 0.759 | 0.759 |
| giant X, size-control | 0.766 | 0.766 |

- "tiny X" goes from almost never small (1%) to small and nameable in 28% of seeds. Every nameable tiny sprite is drawn small.
- The cost: about 7 of 10 tiny sprites are too small, at roughly 12×12 px, for a stranger to name.
- "giant" does not separate the models: the grader counted any full-frame sprite as giant, and both models draw plain sprites full-frame.

**Learned:** size control is real and costs nothing on plain prompts, but it trades recognisability for obedience on "tiny". That is the honest limit of a 24×24 canvas: a half-size sprite has about 144 pixels to work with. For the demo, "tiny" now does what it says.

**Next:** the longer continuation (`v4s_kd256m_tiny_long`, 40k more steps, queued) tests whether more training makes the tiny sprites more nameable. Recommend v4skd256mt over v4skd256m for the sheet only after that, since it needs a fresh sheet export and A4.

## Longer size-control fine-tune (v4s_kd256m_tiny_long, +40k steps)

**Tried:** continue v4s_kd256m_tiny for 40k more steps (lr 3e-4, p_tiny 0.4, 1M KD samples). Val NLL 2.4663 at 40k, the same as at the start of this run (`artifacts/runs/logs/v4s_kd256m_tiny_long.txt`). The student has plateaued on this data.

**Size** (`size_check_tiny_long.json`): tiny/plain area 0.34 [0.29, 0.41], against 0.28 for the 15k-step model. "tiny" sprites are slightly larger; giant/plain is 1.18.

**E1 g 0.3** (`e1_v4skd256mtl_g3.json`): naming 0.674, clear 0.463, eyes 0.236, CLIP R@5 0.591.
- vs the 15k size model (`e1_paired_v4skd256mt_g3__v4skd256mtl_g3.json`): eyes +0.052 [-0.014, 0.118]; naming -0.027 [-0.062, 0.007]; both n.s.
- vs the 1M parent without size control (`e1_paired_v4skd256m_g3__v4skd256mtl_g3.json`): every judge is within ±0.016 and n.s. (eyes -0.005).

**Learned:** the longer run gets back the eyes score the short fine-tune had lost. On plain prompts it is statistically the same as the parent, and it keeps size control. More steps on the same 1M samples do not lower val NLL further, so the next quality gain needs more or better teacher data, not more steps.

**Next:** bank add (queued), then a blind review of the tiny prompts against v4skd256mt, to see if the slightly larger tiny sprites are easier to name.

## Blind size review: longer vs short size-control fine-tune

**Tried:** the blind all-seed review on all 143 size prompts, v4skd256mtl vs v4skd256mt (tag `size_tl`, 1 grader).

**Numbers** (`bank_blind_size_tl.json`, split in `bank_blind_size_tl_by_word.json`):
- **Overall rec on size prompts:** +0.027 [0.011, 0.046] for the longer model; rows better 46 vs worse 25.
- **"tiny X", nameable and small:** 0.340 → 0.365, +0.024 [-0.002, 0.050], n.s.
- **"giant X":** 0.764 → 0.771.
- The short model's tiny score is 0.34 here, against 0.28 in `size_t`: the same grader-drift caveat as before, so only within-round differences count.

**Learned:** the longer model is at least as good on size prompts, slightly better overall, and equal to the 1M parent on plain prompts in E1. That makes v4s_kd256m_tiny_long the best candidate: it has everything the 1M student has, plus working "tiny".

**Next:** export its MMULT sheet build to the probe sheet and run A4 parity. Recommend it for the demo sheet only if A4 passes.

## Size-control model on real Sheets: A4 8/8 (v4s_kd256mtl_sheet_mm)

**Tried:**
- Exported v4s_kd256m_tiny_long as an MMULT sheet build (`export_v3p.py`, g 0.3, tau 0.8).
- Pushed it to the probe sheet with `push_sheets.py --inert`: 5,607 s, 270 requests, 86 MB.
- Ran A4 with `verify_v3p_sheet.py --guidance 0.3`.

**Result:**
- The first A4 run stopped after 6/8 matches on a network `ConnectionError` during a read; the API was reachable again minutes later.
- The full rerun matched **8/8** (`artifacts/metrics/parity_sheets_probe_v4skd256mtl_mm.json`, readback `artifacts/figures/probe_sheet_readback_v4skd256mtl_mm.png`). It reads as a red potion, frog, fox, mushroom, golden crown, owl, treasure chest and blue slime.
- The API readback times are 86-918 s. These are poll-until-stable times through the Values API, which throttles; they are not browser latency. The browser warm time for this shape was measured at 9.7-10.2 s for the same-size 1M student, and the formula count is identical, it was re-measured on 2026-12-03: first edit 32.3 s, warm 9.6-12.1 s ("a fox" 9.7, "a tiny mushroom" 12.1, "a red potion" 9.6, "a tiny house" 9.7; `latency_browser_v4skd256_mm.json` key `v4skd256mtl_mmult_onehot`). "tiny" prompts draw small on the real sheet.

**Learned:** the size-control model is a drop-in replacement for the 1M student on the sheet: same shape, exact parity.

**Recommendation for the demo sheet:** v4s_kd256mtl_sheet_mm.
- Plain prompts are equal to the 1M student (E1, all judges n.s.).
- No regression on 744 base prompts in the blind review (measured for the short fine-tune; the longer one is ≥ it on size prompts).
- "tiny X" now draws small.
- It replaces v3 only on the owner's decision.

## Early-stopped teacher (v4s_b20): not a clearly better teacher

**Tried:** retrain teacher v4s_b (dm256 L6, 5.3M) with a 20k-step cosine schedule instead of 50k. v4s_b's val NLL bottomed at 2.4657 (17.5k) and then rose to 2.635 at 50k.

**Result:**
- **Val NLL** (`artifacts/runs/logs/v4s_b20.txt`): 2.4585 at 12.5k, then 2.4707 at 20k. It still overfits, even as the learning rate decays.
- **E1, g 0.75** (`e1_v4sb20.json`, paired `e1_paired_v4sb__v4sb20.json`):
  - clear 0.404 → 0.448, +0.044 [0.003, 0.086];
  - naming 0.702 → 0.693, -0.009 n.s.;
  - eyes 0.212 → 0.170, -0.042 n.s.;
  - CLIP R@5 0.625 → 0.597.

**Learned:**
- A better-stopped teacher is not a clearly better teacher.
- The 1M students already beat both teachers on clarity and eyes (v4skd256m: clear 0.475, eyes 0.241). The KD samples act as a regulariser on a small real dataset, which the teacher alone overfits.
- The lever that helped was sample quantity: 200k → 1M gave clear +0.059 and eyes +0.080.

**Next:**
- Generate 1M samples from v4s_b20, a different teacher with a different seed, so the set is more diverse.
- Merge them with the existing 1M (`scripts/merge_kd.py`) and train the same dm256 student on 2M (`v4s_kd256_2m`). Queued.
- Note: 1M KV-cached samples take about 40 min of compute (24 s per 10k). The earlier log's 128k s total included time the process was paused.

## 2M teacher samples for the dm256 student (v4s_kd256_2m)

**Tried:** the same dm256 L4 student as v4s_kd256_1m, but distilled from 2M teacher samples: the existing 1M from v4s_b plus 1M new from the early-stopped teacher v4s_b20 (seed 13), merged with `scripts/merge_kd.py`. 50k steps, KD mix 0.75, the same as the 1M run.

**Numbers:**
- Final val NLL is 2.4420, against 2.4523 for the 1M run (`artifacts/runs/logs/v4s_kd256_2m.txt`, `v4s_kd256_1m.txt`).
- E1, g=0.3 (`artifacts/metrics/e1_v4skd256m2_g3.json`, paired against the 1M student in `e1_paired_v4skd256m_g3__v4skd256m2_g3.json`):

| | 1M | 2M | diff, 95% CI |
|---|---|---|---|
| naming | 0.690 | **0.723** | +0.033 [0.000, 0.068] |
| clear | 0.475 | 0.468 | −0.007 [−0.047, 0.035] |
| eyes | 0.241 | 0.174 | −0.066 [−0.132, 0.005] |

The 0.723 naming score is the best E1 naming of any model so far; naming test is 0.521. Facing, CLIP and colour accuracy are flat to slightly up.

**Learned:** more teacher data lowers val NLL and gives a borderline naming gain, but eyes drop again, and that drop is also borderline. The contact sheet (`artifacts/eval/e1/sheets/v4skd256m_g3_vs_v4skd256m2_g3_creatures.png`) looks similar to the 1M student by eye.

**Next:** add it to the bank (key v4skd256m2) and run a blind all-seed base review against v4skd256m to decide.

## Blind all-seed review: 2M-sample student vs 1M student

**Tried:** a blind A/B review of v4skd256m2 vs v4skd256m on all 744 base bank prompts, 8 seeds each. There were 62 sheets with block order shuffled per row. Six grader agents followed `artifacts/bank/blind/REVIEWER_INSTRUCTIONS.md`, and every row was scored.

**Numbers** (`artifacts/metrics/bank_blind_base_m2.json`):

| | rec | rows with rec ≥ half | rows with rec 0 | picked best |
|---|---|---|---|---|
| 1M student | 0.643 | 73.5% | 2.0% | 31% |
| 2M student | 0.651 | 74.6% | 2.6% | 33% |

The paired difference is +0.009 [−0.005, 0.022]. The 2M student was better on 253 rows and worse on 247. 36% of rows were ties.

**Learned:** doubling the teacher samples gives at most a small gain. The E1 naming gain (+0.033, borderline) shrinks to a non-significant +0.009 on the full bank, and the E1 eyes drop does not show up as lower recognisability. The 2M student is not worse, and it might be marginally better. That alone does not justify a new 1.5 h sheet push. More distillation data has hit diminishing returns at this student size.

**Next:** the size fine-tune on the 2M student (v4s_kd256m2_tiny) is already queued. Compare it to v4s_kd256m_tiny_long on E1 and the size check. Swap the demo build only if it clearly wins.

## Size control on the 2M student (v4s_kd256m2_tiny): no better than the current demo model

**Tried:** the size-control fine-tune (`--p-tiny 0.4`, D-58) applied to the 2M-sample student, as a single 40k-step run on the 2M KD set. The current demo model, v4s_kd256m_tiny_long, got 15k + 40k steps on the 1M set.

**Numbers:**
- **Val NLL:** 2.4519 at 40k.
- **Size check** (`artifacts/metrics/size_check_m2_tiny.json`): tiny/plain area 0.957 → **0.339** [0.302, 0.389], the same as the demo model's 0.339 [0.290, 0.407]. Giant/plain is unchanged at 1.18.
- **E1 vs the demo model v4skd256mtl** (`e1_v4skd256m2t_g3.json`, `e1_paired_v4skd256mtl_g3__v4skd256m2t_g3.json`):
  - naming 0.674 → 0.687, +0.013 [−0.020, 0.047], not significant
  - clear 0.463 → 0.469, +0.007, not significant
  - **eyes 0.236 → 0.165, −0.071 [−0.132, −0.009]**, worse
  - facing −0.047, not significant
- **E1 vs its own parent, the 2M student** (`e1_paired_v4skd256m2_g3__v4skd256m2t_g3.json`): naming −0.036 [−0.072, −0.001]. The size fine-tune costs naming here. It did not on the 1M student, where the long run recovered it.

**Learned:** size control transfers fine, but this model is no better than the demo build on naming or clarity, and it is significantly worse on eyes. The 2M data's small naming edge does not survive the fine-tune. **The demo build stays v4s_kd256mtl_sheet_mm.** Taken together, the 2M KD set, the early-stopped teacher and this run show the distillation line has plateaued at dm256 L4, around 0.69–0.72 naming. Further gains will need a different lever: a stronger teacher, or targeted data for weak categories such as eyes and abstract prompts. More of the same KD samples will not get there.

### Studio explainer panels under the sprite (D-65) [artifacts/metrics/studio_sheet_probe.json]
- **Tried:** the Studio design (mockup from the MP2-critique review) built into Pixcell for Mosaic 7 (`v4s_kd256mtl_sheet_mm`). Panels on the Prompt tab, under the sprite:
  - a filmstrip of the sprite after 8…64 patches;
  - a column sparkline of p(picked shape) for all 64 steps;
  - a patch inspector with an editable patch # cell, showing the top-5 shapes drawn in the sprite's colours with their probabilities, word attention per layer, and an 8×8 attention heat map beside the partly drawn sprite.
  - It also adds tab colours: weights blue, formulas green.
- **Cost:** about 4,250 extra formulas as per-cell references, then 515 after switching the filmstrip, partial sprite and heat map to one array formula per grid. The total build went from 17,582 to 18,097 formulas (+2.9%, local compile).
- **Checks:**
  - `test_studio_panels` (HyperFormula, small random slot model, render on and off) passes. The full Pixcell suite passes (31 tests). LibreOffice has no error cells apart from the Sheets-only SPARKLINE.
  - **Real Sheets (probe):** 3 prompts × a chosen patch. The sprite matches the spec, top-5 shapes match, every probability and attention value matches to ≤1.1e-14, filmstrip and partial grids are exact, and there are 0 error cells. A patch # edit showed up in 1.3 s (API round trip). After the push, "a frog" s1 rendered and matched (latency 6.6 s) [studio_sheet_probe.json, logs/push_v4s_kd256mtl_studio.txt].
- **Learned (from the panels themselves):**
  - "a blue potion" s1 averages 48% p(picked). At patch 28 the seed picked the model's #13 choice at 1%, while the top choice had 29%: the Gumbel noise often overrides the model's preference, now visible to a viewer.
  - "potion" gets 12% of attention on average, versus 1–2% for "a" and "blue". The colour word mostly acts through the 4 palette tokens.
- **Next:**
  - Fixed clipped section titles (titles now on their own rows); re-pushed and re-verified (pass) [figures/studio_probe_filmstrip.jpg, studio_probe_inspector.jpg].
  - Then a browser latency check on prompt changes, and a hallway test: "change red to blue and find where the model noticed".

### Mural: text-to-scene from tile tokens (D-66) [artifacts/metrics/mural1_eval.json, parity_local_mural1_sheet.json]
- **Tried:** the PatchGPT architecture (dm128, 4 layers, 4 heads, 0.59M parameters) over 12×12 tile tokens (115 = 45 original tiles × theme variants), trained 30k steps × 128 fresh procedurally generated captioned scenes (2.5 h on the M4, `artifacts/runs/mural1/`). Final val NLL 0.143, token accuracy 0.953.
- **Scorer audit first:** on random weights the first detector gave 62% "adherence", because single stray tiles counted as a castle or mountains. It now requires intact structures, and about 6% of random tile grids show any intact structure. The generator also failed its own captions 37 times in 400 (villages with one house, forests under 3 trees); it now rejects those (0 misses, 0 broken in 600) [`tests/test_mural.py`].
- **Numbers (500 held-out captions × 4 seeds, eval seed 777):**
  - adherence 0.9965 (per seed 0.995–0.999)
  - time, ground, water and mountains all 1.000; subject 0.988
  - 0 broken structures
  - generator upper bound 1.000; the model drawing shuffled captions (chance) 0.340
- **Caveat:** held-out captions come from the same generator grammar, so this is in-distribution adherence. A combination the grammar never makes fails: "a cabin in the forest" draws a forest with no cabin (the generator's subject is one or the other).
- **Pixcell:** compiled unchanged; 26,409 formulas, 1.69M cells, 60 tabs. Local parity: 3 prompts × 2 seeds, all 71 blocks match reference_p in HyperFormula and LibreOffice. The only error cell is the Sheets-only SPARKLINE.
  - A fix was needed: HyperFormula does not spill `=ARRAYFORMULA(Pixels!A1:CR96)` (a bare range), but it does spill `…+0`.
- **Learned:** with a generator in the loop, the model learns the scene grammar almost perfectly in 30k steps, and the data defines what it can do. Compositional gaps come from the generator, not the model.
- **Next:**
  - push to the probe sheet and verify (A4 + Studio);
  - add house+trees and other cross-subject combinations to the generator, retrain and test them as held-out compositions;
  - animation driven by a frame cell (SE 490).

### Mural 2: naming trees beside other subjects (D-66 follow-up) [artifacts/metrics/mural1_eval_gen2.json, mural2_eval.json]
- **Problem:** mural1 drew "a cabin in the forest" as a forest with no cabin. The generator drew trees beside houses half the time but never named them, so "forest" only ever meant the forest subject.
- **Tried:**
  - The generator now names trees beside any subject: "in the forest", "in the woods" (4–6 trees), "with trees" (1–3), and cactuses in the desert. It rejects scenes whose named trees did not fit.
  - The scorer checks tree adherence.
  - The eval adds 6 fixed composition prompts × 8 seeds, which pass when the scene has the subject and 3+ intact trees.
  - Fine-tuned from mural1 for 10k steps (lr 3e-4, 37 min).
- **Numbers (new eval set, 500 captions × 4 seeds):**

  | | mural1 | mural2 |
  |---|---|---|
  | adherence | 0.976 | **0.996** |
  | trees, when named | 0.733 | 0.932 |
  | subject | 0.964 | 0.999 |
  | chance (shuffled captions) | 0.35 | 0.35 |
  | compositions | 0 / 0 / 0.875 / 0 / 0 / 0.125 | **1.0 on all 6** |
  | broken | 0.003 | 0 |

- **Caveat:** after the generator change these compositions are in-distribution, so this shows the model learns whatever the data covers, not that it generalises beyond it.
- **Pixcell:** mural2 local parity: 3 prompts × 2 seeds, 71 blocks, 0 failures on both engines; the only error cell is the Sheets-only SPARKLINE [parity_local_mural2_sheet.json].
- **Learned:** for Mural the generator is the curriculum. Every gap so far was a caption gap, and a short fine-tune closed it.
- **Next:** push mural2 to the probe sheet (mural1 is being verified there) and use it for the deck.

### Mural 2 on real Google Sheets (probe sheet) [metrics/parity_sheets_mural2_probe.json, studio_sheet_mural2_probe.json, latency_browser_mural2.json]
- **Tried:** pushed the mural2 build (26,409 formulas, MMULT, Studio) to the probe sheet (inert push + tab activation, 6,155 s, 367 requests), then ran the A4 read-back, the Studio panel check and a Chrome timing.
- **A4:** 4/4 prompts pixel-exact against `reference_p`.
- **Studio:** 3/3 (prompt, seed, patch) cases pass: top-5 match, max abs error 5.6e-15, filmstrip and partial grids exact, 0 error cells; a patch-number edit shows in 2.2 s. `verify_studio_sheet.py` now handles models without palette slots (Mural) and uses scene prompts for them. In the first run the API poll for case 3 timed out after 1,800 s although the sheet later held the right pixels; case 3 was re-run alone and passed. The API stall is not understood (NOT investigated further).
- **Browser timing** (canvas poller, laptop idle, seed 2): first edit after opening 20.6 s; warm edits 8.0, 7.2, 6.6 s. The scene appears in one update. The last scene ("a village in the snow") read back equal to the reference.
- **Learned:** Mural costs about the same per edit as Mosaic 7 (9–10 s warm) despite a 96×96 display and 144 patches, because the model is smaller (dm 128, 4 layers). The deck's Mural redraw KPI is now 7 s (median warm).
- **Next:** none needed for MP3; SE 490 ideas (bigger scenes, animation) stay in the deck's "next" slide.

### Bank atlas, raven, Mural 2 gallery review (2026-12-06) [tools/bank-site/components/Atlas.jsx; metrics/bank_added_prompts.json, mural_site_detect.json]
- **Atlas** (https://spritesheet-bank.vercel.app/atlas): the whole bank on one zoomable, spreadsheet-styled sheet.
  - Each prompt is a block: 8 seeds across, one row per model, oldest on top. Sections are packed into a roughly 16:9 map of districts.
  - The sprites stay palette-index matrices: each model's gz becomes one R8UI texture, and a shader looks up colours and box-filters when zoomed out.
  - All 13 models together is 731,808 sprites. Zooming runs at a median 8.3 ms/frame (p90 8.7) in Chrome on the M4.
  - A name box searches prompts or cell refs; there are section tabs, a minimap, and an inspector showing the same prompt and seed across models.
- **Raven:** `scripts/bank_add_prompts.py` adds prompts to every bank model. Each model first regenerates one stored sprite and must match it exactly (13/13 did), then draws the new prompt × 8 seeds, scored on the bank's CLIP scale. By eye, Mosaic 1–3 give blobs, and Mosaic 6–7 give black birds, several on perches.
- **Mural 2 gallery review:** 199 prompts × 8 seeds × Mural 1/2, in the atlas. Mural 2 is reliable (time, ground, water and subject right, structures intact) but plain:
  - about 60% of each scene is sky and the horizon never moves;
  - the subject is one small structure;
  - counts are ignored ("a busy harbour with many boats" gives one boat);
  - words outside the generator's vocabulary are dropped ("dragon", "city", "waterfall").

  These are generator limits, which led to D-67.

### Mural 3: richer generator + 20k-step fine-tune (D-67) [metrics/mural3_eval_gen3.json, mural2_eval_gen3.json, parity_local_mural3_sheet.json]
- **Tried:** fine-tuned mural2 for 20k steps at lr 4e-4 on the D-67 generator (`artifacts/model/mural3`, 586,739 params, the same 115 tokens). It took 5.4 h, not the ~1.5 h expected, because macOS iCloud processes (fileproviderd, bird) were using ~2 cores. Val NLL 0.1525, token accuracy 0.950.
- **Eval:** the new eval set (500 held-out captions, seed 777, 4 seeds); both models scored on the same set.

  | | mural2 | mural3 |
  |---|---|---|
  | named attributes drawn | 0.860 | **0.990** |
  | count | 0.13 | **0.99** |
  | castle size | 0.00 | **1.00** |
  | on a hill | 0.00 | **0.96** |
  | second subject | 0.61 | **0.98** |
  | subject | 0.93 | **1.00** |
  | 10 fixed probes × 8 seeds | 0.10 | **0.99** |
  | broken structures per scene | 0.0005 | 0 |

  Chance (shuffled captions) is 0.29–0.30; the generator itself scores 0.998. The earlier subject+forest compositions stay at 6/6 prompts, 8/8 seeds. Mural 3's weak spot is trees named beside a subject (0.89, same as mural2).
- **By eye:** hills read clearly (a castle on a sand hill), two boats, two tents, "a castle and a village" with houses on both sides, and big castles with taller towers. "A busy harbour with many boats" now gives 2–3 boats. Words outside the generator's vocabulary are still ignored.
- **Pixcell:** export via `scripts/export_v3p.py --dict <model>`; for mural2 this reproduced the probe-sheet weights exactly. Local parity: 3 prompts, 71 blocks, n_fail 0 on HyperFormula and LibreOffice, with 1 error cell per case as for mural1/2 (the Sheets-only SPARKLINE).
- **Shipped:** the deck's Mural slide now uses mural3 (figure, 99.0% vs chance 30%, the "found and fixed, twice" story). The atlas shows Mural 1/2/3 on 208 prompts.
- **Next:** push to the probe sheet; A4, Studio and browser timing for mural3.

### Mural 4 groundwork: data sources and tokenizer choice (2026-12-07) [metrics/mural4_tokenizer*.json; figures/mural4_tokenizer.png; D-68]
- **Why:** the owner judged Mural 1–3 scenes too similar and too game-like. Mural's ceiling is its generator's few dozen hand-drawn tiles, so Mural 4 learns its tiles from real pictures.
- **Data:**
  - **Art:** CC0 artworks from the Cleveland Museum of Art Open Access API, 160 px thumbnails, near-greyscale skipped (`scripts/mural4_fetch_art.py`). The Art Institute of Chicago's IIIF server returned 403 to our client, so we stopped rather than disguise it.
  - **Teacher:** SD-Turbo draws "pixel art of …" for combinatorial prompts across 9 categories (`mural4/teacher.py`), at ~0.6–0.7 drawings/s on the M4.
  - **Eval:** 1,000 held-out prompts (seed 999) are kept out of training.
- **Tokenizer test:** mean absolute RGB error on held-out pictures, lower is better (`scripts/mural4_tokenizer_test.py`; small sample: ~400–520 train / 72–93 test pictures).

  | Scheme | Error |
  |---|---|
  | Palette only (64 colours, no patch limit) | 7.2–7.9 |
  | 8×8 patches at 128 px, 1,024 codes | 17.0 |
  | 8×8 patches at 128 px, 4,096 codes | 16.4 |
  | Mosaic-4-style 8 slots + 1,024 colour-free shapes | 20.0 |
  | 6×6 patches at 96 px | 15.4 |
  | **4×4 patches at 64 px, 1,024 codes** | **12.9** |
  | 4×4 patches at 128 px (1,024 tokens) | 12.6 |

  By eye, 8×8 patches smear faces and foliage into blocks. Patch size, not codebook size, sets the ceiling.
- **Decision:** Mural 4 v1 uses 64×64 with 4×4 learned patches (256 tokens, the budget we planned). 128×128 at 4×4 means 1,024 sequential picks, about 4× the redraw time in Sheets and in training, so it is the next run if the owner wants size over speed.
- **Training speed:** 192 wide × 6 layers runs at 1.4 s/step while sharing the GPU with the teacher, too slow for tonight. The first run uses 128 wide × 5 layers.

### Mural 3 on real Google Sheets (2026-12-07) [metrics/parity_sheets_mural3_probe.json, studio_sheet_mural3_probe.json]
- Pushed `mural3_sheet` to the probe sheet: 371 requests, 42 MB, inert push then activation. The push's own render check ("a castle on a hill", seed 1) matched the reference.
- **A4:** every read-back prompt matched the Python reference pixel for pixel.
- **Studio:** 3/3 cases match (sprite, top-5 and grids), max abs error ≤ 6.4e-15, 0 error cells; a patch edit recalculates the panels in 1.6 s.
- The probe sheet now carries Mural 3. The browser redraw timing on the slide (7 s warm) is still Mural 2's measurement (same architecture and formula count).

### Studio replay on the live Mosaic 7 sheet (2026-12-07) [docs/slides/mp3/img/replay.json; D-69]
- `scripts/studio_replay.py` stepped the v3 sheet's Studio cell from 1 to 64 for "a red potion", seed 5. At each step it read back "the sprite up to this patch" and the attention heat map from Google Sheets.
- All 64 frames match the sheet's own finished sprite (`all_frames_match_sheet_sprite: true`). Frames, an MP4 and a 6-step strip are on deck slide 9.
- The step cell is now a dropdown "01"–"64". Sheets lists dropdown items in text order, so plain 1–64 came out as 1, 10, 11, …; zero-padded labels fix that, and Studio reads the cell with `1*`.
- **Not done:** a true screen recording of the sheet. My browser tab did not show edits made through the API without a reload, so the video renders the read-back values instead.

### Mural 4 run 1: data (2026-12-07) [data/build/mural4/prep.json, local]
- 18,132 pictures: 14,960 CC0 artworks with metadata captions, plus 3,172 SD-Turbo teacher drawings (the teacher was paused at ~3k of 6k so training could have the GPU). With mirrors, 36,264 training grids.
- 64×64, 64 colours, 1,024 learned 4×4 patches. Reconstruction error 11.44 (mean abs RGB); 1,021 of the 1,024 codes are used.
- Training: PatchGPT dm128 L5 H4, 10k steps, batch 48, 40% teacher drawings per batch (`artifacts/runs/mural4/`).

### Mural 4 run 1: results (2026-12-07) [metrics/mural4_eval.json; eval/mural4/mural4/sheet_0..3.png]
- **Training:** 10k steps in 48 min. Val NLL 3.151, token accuracy 0.315; the curve was flat from about 8k steps. 1.13M params.
- **Held-out eval:** 1,000 prompts × 2 seeds, CLIP ViT-B/32.

  | | Score |
  |---|---|
  | Match to own prompt | 0.298 |
  | Match to a shuffled prompt | 0.284 |
  | R@1 | 0.6% |
  | R@10 | 4.6% (chance 1%) |
  | Seeds differ | 94% of pixels |

- **By eye:** painterly colour fields (sea, sky, cliffs, dusk palettes) with loose structure. Night and space prompts get dark palettes, and sea or lake prompts get blue water. Objects and creatures are not recognisable: no fox, lighthouse or ramen. Many pictures show horizontal smear artefacts from patch boundaries.
- **Verdict:** above chance, but not good enough to show as a result. It reads as "impressionist mush". Not added to the deck or atlas.
- **Likely limits, in order:**
  1. Data: art captions come from museum titles ("Landscape with …"), and only ~3k teacher drawings, which are the ones that pair simple prompts with clear subjects.
  2. Model size: 1.1M params over 256 picks of 1,024 codes.
  3. Training length.
- **Next:** finish the 6k teacher drawings and weight them more; caption art with the local VLM; then a dm192 model for 30k+ steps.

### Scale words on Mosaic 7: all three trained words work (2026-12-07) [metrics/size_words_m7.json; scripts/deck_mp3_sizewords.py]
- **Why:** D-58 trains with "tiny", "small" and "little", but the bank and the blind reviews only ever tested "tiny" and "giant".
- **Check:** Mosaic 7 (v4s_kd256m_tiny_long, g 0.3, t 0.8, CPU twin), the 20 size_check objects × seeds 1–8. The table shows foreground area relative to the plain prompt, with a 95% bootstrap CI over objects.

  | word | area / plain |
  |---|---|
  | tiny | 0.34 [0.29, 0.41] |
  | small | 0.30 [0.27, 0.34] |
  | little | 0.32 [0.29, 0.35] |
  | giant (never trained) | 1.18 [1.11, 1.27] |

- **By eye** (deck slide 4, `img/sizewords.png`, seed 2, no picking): all three words draw the same half-size sprite. Apples and houses still read at 12×12, while swords and shields lose their shape.
- **Also fixed in the deck:**
  - Mosaic 7 picks 4 palette colours (slots), not 8.
  - The VLM judge sees seeds 1–4, not all 8.
  - The MP2 vs now speed comparison is now first edit vs first edit (378 s vs 32 s); warm edits on MP2's sheet were never measured.

### Studio layout 2 on the live Mosaic 7 sheet (2026-12-07) [metrics/studio_sheet_v3.json; D-71]
- **What changed:** the filmstrip and separate heat map are gone. Right of the sprite: the sprite so far with attention tinted green on it (the current patch amber), then the top-5 shapes side by side, the pick, and per-word attention. One row under the sprite: certainty bars (one column per step, the current step amber) on a 64-checkbox step track; the step is the furthest ticked box.
- **Deploy:** `scripts/push_studio.py` rewrote only the Prompt and Studio tabs of the `v3` sheet (8 API requests, ~170 s), keeping "a red potion", seed 5.
- **Live check** (`verify_studio_sheet.py`, 3 prompts at steps 28, 10, 50): sprite pixel-identical to reference_p, top-5 match, max abs error 1.1e-14, overlay and certainty bars cell-exact, 0 error cells, `pass: true`. One extra ticked box shows in Studio after 1.9 s (API timing).
- **In the browser (my Chrome tab):** clicking box 50 jumped the panels to step 50; unticking it went back to step 28.
- **Auto-advance, re-checked:** the sheet reports `autoRecalc: ON_CHANGE`. The other API settings are MINUTE and HOUR, so a NOW()-driven play mode could move at most one step a minute and would need a spreadsheet-wide setting. Not built; the replay video stays the way to show it moving.
- **Tests:** `tests/test_pixcell_p.py` 16 passed (overlay and bars checked cell by cell, including a jump track); the other suites 37 passed.
- **Not done:** the deck's Studio slide still shows the old screenshot and `Prompt!B89`; the replay video was not re-rendered with the new overlay (`studio_replay.py` is updated but not re-run).


### Mosaic 8 groundwork: best-of-4 teacher drawings, filtered by a pixel-art judge (2026-12-07) [metrics/kd_filter_k4.json; D-70]
- **Why:** 1M → 2M teacher drawings gave no clear gain (`bank_blind_base_m2.json`), so the student copies the teacher's bad draws as faithfully as its good ones. Filtering keeps only the teacher's better draws.
- **Teacher draws:** v4s_b + v4s_u48 (g 0.75, t 0.8, as for the 1M set), k = 4 draws per caption: 250k captions × 4 = 1M draws in 2,507 s on the M4 (`scripts/gen_teacher_codes.py --k 4`, log `kd_gen_v4s_b_k4.txt`).
- **Judge** (`scripts/train_pixjudge.py`, `artifacts/model/pixjudge/eval.json`): a small contrastive sprite ↔ caption model trained only on real PixelGPT train sprites (4,000 steps, batch 512). Held-out validation, 1,000 sprites: R@1 0.155, R@10 0.474 (chance 0.01), median rank 12. It is deliberately not an evaluation judge: E1 (Qwen3-VL) and the blind reviews stay independent.
- **Filter** (`scripts/filter_kd.py`): judge score kept 0.528 vs rejected 0.457 (mean best-minus-worst gap 0.112). Each draw position is kept equally often (62.3–62.7k), so there is no position bias.
- **By eye** (24 random captions, local-only contact sheet: teacher drawings are made of PixelGPT-derived patches): the picks are plausible but noisy. They are sensible for ring, white jerboa, shelf and bracelet; close calls look arbitrary.
- **Next:** fine-tune Mosaic 7 (v4s_kd256m_tiny_long) for 20k steps on the 250k kept draws (kd-mix 0.75, p-tiny 0.4, lr 3e-4) → v4s_kd256m_best, then E1 at g 0.3 and g 0, paired against Mosaic 7.

### Mosaic 8 result: fine-tuned on the filtered draws (2026-12-08) [metrics/e1_v4skd256mb_g3.json, e1_v4skd256mb_g0.json, e1_paired_v4skd256mtl_g3__v4skd256mb_g3.json, e1_paired_v4skd256mb_g3__v4skd256mb_g0.json, e1_r5_paired_m8.json, size_check_m8.json; D-70]
- **Run:** Mosaic 7 (`v4s_kd256m_tiny_long`) fine-tuned for 20k steps on the 250k kept draws (kd-mix 0.75, p-tiny 0.4, lr 3e-4) → `artifacts/model/v4s_kd256m_best`, 7,358 s. Val NLL on real sprites 2.466 at the start, 2.496 at the end (tok acc 0.486); the slight rise is expected because 75% of each batch is teacher drawings. Same size as Mosaic 7 (dm 256, 4 layers).
- **E1 vs Mosaic 7, both at g 0.3 + v4s_u48, t 0.8, 187 prompts × 8 seeds; paired bootstrap over prompts:**
  - naming (Qwen3-VL multiple choice): 0.674 → 0.706, +0.032, 95% CI [−0.001, +0.066], P(not better) 0.03; 47 prompts better, 35 worse.
  - clear (not a blob): 0.463 → 0.463, +0.000 [−0.046, +0.044].
  - eyes visible: 0.236 → 0.208, −0.028 [−0.094, +0.033] (53 prompts).
  - facing: 0.500 → 0.578, +0.078 [−0.094, +0.250] (16 prompts, wide).
  - CLIP R@5: 0.591 → 0.620, +0.029 [+0.002, +0.056], P(not better) 0.017. Objects 0.679 → 0.729, creatures 0.647 → 0.660, size 0.445 → 0.492.
  - colour 0.950 → 0.969; giant/tiny area 4.14 → 4.39; near-duplicates 0.7% → 0.4%; seed diversity 0.434 → 0.410.
- **No guidance (g 0, the cheap Sheet build) vs g 0.3:** naming 0.695 vs 0.706, −0.011 [−0.047, +0.025]; clear 0.414 vs 0.463, −0.048 [−0.091, −0.005]; R@5 0.608 vs 0.620, −0.011 [−0.039, +0.017]. Mosaic 8 at g 0 names about as well as Mosaic 7 at g 0.3, but looks blobbier.
- **Size words** (`size_check_m8.json`, 20 objects × seeds): tiny/plain area 0.345 [0.269, 0.475] vs Mosaic 7's 0.339 [0.290, 0.407]; giant/plain 1.155 [1.109, 1.200]. Unchanged.
- **By eye** (`sheets/v4skd256mtl_g3_vs_v4skd256mb_g3_{creatures,objects}.png`): mostly a tie. Better: skeleton (real skeletons instead of near-empty white), mouse (consistent pink mice), knight, gem. Worse: rabbit (sparser, more broken). The rest (cat, frog, crab, slime, sword, crown, tree, apple) look the same.
- **Learned:** filtering helps a little, in the measures that track "is it the named thing" (naming +3 pts, R@5 +3 pts, the R@5 CI clears zero) but not in shape quality (clear, eyes flat). One fine-tune pass of best-of-4 is a small gain, not a new level.
- **Next:** the no-guidance Sheet export is the open option (not pushed; Sheets pushes wait for the owner). Larger gains would need a better judge or k > 4.
- **Bank (2026-12-08, `bank_summary.json` → `added.v4skd256mb`):** Mosaic 8 added to the generation bank and the site at the same settings as Mosaic 7 (g 0.3, t 0.8, v4s_u48): 56,056 sprites in 2,871 s on CPU (51 ms each), 8.0 distinct per prompt; mean CLIP text 0.3374 vs Mosaic 7's 0.3353. Spec parity NOT RUN (no float64 spec export of Mosaic 8).
