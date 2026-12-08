# PROGRESS: SpriteSheet v32

## Status 2026-12-07 (MP3 due tonight; reviews Dec 8)
- **Deliverables:**
  - deck cut to 8 slides (course limit 5–8): `docs/slides/mp3/index.html` and `slides.pdf`;
  - 4-speaker script, ~4:24: the Notion page "MP3 video script (source of truth)", mirrored in `docs/slides/mp3/script.md`;
  - yellow cells for the team: process sentence, own AI experience, licence choice, learner and human naming tests.
- **Studio layout 2 (D-71), live on `v3`:** panels beside the sprite (overlay with attention tint, top-5 shapes, words), certainty bars on a 64-checkbox step track under it (step = furthest ticked box). Verified live: `studio_sheet_v3.json` pass, max err 1.1e-14, 0 error cells; ticking box 50 in Chrome jumped to step 50. Redeploy Studio only with `scripts/push_studio.py --model artifacts/model/v4s_kd256mtl_sheet_mm --sheet v3`. To do: deck Studio slide (new screenshot, `Prompt!C38:BN38` track instead of B89) and a replay re-render.
- **Studio step cell (D-72), live on `v3`:** the checkbox track is replaced by one number cell, Prompt!B38 (1-64); the amber marker in the certainty bars stays.
- **Mural 3:** live on the probe sheet. The first render matches the reference (7.9 s). The A4 read-back and Studio check are running in `artifacts/runs/logs/mural3_chain.txt`.
- **Bank site:** copy trimmed and the atlas carries Mural 1–3. Deployed to spritesheet-bank.vercel.app; redeploy after the latest edits.
- **Bank site, 2026-12-08:** Mosaic 8 (`v4skd256mb`, D-70) added, listed first: 7,007 prompts × 8 seeds = 56,056 sprites, CPU 2,871 s (`bank_summary.json`). 14 models, redeployed; no visual-review verdicts for it yet; spec parity NOT RUN (no float64 spec export of Mosaic 8, same as Mosaic 7's bank entry).
- **Mural 4 (D-68, in progress):** CC0 art (Cleveland) + SD-Turbo teacher data downloading and generating into `data/raw/mural4/`. Tokenizer chosen as 64×64 with 4×4 learned patches (docs/09). Next:
  1. `uv run python -m spritesheet.mural4.prep`
  2. `uv run python -m spritesheet.mural4.train --cfg '{"dm":128,"H":4,"mlp":384,"layers":5}' --steps 10000 --out artifacts/model/mural4`
  3. evaluate on the 1,000 held-out prompts
  4. export with `scripts/export_v3p.py --model artifacts/model/mural4`
  5. local parity, then a sheet push
- **Explainer:** `docs/12-mural.md`.

Started 2026-11-04 ~00:30 EST (overnight `/goal` run). Updated after every milestone.

## Definition of done

| ID | MUST/STRETCH | Item | Status | Evidence (command → key line) |
| --- | --- | --- | --- | --- |
| A1 | MUST | Tokenizer parity | PASS | `uv run pytest -q` + `artifacts/metrics/parity_tokenizer.json` → 320 prompts, 0 mismatches in HyperFormula 3.5.0 and LibreOffice 26.8 |
| A2 | MUST | Op parity (HyperFormula + LibreOffice) | PASS | `artifacts/metrics/parity_ops.json` → pass=true; per-block max_rel ≤ 4.2e-13 in both engines (v1); v2 ops: `parity_ops_mdm*.json` |
| A3 | MUST | End-to-end parity (local) | PASS (v1-XL = artifacts/model/v32) | `scripts/verify_e2e.py --model artifacts/model/v32 --prompts 200 --seeds 2` → `artifacts/metrics/parity_local.json`: HyperFormula 400 cases max_rel 4.74e-13, LibreOffice 400 cases max_rel 3.7e-13, 0 pixel/style mismatches, all 7 styles (from the clean-clone run below) |
| A4 | MUST* | End-to-end parity (Google Sheets) | PASS (v1-XL = artifacts/model/v32) | `scripts/verify_sheets.py --model artifacts/model/v32 --prompts 20 --skip-push` (after a push of the same model) → `A4 sheets[v32]: cases=20 max_rel=9.31e-14 pixel_mismatch=0 style_mismatch=0 latency median=38.3s -> PASS` (`parity_sheets.json`); the checker re-reads once if a value is read mid-recalculation (recorded as `rereads`) |
| A5 | MUST | Data pipeline tests | PASS | `uv run pytest -q tests/test_data.py` → `9 passed` |
| B | MUST | Quality metrics | PASS | `spritesheet.evaluate --model artifacts/model/v32` → `artifacts/metrics/quality.json` (6 sets incl. pixel, attribute, CLIP concept, seed diversity); generalisation R-precision → `generalization.json` |
| C1–C3 | MUST | Retrieval / BoW / no-CLIP-table | PASS | `baseline_retrieval.json`; `abl_bow.json`, `abl_nocliptable.json`, summarised in `ablations.json` + `generalization.json` |
| C4 | MUST | SpriteX32 head-to-head | PASS | `scripts/bench_spritex32.py` → `artifacts/metrics/spritex32.json` (CLIP score: held-out combos 0.267 vs 0.249; figure kept local: SpriteX32 outputs depict Pokémon IP) |
| C5 | MUST | Data-scaling + mixture ablations | PASS | `abl_pg5k/pg10k/base/emojionly/pgmajor` → `ablations.json`, `data_scaling.json`, `generalization.json` (+ correction in docs/09) |
| D | MUST | Systems numbers | PASS | `scripts/systems_metrics.py --model artifacts/model/v32` → `systems.json` (1,282,295 cells, 169,526 formulas, Sheets median 30.6 s via API) |
| E | MUST | Related-work table | PASS | `scripts/related_work.py` → `related_work.json` |
| F | MUST | Figures | PASS | hero_grid, variations, vs_target, unseen_words, seeds, vs_spritex32 (local only), network_tabs, pipeline.svg, latency_cells (+ data_scaling, line-ups) |
| G | MUST | `scripts/verify_all.sh` | PASS | Fresh `git clone` of origin @1c6fe93, `bash scripts/verify_all.sh` → exit 0 in 156 min: pytest PASS (19 passed; 8 data tests skip on a clean clone because raw data is not redistributable, A5 runs on the local build), A3 PASS, A4 PASS (20 prompts, max_rel 9.31e-14), H PASS. Log: `artifacts/runs/logs/verify_all_clean.txt` |
| H | MUST | `scripts/check_claims.py` | PASS | `uv run python scripts/check_claims.py` → `checked 26 numbers in claims blocks … PASS` (README Results section) |
| S1–S5 | STRETCH | see GOAL.md | TODO | |

## Log
- 00:30 · Setup verified: Sheets probe PASS (service account → shared sheet), MPS available, data + CLIP local.
- 00:45 · Data pipeline done (tier 0: 300 concepts / 1,800 bases; tier 1: 1,409 concepts, 8,358 emoji bases + 20,000 PixelGPT; S = 7 styles, K = 32). CLIP word table V = 12,119, d = 64 (d chosen by a synonym-rank check: puppy→dog rank 37 at d=64 vs 233 at d=32).
- 00:50 · torch twin == numpy reference (test). Tier-0 bring-up (165k params, 4k steps): shapes and colours right, details blurry; train fg-pixel acc ≈ 0.50. Training a larger model (C = 96/64/48/32, 15k steps).
- Pixcell compiler + oracles: A1 (320 prompts) and A2 (2 random models × 10 cases) PASS on HyperFormula + LibreOffice; A3 random-v32 100 cases PASS; A4 random-v32 20 prompts PASS on Google Sheets; R1/R3 spikes in artifacts/metrics/spikes.json (random weights; rerun A3/A4 with the trained model).
- 03:50 · A3 PASS on trained v1 (400 cases × 2 engines). A4 PASS earlier (20 prompts, median 30.6 s). v2a (diffusion) underperformed v1; v2b (+ spatial prior, with PixelGPT) and v2c (PixelGPT-majority) training. Switched generalisation measurement to CLIP R-precision (see docs/09).
- 06:00 · C4 SpriteX32 bench, D systems, E related work, F figures done for v1 main. v2c (diffusion, 4 steps) uploading to the diffusion sheet (inert method). v1-XL training (ETA ~08:00).
- 2026-11-05 04:30 · **v3 final model live on the v3 sheet:**
  - **Model:** `v3p_a` (causal PatchGPT, dm128 L4, 3×3 patches from a 1024-entry dictionary) plus the in-sheet classifier-free guidance chain `v3p_u48` (D-55). Total 493,532 formulas including the display (`systems_v3p.json`), t=0.8. Export: `artifacts/model/v3p_a_g1_sheet`.
  - **Guidance:** a live cell, Prompt!B4, set to 0.75.
  - **Verified:** `scripts/verify_v3p_sheet.py` → `parity_sheets_v3p.json`: 8/8 prompts read back from Google Sheets match the spec pixel for pixel. Figure: `v3_sheet_readback.png`.
  - **Latency:** ~110–137 s to the first consistent image, ~136–167 s until stable.
  - **Quality:** novel R@5 0.61 [0.52, 0.70], against v1-XL 0.41 (r15).
  - **Rejected:** grouped / distilled / fine-tuned variants did not beat it (docs/09 r8–r17).
  - **Next:** slides (`docs/slides/`); team info TODOs are for the team.
- 2026-11-21 · **MP3 model push: E1 eval, then v4 slot tokens** (docs/09 "MP3 push"; D-56, D-57):
  - **E1 eval:** 187 fixed prompts × 8 seeds, no picking. Blind VLM judge (Qwen3-VL-8B, `tools/vlm`), CLIP, colour/size/diversity/near-duplicate checks. Commands: `scripts/evalkit.py gen|score|sheet`, `scripts/e1_table.py`, `scripts/e1_paired.py`. GPU and judge jobs run **one at a time** through `scripts/jobq.sh` (16 GB laptop: parallel jobs crashed it).
  - **v4s_a** (slot tokens, same size as v3) beats deployed v3:
    - naming 0.596 vs 0.539;
    - clear 0.316 vs 0.223;
    - eyes 0.146 vs 0.047;
    - paired bootstrap CIs all above 0 (`e1_paired_v3__v4s.json`).
  - **Pixcell** compiles slot models: Gate A2 passes. The spec matches the torch E1 grids 24/24. `v4s_a_sheet` (g 0.75, t 0.8) is being pushed to the **probe** sheet. The v3 demo sheet is unchanged.
  - **Running:** teacher `v4s_b` (dm256 L6, 50k steps, ~9 h; queue `artifacts/queue/jobs.txt`).
  - **Next:**
    1. distil the teacher into a dm128 L4 student;
    2. evaluate on E1;
    3. size control and colour richness are the weak spots;
    4. facing needs labels (29 of 217k captions mention it).
- 2026-11-30 · **dm256 distilled student, MMULT build to ~17.6k formulas, bank site at 7 models** (docs/09 "Wider distilled student", "Speed experiment 4/5"; D-59, D-60, D-61):
  - **Model:** `v4s_kd256` (dm256 H8 L4, 2.69M params, distilled from teacher `v4s_b`): naming 0.687, clear 0.416, about teacher level; eyes 0.160 vs teacher 0.212 (`e1_v4skd256_g3.json`, `e1_paired_v4skd_g3__v4skd256_g3.json`). Best model small enough for the sheet.
  - **Sheet build:** `artifacts/model/v4s_kd256_sheet_mm` (g 0.3, t 0.8). Per-row MMULT (D-59) + one-hot MMULT lookups on an `Idx` tab (D-60): 17,576 formulas, grid 5.54M cells (`formulas_mm_onehot.json`). A4 on the probe sheet: 8/8 pixel-exact (`parity_sheets_probe_v4skd256_mm.json`).
  - **Browser latency** (canvas poller, `latency_browser_v4skd256_mm.json`): first change ~53–56 s, warm prompt change 9.3–9.6 s.
  - **Rejected:** D-61 attention fold (12,012 formulas) was slower in the browser under the same conditions (12.1–14.5 s vs 9.4–9.6 s); kept opt-in (`att_fold`, off).
  - **Bank site:** 7 models, deployed to the `spritesheet-bank` Vercel project (always pass `--project spritesheet-bank`; `.vercel/project.json` points at a stray `bank-site` project, not deleted, owner to decide).
  - **Running:** `v4s_kd192` (dm192 middle point) training; its E1 gen + judge are queued in `artifacts/queue/jobs.txt`.
  - **Open for the owner:** replace v3 on the demo sheet with the dm256 student? (not done; demo sheet unchanged).
- 2026-12-02 · **Blind all-seed bank review; guidance chain costs nothing in time** (docs/09, from "Blind all-seed review of the whole base bank"):
  - **Bank:** dm192 student added (7,006 prompts × 8 seeds, 24/24 spec-parity) and deployed to https://spritesheet-bank.vercel.app (8 models).
  - **Blind review, every seed** (`scripts/bank_blind_sheets.py`; model-based graders, blind to model, `bank_blind_base3.json`, `bank_blind_var3.json`): share of seeds recognisable, all 744 base prompts: v3 0.364, dm192 0.603, dm256 0.615; 1,200 variant prompts: v3 0.389, dm192 0.662, dm256 0.695 (dm256 − dm192 +0.033 [0.020, 0.046]). Grader overlap r 0.92, gaps reproduce (`bank_blind_agreement_base3_dup.json`).
  - **Weak point:** modifiers given a recognisable object: colour 0.91, material 0.70, state 0.54, size 0.18 (`bank_blind_var3_by_axis.json`).
  - **Sheets:** no-guidance dm256 build A4 8/8 but warm 9.3–10.5 s, same as guided; dm192 6.3–6.6 s.
  - **Running:** `v4s_kd256_1m` (1M KD samples) training; val NLL already 2.495 at 12.5k vs the 200k run's best 2.519. E1 + judge queued after it.
  - **Owner decisions pending:** which build replaces v3 on the demo sheet (dm256 guided / dm256 g0 / dm192); the stray Vercel project "bank-site".
  - **Not done:** human blind naming test; learner tour tab.
- 2026-12-02 (night) · **Size-control student is the best candidate and passes A4 on the probe sheet** (docs/09 from "Blind all-seed review: size-control student"):
  - **Blind review (all 744 base prompts):** v4skd256mt vs v4skd256m +0.009 [-0.000, 0.018], so no regression (`bank_blind_base_t.json`). On size prompts, "tiny X" is small and nameable in 28% of seeds vs 1% (`bank_blind_size_t_by_word.json`).
  - **Longer fine-tune `v4s_kd256m_tiny_long`:** eyes recovered; plain E1 equals the 1M parent (all n.s.); +0.027 [0.011, 0.046] rec on size prompts vs the short fine-tune (`bank_blind_size_tl.json`). Val NLL flat over 40k extra steps, so the student has plateaued on the 1M samples.
  - **Probe sheet now holds `v4s_kd256mtl_sheet_mm`:** A4 8/8 (`parity_sheets_probe_v4skd256mtl_mm.json`). Browser: warm 9.6-12.1 s, first edit 32.3 s; "a tiny frog" draws small on the real sheet (`latency_browser_v4skd256_mm.json`).
  - **Bank site:** 12 models (added v4skd256mt, v4skd192m, v4skd256mtl).
  - **Owner decisions pending:** demo sheet build (recommend v4s_kd256mtl_sheet_mm); share the naming test; stray Vercel project "bank-site".
- 2026-12-02 (afternoon) · **dm192 on 1M samples; size control on the best student** (docs/09 from "1M teacher samples for the dm192 student"):
  - **Probe sheet:** the 1M student's MMULT build passes A4 8/8; warm prompt changes take 9.7-10.2 s, the same as dm256 (`parity_sheets_probe_v4skd256m_mm.json`, `latency_browser_v4skd256_mm.json`).
  - **dm192 1M student:** E1 clear +0.059 [0.020, 0.099] vs the 200k dm192; ties the old dm256 student; trails dm256 1M by -0.037 (n.s.) (`e1_paired_*v4skd192m_g3.json`). dm256 1M stays the sheet recommendation.
  - **Size control:** `v4s_kd256m_tiny` (15k-step D-58 fine-tune of the 1M student) draws "tiny X" at 0.28x area [0.26, 0.31], against 0.93x before (`size_check_tiny.json`, figure `size_check_v4s_kd256m_tiny.png`). Plain E1 changes are n.s.; eyes -0.057 [-0.123, 0.005] is borderline.
  - **Running:** bank adds for v4skd256mt and v4skd192m (CPU, queue). Next: blind all-seed review of v4skd256mt vs v4skd256m on base prompts and the size axis, then a site redeploy.
- 2026-12-02 (overnight) · **1M-sample student is the best sheet model; human naming test page built** (docs/09 from "1M teacher samples for the dm256 student"):
  - **Model:** `v4s_kd256_1m` (dm256 student, same shape/formula count as dm256, trained on 1M KV-cached teacher samples). E1 vs the 200k student: clear +0.059 [0.016, 0.103], eyes +0.080 [0.014, 0.146], naming unchanged (`e1_paired_v4skd256_g3__v4skd256m_g3.json`).
  - **Blind all-seed review vs the 200k student:** recognisable +0.043 [0.031, 0.055] on all 744 base prompts, +0.029 [0.014, 0.044] on 600 variants; modifiers unchanged (`bank_blind_base_m.json`, `bank_blind_var_m.json`).
  - **Bank site:** 9 models, the 1M student first (24/24 spec parity), redeployed.
  - **Probe sheet:** the 1M student's MMULT build is being pushed, A4 (`verify_v3p_sheet.py --sheet probe --guidance 0.3`) runs right after; log `artifacts/runs/logs/verify_v4s_kd256m_mm.txt`.
  - **Size control:** `v4s_tiny` (D-58) shrinks "tiny X" to 0.30× area; all other models ignore size (`size_check_v4.json`). Queued: 1M student + p_tiny fine-tune, size check, E1.
  - **Queued (GPU, serial):** dm192 on the 1M samples → E1 + judge; then the size fine-tune above.
  - **Human naming test:** https://claude.ai/artifact/Q9418NPbLLWgu4c7i24k5p (private; owner shares it with interact access). 48 nameable bank prompts, models v3/dm192/dm256/dm256-1M rotated per viewer; answers in the artifact db, key in `artifacts/bank/naming/key.json` (local). Score with `scripts/make_naming_test.py --score`.
  - **Tour tab:** done (D-63), on the probe sheet.
  - **Owner decisions pending:** demo sheet build (now recommend the 1M student once A4 passes); share the naming test; stray Vercel project "bank-site".
- 2026-12-03 (morning) · **2M-sample student (v4s_kd256_2m):** distilled from 1M v4s_b + 1M v4s_b20 teacher samples (`scripts/merge_kd.py`).
  - **Val NLL:** 2.4420 vs 2.4523 for the 1M student.
  - **E1 naming:** 0.723, the best so far, +0.033 [0.000, 0.068] (borderline).
  - **E1 eyes:** −0.066 (borderline).
  - **Blind all-seed review** (744 prompts, `bank_blind_base_m2.json`): +0.009 rec [−0.005, 0.022], not significant.
  - **Bank:** added as v4skd256m2; site redeployed.
  - **Verdict:** more KD data has diminishing returns. The demo recommendation stays v4s_kd256mtl_sheet_mm.
  - **Running:** size fine-tune on the 2M student (v4s_kd256m2_tiny), then size check and E1.
  - **GitLab:** no new Whiplash peer reviews as of 2026-12-03.
- 2026-12-04 · **Studio explainer panels (D-65) on the probe sheet (Mosaic 7):**
  - **What's on the Prompt tab, under the sprite:**
    - filmstrip;
    - certainty column chart;
    - patch inspector: top-5 shapes, word attention per layer, and an attention heat map beside the partly drawn sprite;
    - tab colour key.
  - **Size:** +515 formulas (18,097 total).
  - **Verified on real Sheets:** values match reference_p to ≤1.1e-14, grids are exact, and there are 0 error cells (`studio_sheet_probe.json`). The local tests pass.
  - **Re-pushed** with the title-row layout fix; `verify_studio_sheet.py` passes again (patch edit 3.1 s). Screenshots: `artifacts/figures/studio_probe_{filmstrip,inspector}.jpg`.
  - **Next:**
    - re-run `verify_studio_sheet.py` after the push;
    - browser latency check on prompt changes;
    - a 3-person "change red to blue and find where it noticed" test;
    - Mural scene prototype (awaiting owner go-ahead).
  - **Model names:** Mosaic 1–7 (D-64) on the bank site.
- 2026-12-05 · **MP3 push (deadline Dec 7):**
  - **Deck draft:** `docs/slides/mp3/` (12 slides, spreadsheet chrome, light theme). `scripts/deck_mp3.py` writes `data.json` from metrics and builds the lineups from the stored bank: the first 10 bank prompts at seed 1, unpicked. Yellow cells mark what the team must fill in (team process, own AI experience, licence decision, learner and human tests). Narration is in `script.md` (~5 min). Built only from new files; the owner's uncommitted `docs/slides/*` edits are untouched.
  - **Scorecard:**
    - Criterion 1 is PARTLY met: naming and R@5 are up and size works, but facing did not improve and the judges are AI.
    - Criteria 2 and 3 are met.
    - Criterion 4 is PARTLY met: built, but the learner test is NOT RUN. The protocol is in `docs/11-learner-test.md`.
  - **Human naming pilot:** 1 viewer × 48 sprites (`naming_human.json`), too small for any claim. Needs 5+ viewers.
  - **Mural:**
    - `detect.attrs_of` now counts only intact structures; random tiles land at about chance.
    - The generator rejects villages under 2 houses and forests under 3 trees (0 misses and 0 broken in 600 scenes).
    - Added `tests/test_mural.py` and `scripts/eval_mural.py`, which reports generator and shuffled-caption baselines.
    - The `mural1` run (30k steps) is training. Its step-5000 snapshot already shows the named time, ground, water and subjects, but "a cabin in the forest" has no cabin yet.
  - **Running:**
    - Mosaic 7 + Studio push to the demo sheet (`v3`), then A4 and Studio verification (logs `verify_demo_*.txt`).
    - After training: `eval_mural.py --figure`, then export, push to probe, verify and record D-66.
- 2026-12-06 · **Demo sheet verified; Mural trained and fixed:**
  - **Demo sheet `v3`** (Mosaic 7 + Studio): A4 8/8 pixel-exact (`parity_sheets_demo_mosaic7.json`). Studio panels match to ≤1.1e-14, 0 error cells, patch edit 1.5 s (`studio_sheet_v3.json`). The deck's Studio screenshot comes from this sheet.
  - **Mural 1:** 30k steps; adherence 0.997 vs 0.34 chance, 0 broken. Local parity passes on both engines (`parity_local_mural1_sheet.json`). Pixcell fix: the large display spill now uses `+0` for HyperFormula.
  - **Mural 2:** the generator now names trees beside other subjects; fine-tuned 10k steps. Subject + forest compositions went from 0–12% to 100% (8 seeds × 6 prompts); adherence 0.996. Local parity passes. The deck uses mural2.
  - **Mural 2 on Google Sheets (probe sheet):** A4 4/4 pixel-exact (`parity_sheets_mural2_probe.json`); Studio 3/3 pass, max err 5.6e-15 (`studio_sheet_mural2_probe.json`); Chrome redraw 6.6–8.0 s warm, 20.6 s first edit (`latency_browser_mural2.json`). Deck Mural KPI filled (7 s). The mural1 sheet build was never verified (push stopped in favour of mural2). The probe sheet now holds mural2, not a sprite model.
  - **Still open for the team:**
    - learner test (`docs/11-learner-test.md`) and the human naming test (5+ viewers);
    - the deck's yellow cells;
    - recording the video.

- **2026-12-08 · Mosaic 8 in the generation bank (not in the MP3 deck or script).** `scripts/bank_add_models.py --add v4skd256mb=v4s_kd256m_best@g=0.3:t=0.8:u=v4s_u48`: 7,007 prompts × 8 seeds = 56,056 sprites, 8 distinct per prompt, 2,871 s on CPU (`artifacts/metrics/bank_summary.json`). Atlas model order gains `v4skd256mb` (M8 chip). Deployed to spritesheet-bank.vercel.app; `/mural4` checked still 404.
