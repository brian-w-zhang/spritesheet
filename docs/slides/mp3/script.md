# MP3 narration (12 slides, 4 speakers, under 5 minutes)

The working copy is the Notion page "MP3 video script (source of truth)"; this file mirrors it. Every number is on a slide and comes from `artifacts/metrics` (sources at the end). Budget: 150 words a minute. 

| Speaker | Slides | Words | Time |
|---|---|---|---|
| Brian | 1 Cover · 2 Since MP2 · 3 Generations · 4 Training | 210 | 1:24 |
| Sabrina | 5 How it draws · 6 Compiler · 7 Judging | 182 | 1:13 |
| Adrian | 8 Gallery · 9 Critiques and Studio | 139 | 0:56 |
| Mayank | 10 How we worked · 11 Use of AI · 12 Lessons | 218 | 1:27 |
| **Total** | | **~749** | **~5:00** |

## 1 · Cover (Brian)
*[0:00–0:13 · 13 s max]*
Hi, we're Team Whiplash. In MP2, we built a text-to-pixel-art model that runs entirely as Google Sheets formulas. For MP3, we made it draw clearer sprites, run much faster, and show its work.

## 2 · Since MP2 (Brian)
*[0:13–0:34 · 21 s max]*
Since MP2, we've trained four new model generations, shown here. New training methods and a faster compiler improved every front. A vision model now names our sprites more often, and more of them have clear shapes. The workbook uses 27 times fewer formulas, and the live spreadsheet runs inference in seconds.

## 3 · Generations (Brian)
*[0:34–0:55 · 21 s max]*
Our model family is called Mosaic; MP2 ended on version three. Each new generation tested one idea. Four picks a palette of four colours first, then the patches that use it. Five uses distillation, learning from a bigger teacher model. Six learns from five times more teacher drawings. And seven better understands size adjectives.

## 4 · Training (Brian)
*[0:55–1:24 · 29 s max]*
Scaling up Mosaic four improved its sprites, but the bigger model no longer fit in a spreadsheet. So it became a teacher: it drew a million training sprites, and we distilled that into a student small enough for the sheet. A million drawings beat 200 thousand; two million barely helped. For Mosaic seven, we also shrank some training sprites and captioned them tiny, small or little, and all three words now work.

## 5 · How it draws (Sabrina)
*[1:24–1:52 · 28 s max]*
So how does it draw? Each word becomes a vector, four transformer blocks mix it with everything drawn so far, and the model picks the next three-by-three patch. Compared to MP2, the model is twice as wide, and it picks a four-colour palette first, dark to light. Patches no longer have colours baked in: each pixel points to a palette colour, so the same 1,024 patches work in any colours.

## 6 · Compiler (Sabrina)
*[1:52–2:15 · 23 s max]*
Our compiler turns a trained model into spreadsheet formulas. It now writes matrix-multiply formulas that fill a whole row at once, instead of one formula per multiply-add, drastically cutting the formula count and recalculation time. On every build, we check that the sheet draws exactly the same pixels as our Python model for the same prompt and seed.

## 7 · Judging (Sabrina)
*[2:15–2:37 · 22 s max]*
To measure whether each generation improved, we built two blind benchmarks. In one, AI graders mark which of eight seeds are recognisable, without knowing the model. In the other, a vision model names each sprite without seeing the prompt. Both showed clear gains for newer generations, a more trustworthy signal than MP2's CLIP scores.


## 8 · Gallery (Adrian)
*[2:37–2:56 · 19 s max]*
Every sprite lives in our generation bank: over seven hundred thousand, from seven thousand prompts with eight seeds each, from every model variant. Looking through the bank, our latest model clearly generalizes across colours, materials and new word pairs, while four-legged animals and abstract terms remain a known gap.

*[Cut to `img/bank_zoom.mp4` (7.5 s) from "Looking through the bank": the real atlas page with all 13 models, starting on earth golem, easing into a pan through four golems that blends into the zoom-out to the whole bank. Made by `scripts/deck_mp3_bankrec.py`.]*

## 9 · Critiques and Studio (Adrian)
*[2:56–3:32 · 36 s max]*
We read every peer critique and prioritized the most common feedback: make it something people can learn from, make it faster, and show quality honestly. For learning, we built Studio: formula panels beside the sprite. Type a step and the live sheet shows where the model looked, the five patches it weighed, and how sure it was. A new prompt now draws in about ten seconds, and the bank shows every seed. We turned down a toy-sized sheet and LAMBDA formulas, and adapted people naming sprites into our AI judges.

## 10 · How we worked (Mayank)
*[3:32–4:01 · 29 s max]*
So how did we work? Like MP2, a weekly meeting picked the next idea, and Claude Code ran it in between, through one loop: train overnight, judge blind, look, then keep or drop. Take distillation. A meeting proposed letting our big model draw training data. The first student came back clearer, so we kept it. A wider student fit the sheet as Mosaic five, and a million drawings made Mosaic six.


## 11 · Use of AI (Mayank)
*[4:01–4:32 · 31 s max]*
That loop leaned on AI, with clear roles. We decided what to try; Claude Code built, trained and tested; AI judges scored blind. So every claim had to survive a check, and three didn't. Size control was marked done but never trained into the students; now tiny sprites are a third the size. CLIP preferred our MP2 model to real sprites, so we dropped it. And validation loss said the teacher overfit, yet its sprites kept improving.

## 12 · Doing more with less (Mayank)
*[4:32–5:00 · 28 s max]*
Throughout this project, we believed constraints breed creativity: working with less forced us to understand more. The teacher sets the ceiling for its students. Structure beats size. And every number has to earn our trust. In the future, SpriteSheet could be a case study for distillation scaling laws and other frontier research. Or we could grow the project itself, with animated sprites or a small video model. Thanks for watching.

## Sources
- Progress grid, generation cards, gallery (history, unseen pairs n_train = 0, wall), blind row, vision-judge example (E1 item 112 "a giant house", seed 2, raw answers in `artifacts/eval/e1/*/vlm.json`), crab story, teacher snake: `scripts/deck_mp3_figs.py` → `img/figs.json` (prompts, seeds, models).
- Naming 54 → 67%, clear 22 → 46%, per-generation bars, real sprites 66% / 42%: `e1_v3.json`, `e1_real.json` (local), `e1_v4s.json`, `e1_v4skd256_g3.json`, `e1_v4skd256m_g3.json`, `e1_v4skd256mtl_g3.json` (Qwen3-VL-8B, 187 prompts, seeds 1–4).
- Blind review 36 → 61%: `bank_blind_base3.json`; grader agreement r 0.92: `bank_blind_agreement_base3_dup.json`; 200k → 1M (+4.3 [3.1, 5.5]): `bank_blind_base_m.json`; 1M → 2M (+0.9 [−0.5, 2.2]): `bank_blind_base_m2.json`.
- Size adjectives (tiny 0.34×, small 0.30×, little 0.32×, giant 1.18× of plain area): `size_words_m7.json` (`scripts/deck_mp3_sizewords.py`).
- Formulas 493,532 → 41,626 → 17,576 → 18,097, and 12,012 slower: `formulas_mm_before_onehot.json`, `formulas_mm_onehot.json`, `latency_browser_v4skd256_mm.json`; Studio count in docs/09.
- Timings 378 s / 32.3 s / 9.7 s: `latency_browser_v4mm_vs_v3.json`, `latency_browser_v4skd256_mm.json` (`v4skd256mtl_mmult_onehot`).
- Parameter counts: `artifacts/model/*/config.json`.
- Size words before/after (tiny ÷ plain area 0.93× → 0.34×): `size_words_m7.json` and docs/09 "scale words". Folded attention 12,012 formulas, 12.1–14.5 s warm vs 9.4–9.6 s: docs/09 D-61 A/B.
- Teacher validation loss (lowest 2.456 at 12.5k, 2.635 at 50k): `artifacts/runs/v4s_b/train_log.jsonl`. First student clear +5 points: docs/09 "Distilled sheet-size student v4s_kd".
- Critiques slide, suggestions handled differently: LAMBDA unsupported in HyperFormula and LibreOffice (docs/05 function matrix); ~10 s per prompt as above. 
- Critiques slide "brick" row: MP2 model 2/8 recognisable in `bank_blind_base3` (row picked from rows with MP2 ≤ 2/8 and Mosaic 5 8/8); all 8 seeds shown. CLIP ranks MP2 above real (R@5 0.443 vs 0.396): `e1_v3.json`, `e1_real.json`.
- Gallery narration: 7,007 prompts × 8 seeds × 13 models = 728,728 sprites (bank meta.json; slide 8).
- Lessons slide: teacher 70.2% vs students 59.6 / 63.6 / 68.7 / 69.0% (E1 naming `all`: `e1_v4sb.json`, `e1_v4s.json`, `e1_v4skd_g3.json`, `e1_v4skd256_g3.json`, `e1_v4skd256m_g3.json`); dictionary 0.799 → 0.921 fg reconstruction: D-57. Citations: Busbridge et al., Distillation Scaling Laws, ICML 2025 (arXiv 2502.08606); Liu et al., Understanding Knowledge Distillation in Post-Training, 2026 (arXiv 2606.22942); Lu & Liu, Strong Teacher Not Needed? On Distillation in LLM Pretraining, NeurIPS 2026 (arXiv 2605.23857); Anthropic, Detecting and preventing distillation attacks, 2026-02-23.
- Near-copies 0.7%: `e1_v4skd256mtl_g3.json` (`neardup_share_lt5pct` 0.0074).
- Studio checks (main sprite pixel-identical, top-5 max error 1.1e-14, 3 prompts × 3 steps): `studio_sheet_v3.json`; design D-71.
- Replay: `img/replay.json` (values read back from the v3 sheet).
