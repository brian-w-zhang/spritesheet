# MP3 narration (13 slides, 4 speakers, under 5 minutes)

The working copy is the Notion page "MP3 video script (source of truth)"; this file mirrors it. Every number is on a slide and comes from `artifacts/metrics` (sources at the end). Budget: 150 words a minute. Bracketed lines are for the team to fill in.

| Speaker | Slides | Words | Time |
|---|---|---|---|
| Brian | 1 Cover · 2 Since MP2 · 3 Generations · 4 Training | 213 | 1:25 |
| Sabrina | 5 How it draws · 6 Compiler · 7 Judging | 182 | 1:13 |
| Adrian | 8 Gallery · 9 Studio · 10 Critiques | 164 | 1:06 |
| Mayank | 11 How we worked · 12 Use of AI · 13 Lessons | 166 + team line | 1:06 + ~0:08 |
| **Total** | | **~725** | **~4:50** (with the team line ≈ 4:58) |

## 1 · Cover (Brian)
Hi, we're Team Whiplash. SpriteSheet turns a text prompt into pixel art, and every step of the model is a Google Sheets formula. Every sprite behind me was drawn by this term's model.

## 2 · Since MP2 (Brian)
Each column is one prompt at one seed, drawn by every version of our model: last term on top, today's sheet at the bottom. A vision model now names 67 percent of our sprites, about as many as real training sprites, and twice as many have clean shapes. The workbook went from half a million formulas to eighteen thousand, and the first redraw from six minutes to thirty seconds.

## 3 · Generations (Brian)
That took four new generations, each testing one idea. Mosaic four picks colours first, then colour-free shapes. Five used distillation from a bigger teacher, six scaled up the teacher drawings five times, and seven learned size adjectives. The judge's scores climb, then level off.

## 4 · Training (Brian)
The dataset is the same as MP2. Our best model was too big for a sheet, so it became a teacher: it drew a million sprites, and a smaller student learned from them. That's knowledge distillation. A million drawings beat 200 thousand; two million didn't help. For Mosaic seven we shrank some training sprites and captioned them tiny, small or little, and all three words now work.

## 5 · How it draws (Sabrina)
The drawing loop is the same as MP2. Each word becomes a vector, four transformer blocks mix it with everything drawn so far, and the model adds seeded noise and takes the best option. What changed is in blue: the model is twice as wide, and it picks four colours before sixty-four shapes.

## 6 · Compiler (Sabrina)
Our compiler, Pixcell, turns the model into formulas. After profiling the real sheet in Chrome, we write one formula per row instead of one per multiply-add. One trap: array formulas can be silently wrong in Sheets, so every build is read back and checked pixel for pixel. We also corrected our MP2 timing: in the browser, the first redraw took six minutes, not two to three.

## 7 · Judging (Sabrina)
Critics said best-of-eight hides typical quality, so we built two blind tests. Graders see all eight seeds with model names hidden: for "globe", MP2's model got zero of eight, Mosaic five got eight. Across 744 prompts, recognisable seeds went from 36 to 61 percent. And a vision model sees only the picture and picks from five words: it called MP2's octopus a spider.


## 8 · Gallery (Adrian)
We trained thirteen model variants: the seven generations, plus a bigger teacher, smaller students and more data. Here's the history, one prompt per column. On the right, Mosaic seven on word pairs it never saw together, like a glass demon or a burning mushroom, and every seed, none picked. All seven thousand prompts are in our online bank. Four-legged animals are still weak.

## 9 · Studio (Adrian)
Critics said a newcomer needs a path through the tabs, so we built Studio beside the sprite. Tick a box on the track to pick a step. You see the sprite so far, green where the model looked, the five shapes it weighed, and how much it listened to each word. Still pure formulas.

## 10 · Critiques (Adrian)
Three critiques changed the project. Studio was the biggest: at step fifty, green shows the patches the model is looking at. The sheet was too slow, so we profiled it and cut the first redraw to thirty-two seconds. And when we tested guidance, it added nothing after distillation, so a build can drop a third of its tabs.

## 11 · How we worked (Mayank)
Same set-up as MP2, plus parallel agents and AI judges. Here's one idea, start to finish. Our big model drew the best foxes but was too big for a sheet, so it drew training data for a small student. The first student got clearer; a wider one fit the sheet as Mosaic five, and more drawings made Mosaic six. **[Team: one sentence on who owned what.]**


## 12 · Use of AI (Mayank)
We decided, Claude Code built and ran, and AI judges scored blind. The checks caught three claims. Size control was "done", but never trained into the students; now tiny is a third the size. CLIP liked our MP2 model more than real sprites, so we dropped it. And loss said the teacher overfit, but it drew our best snakes.

## 13 · Lessons and where it could go (Mayank)
We learned to grade what people see, measure the real product, and that a good teacher beats a bigger student. Next time, we'd ask people sooner. Where it could go: Pixcell could compile any small model into a sheet you learn from, cell by cell. Thanks for watching.

## Sources
- Progress grid, generation cards, gallery (history, unseen pairs n_train = 0, wall), blind row, vision-judge example (E1 item 28, seed 2, raw answers in `artifacts/eval/e1/*/vlm.json`), fox story, teacher snake: `scripts/deck_mp3_figs.py` → `img/figs.json` (prompts, seeds, models).
- Naming 54 → 67%, clear 22 → 46%, per-generation bars, real sprites 66% / 42%: `e1_v3.json`, `e1_real.json` (local), `e1_v4s.json`, `e1_v4skd256_g3.json`, `e1_v4skd256m_g3.json`, `e1_v4skd256mtl_g3.json` (Qwen3-VL-8B, 187 prompts, seeds 1–4).
- Blind review 36 → 61%: `bank_blind_base3.json`; grader agreement r 0.92: `bank_blind_agreement_base3_dup.json`; 200k → 1M (+4.3 [3.1, 5.5]): `bank_blind_base_m.json`; 1M → 2M (+0.9 [−0.5, 2.2]): `bank_blind_base_m2.json`.
- Size adjectives (tiny 0.34×, small 0.30×, little 0.32×, giant 1.18× of plain area): `size_words_m7.json` (`scripts/deck_mp3_sizewords.py`).
- Formulas 493,532 → 41,626 → 17,576 → 18,097, and 12,012 slower: `formulas_mm_before_onehot.json`, `formulas_mm_onehot.json`, `latency_browser_v4skd256_mm.json`; Studio count in docs/09.
- Timings 378 s / 32.3 s / 9.7 s: `latency_browser_v4mm_vs_v3.json`, `latency_browser_v4skd256_mm.json` (`v4skd256mtl_mmult_onehot`).
- Parameter counts: `artifacts/model/*/config.json`.
- Size words before/after (tiny ÷ plain area 0.93× → 0.34×): `size_words_m7.json` and docs/09 "scale words". Folded attention 12,012 formulas, 12.1–14.5 s warm vs 9.4–9.6 s: docs/09 D-61 A/B.
- Teacher validation loss (lowest 2.456 at 12.5k, 2.635 at 50k): `artifacts/runs/v4s_b/train_log.jsonl`. First student clear +5 points: docs/09 "Distilled sheet-size student v4s_kd".
- Guidance adds nothing after distillation (0.687 vs 0.687): docs/09 "Peer feedback re-check". CLIP ranks MP2 above real (R@5 0.443 vs 0.396): `e1_v3.json`, `e1_real.json`.
- Near-copies 0.7%: `e1_v4skd256mtl_g3.json` (`neardup_share_lt5pct` 0.0074).
- Studio checks (main sprite pixel-identical, top-5 max error 1.1e-14, 3 prompts × 3 steps): `studio_sheet_v3.json`; design D-71.
- Replay: `img/replay.json` (values read back from the v3 sheet).
