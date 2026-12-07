# MP3 narration (13 slides, 4 speakers, under 5 minutes)

The working copy is the Notion page "MP3 video script (source of truth)"; this file mirrors it. Every number is on a slide and comes from `artifacts/metrics` (sources at the end). Budget: 150 words a minute.

| Speaker | Slides | Words | Time |
|---|---|---|---|
| Brian | 1 Cover · 2 Since MP2 · 3 Generations · 4 What changed | 201 | 1:20 |
| Sabrina | 5 How it draws · 6 Seeds · 7 Size · 8 Speed | 192 | 1:17 |
| Adrian | 9 Studio · 10 Judging · 11 Bank | 131 | 0:52 |
| Mayank | 12 Critiques · 13 AI, IP, next | 138 + team lines | 0:55 + ~0:15 |
| **Total** | | **~662** | **~4:25** (+ team lines ≈ 4:40) |

## 1 · Cover (Brian)
Hi, we're Team Whiplash. SpriteSheet turns a text prompt into pixel art, and every step of the model is a Google Sheets formula. No scripts, no add-ons, no API calls. Every sprite behind me was drawn by this term's model.

## 2 · Since MP2 (Brian)
Here's the same set of prompts and seeds, last term on top, this term below. A vision model that never sees the prompt now names 67 percent of our sprites, up from 54, and twice as many have clean shapes. The workbook went from almost half a million formulas to eighteen thousand, and a prompt change redraws in about ten seconds instead of six minutes.

## 3 · Generations (Brian)
That took four new generations of our model, Mosaic. Every row here uses the same prompts and seed, nothing picked. Mosaic one and two were blobs; three was our MP2 demo. On the right, the judge's scores climb with each generation, then level off.

## 4 · What changed (Brian)
Each generation tested one idea. Mosaic four picks a palette first, then colour-free shapes. Mosaic five is a small student trained on drawings from a big teacher model that's too slow for a sheet. Mosaic six used five times more teacher drawings; doubling again gave nothing. And Mosaic seven learned size words.

## 5 · How it draws (Sabrina)
Here's what happens when you type "a red potion". Each word becomes a vector from a CLIP word table. Four transformer blocks mix the words with everything drawn so far. The model scores its options, adds seeded noise, and takes the best: first eight colours, then sixty-four three-by-three shapes, each pick fed back in. Every one of those steps is an ordinary formula, and on every build we check the sheet matches Python pixel for pixel.

## 6 · Seeds (Sabrina)
Critics asked what a typical seed looks like, so here are all eight for every generation. Early models drift into blobs. From Mosaic five on, the potion and the crab hold their shape on every seed.

## 7 · Size (Sabrina)
At MP2, "tiny" did nothing. We made size examples by shrinking training sprites, and now "tiny" means tiny: giant-to-tiny area went from 1.3 to 4.1 times. "Giant" still looks plain, because a normal sprite already fills the frame.

## 8 · Speed (Sabrina)
For speed, we profiled the real sheet in Chrome before changing anything. Hundreds of thousands of single-cell sums became one matrix formula per block. And one lesson: our smallest build, twelve thousand formulas, was actually slower, so we kept the faster one.

## 9 · Studio (Adrian)
Critics said a newcomer needs a path through 84 tabs, so we built Studio, right under the sprite. Pick any step from one to sixty-four and watch the sprite build up, see the shapes the model weighed, which words it listened to, and where it looked. It's still pure formulas.

## 10 · Judging (Adrian)
We also stopped showing best-of-eight. In a blind review, 17,856 sprites were shuffled so no reviewer knew which model drew what, and five AI reviewers asked one question: would a stranger name it? Recognisable seeds went from 36 to 61 percent. Both judges are AI; a human naming test is next.

## 11 · Bank (Adrian)
Every sprite all thirteen of our models drew is in one zoomable atlas: seven thousand prompts, eight seeds each. You can search any prompt and compare models side by side.

## 12 · Critiques (Mayank)
Eleven peer critiques shaped this term. We accepted five: all-seed evaluation, speed, a guided path, better judges, and a check that we don't copy training sprites. We rejected one: speed on other spreadsheet apps doesn't matter, because Google Sheets is the product. Every idea went through the same loop: train, judge on fixed prompts, look at the pictures, then decide. **[Team: one sentence on meetings and who owned what.]**

## 13 · AI, IP, next (Mayank)
A coding agent ran our experiments around the clock, and AI graders made blind reviews affordable. What didn't work: confident wrong claims, like a misreported speedup, which our checks caught. **[Team: our own AI experience.]** Our training sprites are licensed for training only, so they never enter our public repo. Our lessons: data, not model size, was the ceiling, and fewer formulas isn't automatically faster. In SE 490 we go bigger, with Mural painting whole scenes on the same compiler. Thanks for watching.

## Sources
- Naming 54 → 67%, clear shapes 22 → 46%, per-generation chart: `e1_v3.json`, `e1_v4s.json`, `e1_v4skd256_g3.json`, `e1_v4skd256m_g3.json`, `e1_v4skd256mtl_g3.json` (VLM judge, 187 prompts × 8 seeds).
- Blind review 36 → 61%: `bank_blind_base3.json` (MP2 Mosaic 3 vs Mosaic 5, 744 prompts × 8 seeds × 3 models); Mosaic 5 → 6: `bank_blind_base_m.json` (58 → 62%); 1M vs 2M: `bank_blind_base_m2.json`.
- Formulas 493,532 → 18,097 and timings 378 s / 32.3 s / ~10 s, 12,012-formula build: `latency_browser_v4mm_vs_v3.json`, `latency_browser_v4skd256_mm.json`, docs/09 (Studio cost entry).
- Size 1.3× → 4.1×: `e1_v3.json`, `e1_v4skd256mtl_g3.json` (`size_giant_over_tiny_area`).
- Near-copies 0.7%: `e1_v4skd256mtl_g3.json` (`neardup_share_lt5pct` 0.0074).
- Replay video: `docs/slides/mp3/img/replay.json` (values read back from the v3 sheet).
