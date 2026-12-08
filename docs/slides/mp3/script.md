# MP3 narration (13 slides, 4 speakers, under 5 minutes)

The working copy is the Notion page "MP3 video script (source of truth)"; this file mirrors it. Every number is on a slide and comes from `artifacts/metrics` (sources at the end). Budget: 150 words a minute. Bracketed lines are for the team to fill in.

| Speaker | Slides | Words | Time |
|---|---|---|---|
| Brian | 1 Cover · 2 Since MP2 · 3 Generations · 4 Training | 211 | 1:24 |
| Sabrina | 5 How it draws · 6 Compiler · 7 Every seed | 158 | 1:03 |
| Adrian | 8 Judging · 9 Bank · 10 Studio | 159 | 1:04 |
| Mayank | 11 Critiques · 12 How we worked · 13 Lessons, SE 490 | 166 + team line | 1:06 + ~0:10 |
| **Total** | | **~696** | **~4:38** (with the team line ≈ 4:48) |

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

## 7 · Every seed (Sabrina)
Critics asked what a typical seed looks like, so here are all eight, for every generation. Early models drift or draw blobs. From Mosaic five on, the frog, the leaf and the anvil hold their shape on every seed.

## 8 · Judging (Adrian)
Here's how we judged. First, a blind review: 744 prompts, all eight seeds, three models. The model names were hidden and shuffled into blocks A, B and C. Five AI graders counted how many sprites a stranger would recognise. After unblinding, recognisable seeds went from 36 to 61 percent. Second, a vision model that never sees the prompt picks what each sprite is from five options. It names 67 percent, up from 54.

## 9 · Bank (Adrian)
These are some favourites from Mosaic seven. Four-legged animals and abstract words are still weak. Every sprite from all thirteen models is in our online bank: seven thousand prompts, eight seeds each, searchable and zoomable.

## 10 · Studio (Adrian)
Critics said a newcomer needs a path through the tabs, so we built Studio under the sprite. Pick any step from one to sixty-four. You see the sprite so far, where the model looked, the five shapes it weighed, and how much it listened to each word. It's still pure formulas.

## 11 · Critiques (Mayank)
Eleven peer critiques shaped this term, and each suggestion became an experiment. Grading every seed, blind, showed the real gain. Profiling made the sheet fast. And critics were right that CLIP is a poor judge: it preferred our MP2 model to real sprites. We rejected one suggestion: comparing speed in Excel, because Google Sheets is the product.

## 12 · How we worked (Mayank)
Every idea went around the same loop. We set the goal and the rules. Claude Code ran experiments around the clock, AI graders judged them blind, scripts checked every number, and we looked at the pictures before keeping anything. What didn't work: confident wrong claims, like our MP2 timing, which the checks caught. **[Team: one sentence on meetings and who owned what.]**

## 13 · Lessons and SE 490 (Mayank)
Our lessons: data was the ceiling, not model size. Measure the real product, and grade every seed. Next time, we'd test with people earlier. In SE 490 we want Pixcell to compile any small model into a spreadsheet you can read cell by cell, as a way to learn how neural networks work. Thanks for watching.

## Sources
- Progress grid, generation cards, seeds, range, blind row: `scripts/deck_mp3_figs.py` → `img/figs.json` (prompts, seeds, models).
- Naming 54 → 67%, clear 22 → 46%, per-generation bars, real sprites 66% / 42%: `e1_v3.json`, `e1_real.json` (local), `e1_v4s.json`, `e1_v4skd256_g3.json`, `e1_v4skd256m_g3.json`, `e1_v4skd256mtl_g3.json` (Qwen3-VL-8B, 187 prompts, seeds 1–4).
- Blind review 36 → 61%: `bank_blind_base3.json`; grader agreement r 0.92: `bank_blind_agreement_base3_dup.json`; 200k → 1M (+4.3 [3.1, 5.5]): `bank_blind_base_m.json`; 1M → 2M (+0.9 [−0.5, 2.2]): `bank_blind_base_m2.json`.
- Size adjectives (tiny 0.34×, small 0.30×, little 0.32×, giant 1.18× of plain area): `size_words_m7.json` (`scripts/deck_mp3_sizewords.py`).
- Formulas 493,532 → 41,626 → 17,576 → 18,097, and 12,012 slower: `formulas_mm_before_onehot.json`, `formulas_mm_onehot.json`, `latency_browser_v4skd256_mm.json`; Studio count in docs/09.
- Timings 378 s / 32.3 s / 9.7 s: `latency_browser_v4mm_vs_v3.json`, `latency_browser_v4skd256_mm.json` (`v4skd256mtl_mmult_onehot`).
- Parameter counts: `artifacts/model/*/config.json`.
- Guidance adds nothing after distillation (0.687 vs 0.687): docs/09 "Peer feedback re-check". CLIP ranks MP2 above real (R@5 0.443 vs 0.396): `e1_v3.json`, `e1_real.json`.
- Near-copies 0.7%: `e1_v4skd256mtl_g3.json` (`neardup_share_lt5pct` 0.0074).
- Replay: `img/replay.json` (values read back from the v3 sheet).
