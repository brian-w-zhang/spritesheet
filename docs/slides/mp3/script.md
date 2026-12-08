# MP3 narration (14 slides, 4 speakers, under 5 minutes)

The working copy is the Notion page "MP3 video script (source of truth)"; this file mirrors it. Every number is on a slide and comes from `artifacts/metrics` (sources at the end). Budget: 150 words a minute. Bracketed lines are for the team to fill in.

| Speaker | Slides | Words | Time |
|---|---|---|---|
| Brian | 1 Cover · 2 Since MP2 · 3 Generations · 4 Training | 213 | 1:25 |
| Sabrina | 5 How it draws · 6 Compiler · 7 Every seed | 158 | 1:03 |
| Adrian | 8 Judging · 9 Bank · 10 Studio | 160 | 1:04 |
| Mayank | 11 Critiques · 12 How we worked · 13 Use of AI · 14 Lessons, SE 490 | 200 + team line | 1:20 + ~0:08 |
| **Total** | | **~731** | **~4:52** (with the team line ≈ 5:00, so read briskly or trim) |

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
Here's Mosaic seven on twenty-four prompts, four seeds each, none picked. Everything else is in our online bank: seven thousand prompts, eight seeds, thirteen models, searchable and zoomable. Four-legged animals and abstract words are still weak.

## 10 · Studio (Adrian)
Critics said a newcomer needs a path through the tabs, so we built Studio under the sprite. Pick any step from one to sixty-four. You see the sprite so far, where the model looked, the five shapes it weighed, and how much it listened to each word. It's still pure formulas.

## 11 · Critiques (Mayank)
Four critiques shaped this term. Best-of-eight hid typical quality, so we graded every seed blind: 36 to 61 percent. The sheet was slow, so we profiled it: the first redraw went from 378 seconds to 32. Newcomers needed a path through the tabs, so we built Studio. And guidance turned out to add nothing after distillation.


## 12 · How we worked (Mayank)
We met weekly to look at sprites and pick the next idea; in between, Claude Code ran experiments around the clock. Every idea went around this loop. For Mosaic six, more teacher drawings won the blind review, so we tried two million, which didn't help, and dropped it. **[Team: one sentence on who owned what.]**


## 13 · Use of AI (Mayank)
We made the decisions; AI did the execution, and this term AI also judged our work. Checks caught its confident mistakes. One example: size control was reported done but never measured. When we checked, "tiny" changed nothing. After retraining, tiny sprites are a third the size.

## 14 · Lessons and SE 490 (Mayank)
Most of the gain came from better tokens and the teacher. Our lessons: grade every seed, measure the real product, and fewer formulas isn't always faster. In SE 490 we want Pixcell to compile any small model into a sheet you can learn from, cell by cell. Thanks for watching.


## Sources
- Progress grid, generation cards, seeds, range, blind row: `scripts/deck_mp3_figs.py` → `img/figs.json` (prompts, seeds, models).
- Naming 54 → 67%, clear 22 → 46%, per-generation bars, real sprites 66% / 42%: `e1_v3.json`, `e1_real.json` (local), `e1_v4s.json`, `e1_v4skd256_g3.json`, `e1_v4skd256m_g3.json`, `e1_v4skd256mtl_g3.json` (Qwen3-VL-8B, 187 prompts, seeds 1–4).
- Blind review 36 → 61%: `bank_blind_base3.json`; grader agreement r 0.92: `bank_blind_agreement_base3_dup.json`; 200k → 1M (+4.3 [3.1, 5.5]): `bank_blind_base_m.json`; 1M → 2M (+0.9 [−0.5, 2.2]): `bank_blind_base_m2.json`.
- Size adjectives (tiny 0.34×, small 0.30×, little 0.32×, giant 1.18× of plain area): `size_words_m7.json` (`scripts/deck_mp3_sizewords.py`).
- Formulas 493,532 → 41,626 → 17,576 → 18,097, and 12,012 slower: `formulas_mm_before_onehot.json`, `formulas_mm_onehot.json`, `latency_browser_v4skd256_mm.json`; Studio count in docs/09.
- Timings 378 s / 32.3 s / 9.7 s: `latency_browser_v4mm_vs_v3.json`, `latency_browser_v4skd256_mm.json` (`v4skd256mtl_mmult_onehot`).
- Parameter counts: `artifacts/model/*/config.json`.
- Size words before/after (tiny ÷ plain area 0.93× → 0.34×): `size_words_m7.json` and docs/09 "scale words". Folded attention 12,012 formulas, 12.1–14.5 s warm vs 9.4–9.6 s: docs/09 D-61 A/B.
- Guidance adds nothing after distillation (0.687 vs 0.687): docs/09 "Peer feedback re-check". CLIP ranks MP2 above real (R@5 0.443 vs 0.396): `e1_v3.json`, `e1_real.json`.
- Near-copies 0.7%: `e1_v4skd256mtl_g3.json` (`neardup_share_lt5pct` 0.0074).
- Replay: `img/replay.json` (values read back from the v3 sheet).
