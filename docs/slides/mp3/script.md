# MP3 narration (8 slides, 4 speakers, under 5 minutes)

The working copy is the Notion page "MP3 video script (source of truth)"; this file mirrors it. Every number below is on a slide and comes from `artifacts/metrics`. The budget is 150 words a minute.

| Speaker | Slides | Words | Time |
|---|---|---|---|
| Brian | 1 SpriteSheet 2 · 2 What we promised · 3 Better sprites | 204 | 1:22 |
| Sabrina | 4 How · 5 Studio | 169 | 1:08 |
| Adrian | 6 Mural · 7 Critiques & process | 157 + team line | 1:03 + ~0:08 |
| Mayank | 8 AI, IP, next | 112 | 0:44 |
| **Total** | | **~662** | **~4:24** (at 140 wpm: 4:43) |

## 1 · SpriteSheet 2 (Brian)
Hi, we're Team Whiplash. SpriteSheet is a text-to-image model that runs entirely as Google Sheets formulas: no scripts, no add-ons, no API calls. At MP2 it worked, but a prompt took minutes, and many sprites were blobs. This term we made it draw much better, redraw over ten times faster, explain its own working, and paint whole scenes.

## 2 · What we promised (Brian)
Our abstract set four tests. Better naming than MP2 on held-out prompts: partly met. Naming went up a lot, but facing direction didn't, and our judges so far are AI. Under a minute per prompt in Google Sheets: met, at about ten seconds. Pixel-exact parity with our Python reference: met. And a guided tab a newcomer can follow: built, with the learner test still to run.

## 3 · Better sprites (Brian)
Critics said MP2 showed the best of eight seeds. So here is no picking at all: the first ten prompts in our bank, seed one, last term's model on top and this term's below. On 187 held-out prompts with all eight seeds, a vision-model judge named 67 percent correctly, up from 54. Clear shapes doubled. In a blind review of all 744 bank prompts, recognisable seeds went from 36 to 61 percent. Facing direction got worse, and we say so.

## 4 · How (Sabrina)
Four model changes, each tested before it shipped. First, the model picks a palette, then colour-free shapes, so colour is decided once. Second, a big teacher model trains a student small enough for a sheet. Third, the student learns from a million teacher drawings; two million gave nothing more, so we stopped. Fourth, size words, from resized sprites. Then speed: we profiled in Chrome before changing anything. One array formula per row replaced hundreds of single-cell products, from 493 thousand formulas to 18 thousand. The first prompt change dropped from 378 seconds to 32, and later ones take under ten.

## 5 · Studio (Sabrina)
The most common critique was that a newcomer needs a path through 84 tabs. So under the sprite there is now a filmstrip of the drawing, how sure the model was at each step, and an inspector: pick any patch to see the shapes it weighed, which words it listened to, and where it looked. It is still pure formulas, and on real Google Sheets it matches our reference.

## 6 · Mural (Adrian)
Our sprites are too small to build scenes from, so we made Mural, a second model on the same compiler, whose tokens are tiles. We drew the tiles in code and wrote a generator that makes captioned scenes, so all its data is ours. When a review found the scenes plain, we taught the generator hills, counts and pairs of things, and our new tests went from 10 to 99 percent. Type a prompt into the sheet and about seven seconds later it paints the scene, pixel for pixel what Python draws.

## 7 · Critiques & process (Adrian)
Eleven peer critiques shaped this term. We accepted most: all-seed evaluation, profiling before optimising, a guided path, judges beyond CLIP, and a check for copied training images. We rejected one: speed on other spreadsheet engines doesn't matter, because Google Sheets is the product. **[Team: one sentence on meetings and who owned what.]** Every idea went through the same loop: propose, train, evaluate on fixed prompts and all seeds, look at the pictures, then decide.

## 8 · AI, IP, next (Mayank)
AI ran our experiment queue around the clock, from training to judging to uploading sheets, and AI graders made blind all-seed reviews affordable. What didn't work: confident wrong claims, like a speedup it misreported, which our checks caught. So we trust checks, not prose. Our training sprites are licensed for training only, so they never enter our public repo, and Mural's art is our own. Two lessons: data, not model size, was our ceiling, and fewer formulas isn't automatically faster, so time the real product. In SE 490, the next Mural learns its tiles from public-domain art and a teacher model, and we'll place our sprites into its scenes. Thanks for watching.
