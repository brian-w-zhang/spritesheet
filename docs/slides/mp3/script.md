# MP3 narration (about 5 minutes, ~720 words)

Timings are a guide. Slide numbers match `index.html`. Every number below appears on a slide and comes from `artifacts/metrics`.

**1 · SpriteSheet 2 (0:00–0:25)**
SpriteSheet is a text-to-image model that runs entirely as Google Sheets formulas: no scripts, no add-ons, no API calls. In MP2 it worked, but slowly, and its sprites were often blobs. This term we made it draw better, redraw over ten times faster, explain itself, and paint whole scenes.

**2 · What we promised (0:25–0:55)**
Our abstract set four tests. Naming and retrieval on held-out prompts: much better, but facing direction didn't improve and our judges so far are AI, so we call it partly met. Under a minute per prompt: met, at about ten seconds. Pixel-exact parity with our Python reference on every engine: met. A learner can use the guided tab: built, and the learner test is our last step.

**3 · Better sprites (0:55–1:30)**
Critics said MP2 showed the best of eight seeds. So here is no picking at all: the first ten prompts in our bank, seed one. The top row is last term's model, the bottom row is this term's. Potion, crown, cat, frog, fox: you can now tell what they are. Underneath are all eight seeds of "red frog" for both models.

**4 · Numbers (1:30–2:05)**
On 187 held-out prompts with all eight seeds, a vision-model judge named 67 percent of sprites correctly, up from 54. Clear shapes doubled, and visible eyes went from 5 to 24 percent. In a blind review of all 744 base prompts, recognisable seeds went from 36 to 61 percent. Size words now work. Facing direction does not, and we say so.

**5 · How (2:05–2:40)**
Four changes, each tested before it shipped. We split each sprite into a palette and colour-free shapes. We distilled a big teacher into a student small enough for a sheet. We gave the student a million teacher drawings; two million gave nothing more, so we stopped. Then we added size control. Guidance, our second model, turned out to add nothing, which is a cut we can make next.

**6 · Speed (2:40–3:05)**
MP2's demo took over six minutes on its first prompt change. Now the first takes 32 seconds and later ones about ten. We timed it in Chrome, then changed the compiler one block at a time: an array formula per row instead of hundreds of single-cell products. That took the workbook from 493 thousand formulas to 18 thousand.

**7 · Studio (3:05–3:35)**
The most common critique was that a newcomer needs a path through 84 tabs. Under the sprite there is now a filmstrip of the drawing, how sure the model was at each step, and an inspector: pick any patch to see the shapes it weighed, which words it listened to, and where it looked. It's still pure formulas, and it matches our reference on real Sheets.

**8 · Mural (3:35–4:05)**
Our sprites are too small to build scenes from, so we made Mural, a second model whose tokens are tiles. We drew the tiles ourselves in code and wrote a generator that makes captioned scenes, so the training data is synthetic and entirely ours. When we reviewed its scenes and found them plain, we taught the generator hills, counts and pairs of things, and the model followed: from 10 to 99 percent on our new tests. The same compiler puts it in a sheet: type "a castle by the lake at night" and about seven seconds later it paints it, pixel for pixel what our Python reference draws.

**9 · Critiques (4:05–4:25)**
We accepted most critiques: all-seed evaluation, profiling before optimising, a guided path, judges beyond CLIP, and a near-duplicate check. We rejected one: speed on other engines doesn't matter, because Google Sheets is the product.

**10 · IP (4:25–4:45)**
Our training sprites are licensed for training but can't be redistributed, so they never touch our public repo. Mural's art and data are ours alone. Our public repo is prior art against any patent, a trade we made for openness. And it still needs a licence file, which we'll fix.

**11–12 · Team, AI, next (4:45–5:00)**
An AI agent ran our experiment queue around the clock, and our reference checks caught its confident mistakes. In SE 490 we want Mural animated and bigger, a five-second redraw, and Studio turned into a real lesson.
