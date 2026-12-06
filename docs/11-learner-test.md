# Learner test (MP3 abstract, criterion 4)

**Goal:** check that a student new to the project can use the Tour tab and the Studio panels to explain how changing one prompt word changes the sprite. This plan follows jkok's MP2 critique (fixed seed, one changed word, find the word lookup, trace one patch) and o23zhang's (people who don't know ML, about 10 minutes).

**Status: NOT RUN.** The team runs it before Dec 8. Results go in `artifacts/metrics/learner_test.json`, written with the template at the bottom. The deck quotes only that file.

## Setup (per person, about 15 min)
- **Participants:** 3 classmates who have not worked on SpriteSheet. At least 2 should not have taken an ML course.
- **Sheet:** a fresh copy of the demo sheet (File → Make a copy), so one person's edits don't reach the next. Open it on the Prompt tab and let it settle (about 30 s the first time).
- **Seed:** keep the default seed. Don't touch anything else.
- **Roles:** one teammate gives the instructions and keeps time. A second writes down the participant's words verbatim. Don't help unless the participant is stuck for 2 minutes. If you do help, record it as a hint.

## Script
Read each task aloud. Don't use the words "attention", "token" or "embedding" before the participant does.

| # | Task (say this) | Pass if they… |
|---|---|---|
| 1 | "Type `a blue potion` in the prompt cell and wait for the picture." | get a sprite without help |
| 2 | "Change one word so it says `a golden potion`. What changed, and what stayed the same?" | name the colour change and that the shape mostly stayed |
| 3 | "Open the Tour tab. Find the row that shows how the words became numbers. Which tab does it point to?" | reach the word-lookup stage (Tokens / Inputs) |
| 4 | "Back on Prompt, scroll down to the filmstrip. In what order does the sprite get drawn?" | say left-to-right, top-to-bottom, a patch at a time |
| 5 | "Type `28` into the yellow patch cell. Which word did that patch listen to most?" | read the word bars and name the word (expect "potion" or the colour) |
| 6 | "Now try your own pair: change one word of any prompt and use the panels to explain one difference you see." | give a causal explanation that points at a panel (word bars, candidates, heat map or filmstrip) |
| 7 | "In one sentence: how does this spreadsheet turn words into a picture?" | mention words → numbers → choosing pieces one after another → pixels (any wording) |

Afterwards, ask: "Where did you first get confused?" and "What would you remove or add?"

## Scoring
- Each task scores **pass**, **pass with hint**, or **fail**. Record the time in seconds for tasks 1, 2 and 6.
- Criterion 4 is **met** if all 3 participants pass tasks 2, 5 and 6 (hints allowed) and at least 2 pass task 7 without a hint. Report it **as measured**, even if it isn't met.
- The first point of confusion is the change for SE 490. List it in the deck as found, not fixed.

## Result template (`artifacts/metrics/learner_test.json`)
```json
{
  "date": "2026-12-0X",
  "sheet": "demo copy, Mosaic 7 + Studio",
  "participants": [
    {"id": "P1", "ml_course": false,
     "tasks": {"1": "pass", "2": "pass", "3": "hint", "4": "pass", "5": "pass", "6": "pass", "7": "pass"},
     "seconds": {"1": 0, "2": 0, "6": 0},
     "first_confusion": "",
     "quote": ""}
  ],
  "criterion_met": null,
  "notes": "verbatim notes, no names"
}
```
Record no names or student IDs, only P1–P3.
