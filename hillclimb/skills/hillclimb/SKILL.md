---
name: hillclimb
description: Use to make something measurable better step by step with a record (speed of a local model, cost, a page), or when asked which model runs on a graphics card and how fast.
license: Apache-2.0
---

# /hillclimb

Climb with the program Homelab Hillclimb. It lies in the folder the person named; every command below runs there and begins with
`python3 -m hillclimb`. Its record is the memory of the climb: read it first, write to it last.

## A question about a card

`pick --card "RTX 4070" --memory 32` names three models, the file of each, about how fast it writes, and the range. Do not answer from memory: the list is newer
than what you learned. `run` does the first line by itself and measures it. Say the range together with the number, and say when nobody has measured it yet.

## One step of a climb

1. **Look.** `best`, `last`, `closed`. What was closed stays closed, unless the reason written beside it no longer holds.
2. **Choose one change.** `next` orders those somebody wrote down and says how often their kind helped. It has no new ideas: those are yours, from the code and the measurements. One change a step: with two you cannot say which one it was.
3. **Say it before you do it.** `predict ID --value 1.2 --low 1.05 --high 1.4 --unit x`. If every result would please you, the range is too wide. Read what it prints: what was tried on that card before, and whether this very setting stands there already.
4. **Measure twice.** Before and after on the same job, with nothing else on the card. Do the first one again at the end: if it has moved, the measurement
   moves by itself, and a gain smaller than that is none.
5. **Close it,** also when it failed: `close ID --verdict kept|closed --why "…" --before A --after B --unit tok/s --proof "…"`. The reason is what the next climber needs.
   Kept: it is the new base. Closed: put back what you changed, and look that it is back.

Then again from 1. A climb is not over because one step failed or because a number looks good. It pauses when what stops it is named: the memory speed of the card,
a program nobody has written, a decision that is the person's.

## What spoils a climb

- **A number that is easy to raise and helps nobody.** Tokens a second rise when answers get worse. Name at the start what must not get worse, and test it each time.
- **The clean test alone.** Where people or agents wait, measure their waiting too.
- **A record written afterwards.** What was expected is worth something only when it was written first; the program does not let you change it.
- **Somebody else's card.** Ask before you load a card, stop a server or fetch many gigabytes.

## Tell the person

The number before, the number now, on what, how sure, and what comes next. One line each. What did not work belongs there too.

For the speed of a model server read `/inference-optimisation` beside this one.
