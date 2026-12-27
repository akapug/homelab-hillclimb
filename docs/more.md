# More about Homelab Hillclimb

What the first page leaves out. Every line runs in the folder of the program.

## The words

You keep a **record**: a folder with one plain file for each kind of thing. A **card** is a machine or a part of one. A **run** is one
number you measured on it. A **change** (a try; its file is `levers.jsonl`) is one thing you do that may make it better: open until you settle it, then kept or closed, with the reason.

## What you measured

`pick --card "RTX 4090" --memory 64` answers the same for a card you do not have. The start prints the name for `--file`; for anything
else you measure leave it out, and say how large the file is, so that the run corrects the next answer too (`--reads 3.1`: the GB of it read for
one word, for a mixture of experts):

    python3 -m hillclimb add 41.5 tok/s --job "one chat" --model "My model" --gb 8.5 --proof "my log of today"

Several chats at once: `--chats 13`, and the number is what all of them got together. With drafts (speculative decoding): `--drafts`.
It says each time what the run corrects, or why nothing and what is missing.

That writes the run and makes the page new. Several cards: `--card "RTX 3090"` says which one the run was on, and brings it into the record. It asks nothing; `--watts`, `--held` and `--ended` are there for who wants to know what a card holds. What you leave out next time (`--job`, the unit) is as in your last run. Then write down
what you could change, and ask what to try first:

    python3 -m hillclimb record changes what="Bigger batches" goal=speed means=engine
    python3 -m hillclimb next
    python3 -m hillclimb page

- **job** is the kind of work in your own words. Runs of the same job are compared, others never.
- **proof** is where the number can be checked: a file, an address, a line of your notes.
- **slowest**, when many share a card, is what the slowest of them got. Ask for a floor in `atlas.json` (`"floor": {"value": 20, "unit": "tok/s"}`)
  and a run under it is never called the best; one that does not say it is marked.
- **goal** is what should get better, **means** is where the change is made. A word that is not in the list is refused, with the list.

## Once round

Say what you expect before you run, then close the try with what came out. The forecast cannot be changed afterwards.

    python3 -m hillclimb predict ID --value 1.2 --low 1.1 --high 1.3 --unit x
    python3 -m hillclimb close ID --verdict kept --why "read more at once" --proof "my log" --job "one chat" --before 41.5 --after 50 --unit tok/s

`ID` is what `record` printed. The forecast is for the job of your last run, unless you say `--job` and `--agents`; closing the try of that job gives it its result. After some rounds `next` puts first what most often helped, and says how far off your forecasts usually are.

A forecast that did not hold asks for its cause: `python3 -m hillclimb score FORECAST --missed "the test was too small"`. `forecasts` counts how many held, by whose
hardware, the worst first. From five results on, `predict` refuses a range narrower than your results were and prints the one that is honest; `--sure WHY` keeps yours.

`next` names a try by what to do. When its name does not say that: `python3 -m hillclimb act ID "Put speech on the second card"`.

## Recipes

A **recipe** is one way to run a model. Write down what it came from, how it stands and why, and nobody walks the same path twice.

    python3 -m hillclimb record models name="My model"
    python3 -m hillclimb record recipes id=my-record/first model="My model" what="All on the card, 4 bits" state=open
    python3 -m hillclimb record recipes model="My model" what="Half in memory" parents='["my-record/first"]' state=dead why="too slow"
    python3 -m hillclimb models "My model"

## What fits

Before you buy a card or fetch a file: which file, how fast, for how many, and how sure.

    python3 -m hillclimb fits --card "RTX 4090" --memory 64 --file 13.4
    python3 -m hillclimb record files id=my-record/four model=my-record/m-my-model name="4 bits" gb=13.4
    python3 -m hillclimb record runs job="one chat" value=41.5 unit=tok/s file=my-record/four proof="my log"
    python3 -m hillclimb fits --card "RTX 4090" --model "My model"

With nothing measured it says what the makers' numbers allow, and for a file on the card about how fast, with a range. Each run you record with its `file`, on a card with `gb` and `gb_s` (its size and
the speed of its memory), makes the next answer better: the speed is then worked out from the nearest run, with how far off that usually is. A file whose
parts are not all read for every word says so: `always`, `picked`, `share`, `table`, in GB. A computer is a line of `boxes` with `gb` and `gb_s`.

`--agents 10` says what ten chats get, where fewer and more were measured; `--context 65536` gives each a longer memory; `--card "RTX 3090, GTX 1080 Ti"`
lays one file over both. `pick` takes the first two as well.

Calculators and gates of your own belong in `atlas.json`, each named where a climber needs it (`at`: try, fits, card or forecasts):
`"tools": [{"at": "try", "does": "Before a launch", "line": "./check.sh RECIPE"}]`. They stay with you: `export` leaves them out.

## Any other climb

A sales page, a kitchen, a text: `python3 -m hillclimb init our-page` begins a record that asks for no card. Goals and kinds of change are your own words
there, and `--when "week 50"` stays as you say it.

## Learn from another record

    python3 -m hillclimb merge THEIR-EXPORT

It stands beside yours: their numbers never count as yours, and what worked on their cards appears as ideas for your own. `export DIR` writes yours for them.
The first such record is the Atlas, and its page is the one above: `git clone --depth 1 https://github.com/akapug/homelab-atlas`, then merge the folder `hillclimb` in it.
