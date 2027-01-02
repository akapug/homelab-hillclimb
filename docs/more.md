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
what you could change, and see how often that kind helped:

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

`ID` is what `record` printed. The forecast is for the job of your last run, unless you say `--job` and `--agents`; closing the try of that job gives it its result. After some rounds `next` orders what you wrote down by how often its kind helped, and says how far off your forecasts usually are.

A forecast that did not hold asks for its cause: `python3 -m hillclimb score FORECAST --missed "the test was too small"`. `forecasts` counts how many held, by whose
hardware, the worst first. With the forecast it prints what was already tried on that card, the most alike first, and says so when the same setting stands there with its end. From five results on, `predict` refuses a range narrower than your results were and prints the one that is honest; `--sure WHY` keeps yours.

With several cards: what you closed as kept on one is carried to the others. `next --card X` lists it as `carry from ...` until a line of that card says `from=ID`: a try (`state=open`), or `state=closed` with `why=` it is there already or does not apply.

`next` names a try by what to do. When its name does not say that: `python3 -m hillclimb act ID "Put speech on the second card"`.

### Ask the card first

With a card named, `next --card KIND` opens with how far that card is from what its memory allows, which of yours is furthest behind, and where its time goes. That needs three things in the record:

- the speed of its memory (`gb_s` of the card) and the size of the file (`gb` of the run; `reads` when only a part of it is read for a word). A run with words guessed ahead (`drafts=1`) is never counted as such a share.
- one step read part by part, by your profiler or by hand. The floor of a part is what the bytes or sums in it must take; leave it out when you do not know it. What lies most over its floor stands first, with what was tried on it and why that ended.

      python3 -m hillclimb record runs card=... job="A writing step" value=17 unit=ms proof="my log" parts='[{"what": "attention", "value": 3, "floor": 1, "times": 40}]'

- programs others wrote for that chip: `record leads kind=engine what=NAME url=ADDRESS cards='["KIND"]'`. They are named until you close them.

A record holds what was tried, not what nobody thought of yet. For new ideas ask somebody who has the code of the engine: `next --card KIND --brief` gives all of the above as one text for your agent, with the question for three trials and their forecasts.

Cards that run the same code say so with one word of your choice (`family=`): what was read or tried on one is then found when you ask for the other.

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

It stands beside yours: their numbers never count as yours, and what helped on their cards is named last when you ask about yours. `export DIR` writes yours for them.
The first such record is the Atlas, and its page is the one above: `git clone --depth 1 https://github.com/akapug/homelab-atlas`, then merge the folder `hillclimb` in it.
