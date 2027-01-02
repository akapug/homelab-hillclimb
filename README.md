# Homelab Hillclimb

Which AI model runs on your computer, how fast, and what was tried to make it faster.

<img src="picture.png" width="360" alt="The page for an RTX 4070: three models, each with its speed, the range it should fall in, and the line that starts it">

**Why open it.** You have a graphics card, or none, and want to know what is worth 20 GB of fetching. It answers at once: three models, about how fast each writes here, how sure that is, and one line that starts it.

**How it is used.** On the page, choose your card: https://akapug.github.io/homelab-atlas/hillclimb.html. Or on your computer, where it finds the card itself and then plays what it said:

    git clone https://github.com/akapug/homelab-hillclimb hillclimb && cd hillclimb && python3 -m hillclimb start

It is Python 3 alone, nothing to install. It names three models, each with its line, and says which is the smallest to fetch. That line does the rest, for example:

    python3 -m hillclimb run gemma-4-e4b-ud-q4-k-xl

That fetches the model and, once, llama.cpp, the program that runs it, starts it, asks it two questions, shows both answers, says how fast it wrote (tok/s: tokens a second, a token being a short word or a piece of one), and stops it. Stopped half way, it goes on where it was (on an Arc card it takes the quicker SYCL build of llama.cpp and says what that needs, or goes on with Vulkan); `--stay` keeps
it open for a chat in your browser. It ends with the line that keeps your number, one like the first of these; give it, and see what is still open:

    python3 -m hillclimb add 41.5 tok/s --job "one chat" --file gemma-4-e4b-ud-q4-k-xl --proof "the log of the run"
    python3 -m hillclimb next

**What comes next.** Your own number corrects the next answer (`pick`). Your record keeps what you tried and why it was kept or dropped; `next` lists what you wrote down and have not tried, with how often that kind helped. Its page is `my-record/hillclimb.html`.

**What it is.** A memory and a forecaster. It does not invent: we asked it about ten of our own gains, each as of the evening before, and it named none of them. The new idea is yours, or your agent's.

**What it leaves out.** It does not judge how good the answers of a model are. It is right more often where a card does the work alone than where the processor helps, and says how often. It was played on Linux. On a Mac it loads the model; **its graphics part there we have never seen at work**, so what it says of a Mac's speed is a forecast. It was **never tried on Windows**
(there the first word is `python`). Only `run` uses the network, for llama.cpp and the model; nothing of yours is sent anywhere.

Everything else, from several chats at once to another card or somebody else's record: [docs/more.md](docs/more.md).

## With an agent

Your agent can climb with you. `hillclimb/skills` holds two skills for it: how to climb, and what holds for a model server.
`python3 -m hillclimb skills` puts them where Claude Code, Codex or Gemini finds them, and writes over nothing that is there.
The second is made from the work of others, under its own LICENSE.

## Several agents, or several computers

Two that measure on one card at the same time spoil both numbers, and two that edit one file lose a change. Hillclimb does not guard against that;
**Fleet** does, a free program beside this one: https://github.com/akapug/fleet

    curl -fsSL https://github.com/akapug/fleet/releases/latest/download/install | sh

On one computer only, the one your agents work on: it reaches the others by itself, over SSH
([how](https://github.com/akapug/fleet/blob/main/docs/more-machines.md)). Its README leads through the start. Then `fab book HOST --hours 1 --purpose "cards=CARD my run"` keeps a card for one of you, `fab work claim NAME` gives each a folder
and a branch of its own, and `fleet land enter` puts a change in when its tests are green. For one agent on one computer Hillclimb needs none of it.

## Give something back

A speed that missed its range is worth most: open an issue with your card and what `run` printed at its end. A change to the program comes as a pull request. This repository is
written out from the one we work in, so a change taken in appears here with the next copy, under your name in its message.

## Licence

Apache License 2.0 (`LICENSE`). What came from elsewhere, and under which terms, stands in `NOTICE`. What you measure is yours.

`python3 -m unittest hillclimb.tests` checks the program itself. `python3 -m hillclimb --help` lists the rest. `check` goes red when the page is not what the record says.
