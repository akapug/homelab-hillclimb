"""python3 -m hillclimb [--atlas DIR] COMMAND. The atlas is the folder given, else the nearest one above here."""
import argparse
import glob
import json
import math
import os
import pathlib
import platform
import re
import shlex
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
import webbrowser
from xml.etree import ElementTree

from . import agents, asked, climbs, engine, first, fits, look, page, play, record

ABOUT = """Homelab Hillclimb. The loop: record what you measured, predict before you run, see what is still open, close with the reason. It remembers and forecasts; it does not invent.

  start [DIR] [--card NAME]        begin here: makes your record if there is none, asks for the card, opens the page
  add VALUE [UNIT] --job J --proof TEXT        one run you measured, and the page is new; --chats N --slowest S --model M --card C
                                   what you leave out is as in your last run. On a power limit: --watts W --drawn W --held MINUTES --ended "heat 92"
  held [--card C]                  which card held how many watts for how long, how it ended, and what it did there
  pick [--card C] [--memory GB] [--context TOKENS] [--agents N]
                                   the three models to begin with on a card, the file, about how fast, and the line that starts it; your runs correct it
  run [FILE|MODEL] [--stay]        does the first line of pick, or the one named, from nothing to a number: fetches llama.cpp and the model, starts it, asks it two
                                   questions and says how fast it wrote. Stopped half way it goes on where it was. --with "WORDS" adds to its line,
                                   --vulkan leaves out the SYCL build on an Arc card
  best | next | last | closed      the four questions; --card KIND --goal GOAL narrow them, --json for programs
  next --card KIND --brief         one text for an agent that has the engine's code: what is known of the card, and the question for three trials
  fits --card C --model M          before you buy or fetch: which file, how fast, for how many, how sure. C: a card of your record, one that shops
                                   know ("RTX 4090"), GBxGB/s (24x1008) or none, or two of them, "RTX 3090, GTX 1080 Ti"; --memory GB, --cards 2, --boxes 2.
                                   --agents 10: what ten chats get. --context 65536: longer ones. No such model: --file GB
                                   without a model: every file with an exam on this card, quality beside speed
                                   without a card: every card for this model, its speed, its price and dollars for a token a second
  wanted [--card C]                models of others worth a try: how fast ours would run them, and what stops them
  pairs                            what was set side by side, and how many times better it was
  tried [--goal G] [--card C]      each kind of change on each card: kept of settled, and the pairs nobody tried
  models [NAME]                    the recipes of each model; with a name each one under the one it came from
  like WORDS [--card C]            what was tried like this, and how it ended
  show ID                          one record whole, with its proof
  record NOUN key=value ...        a line; numbers and JSON are read as such (record --help names the nouns)
  predict CHANGE --value V --low L --high H --unit U        a forecast of what a try will give, frozen now. Units that compare: x
                                   (times as good) and "% change"; or a unit of your own, --better less if less is better
  score ID --measured N --proof TEXT        its result, once; close does it when the unit is the same. --missed "why": outside its range
  forecasts                        how far off the forecasts were, for each kind of change, and which still wait
  close ID --verdict V --plain LINE --why TEXT --proof TEXT        a change ends: kept, closed or noted, with its numbers:
        --job J --agents N --before X --after Y --unit U [--card C], or --gain "+5 % [2, 8]", or --no-number REASON
  close "WHAT WAS CHANGED" --goal G --means M ...      the same for a change nobody wrote down before it ran: one line does it all;
        --said "+3 % [1, 5]" what was forecast, --back TEXT the way back
  act ID LINE [--who W --by DAY]   say what to do in an open try or plan step, the act first: "Put speech on the second card";
                                   what somebody holds for this week stands first in next
  plain ID LINE                    give an older change its plain line: what changed and what it gave, 15 words at most
  init DIR [--name N]              start an empty record; every answer then says what to write next
  climb NAME --says "Plain name" --unit U --better more|less --goal N        any number you want better, a card or not; two goals: --goal 3:"half of
                                   them" --goal 8:"nine of ten"; --days 2: it must hold two days in a row; --stale HOURS, --who W, --from "what counts it"
  add NAME VALUE [--did "what was changed"] [--at TIME]        its number now, one for each goal; a program may call this. act NAME LINE: what comes next
  climbs [--json]                  every climb: where it began, its best, now, what moved it last, what comes next. They stay home: nothing exports them
  page | check                     write hillclimb.html beside the record | red when the page is not the
                                   record, or is too long for a phone; it leaves a picture of it
  skills [--to DIR]                give Claude Code, Codex or Gemini the two skills in skills/, so your agent can climb with you
  export DIR | merge DIR           this record as plain files | another record beside this one"""


def cut(s, n):
    s = ' '.join(str(s or '').split())
    return s if len(s) <= n else s[:n].rsplit(' ', 1)[0] + ' ...'


def num(v):
    return '%g' % round(v, 3) if isinstance(v, float) else str(v)


def gain(r):
    g = r.get('gain') or {}
    return 'the fault is gone' if g.get('gone') else '%sx' % num(g['x']) if g.get('x') else ''


def like_text(a, r, k=None):
    k = k or engine.alike(a, r)
    kind = '%s for %s' % (a.means.get(r.get('means'), r.get('means')), str(a.goals.get(r.get('goal'), r.get('goal'))).lower())
    if not k['n']:
        return '%s: no such try is settled yet' % kind
    return '%s: %d of %d tries kept%s' % (kind, k['kept'], k['n'], ', middle gain %sx (%d with a number)' % (num(k['middle']), k['gains']) if k['gains'] else '')


def line(r):
    bits = [str(r.get('when') or 'undated')[:10], '/'.join(engine.cards_of(r)), r.get('goal'), r.get('word') or r.get('state'), gain(r)]
    plain, what = engine.told(r.get('plain')), engine.told(r.get('what'))
    return '%s\n    %s | %s' % (cut('%s (%s)' % (plain, what) if plain and plain != what else what, 200), ' | '.join(str(b) for b in bits if b), r['id'].split('/')[-1])


def pairs(items):
    out = {}
    for it in items:
        k, eq, v = it.partition('=')
        if not eq:
            raise record.Refused('%r is not key=value' % it)
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    if isinstance(out.get('proof'), str):
        out['proof'] = [{'text': out['proof'], **({'href': out['proof']} if out['proof'].startswith('http') else {})}]
    return out


SAID = {'levers': 'changes', 'packs': 'files'}   # what the files of a record call it -> what a person is told; both are taken


def nearest():
    """the atlas this folder lies in, else the one atlas that lies in it"""
    d = os.getcwd()
    while not os.path.exists(os.path.join(d, 'atlas.json')) and os.path.dirname(d) != d:
        d = os.path.dirname(d)
    here = glob.glob('*/atlas.json')
    own = [x for x in here if not record.copied(os.path.dirname(x))]
    if os.path.exists(os.path.join(d, 'atlas.json')):
        return os.path.dirname(own[0]) if record.copied(d) and len(own) == 1 else d   # who started beside a copy works in their own
    here = own or here
    return os.path.dirname(here[0]) if len(here) == 1 else os.environ.get('HILLCLIMB_RECORD') or os.getcwd()   # a computer with one record for everybody names it there


SAY = first.SAY
TRY = SAY + 'record changes what="%s" goal=%s means=%s'


def hard(a):
    """is this atlas about cards: one is named that a person did name so. Else it is a climb on anything, a page or a kitchen, and no card is asked for"""
    return any(a.ours(c) and not c.get('thing') for c in a.rows['cards'].values())


def then(a):
    """what a young atlas lacks, as the next thing to write; '' when it has a number and a try"""
    has = lambda noun: any(a.ours(r) for r in a.rows[noun].values())
    if not has('runs'):
        same = 'job: the kind of work, in words you will use again, for only numbers of one job are compared; proof: where the number can be checked:'
        if hard(a):
            return 'Next. Add one number you measured. %s\n  %sadd 41.5 tok/s --job "one chat" --proof "my log of today"' % (same, SAY)
        return 'Next. Add one number you measured, whatever you climb. %s\n  %sadd 3.1 "%% sign up" --job "readers of the page" --when "week 50" --proof "the counter"\nFor a model on this computer give this instead: %sstart' % (same, SAY, SAY)
    if not has('levers'):
        if hard(a):
            rows = (first.shown(a) or {}).get('changes') or first.changes(a)[:3]
            return 'Next. Try one change:\n%s\nWrite down the one you take, or one of your own (goal: %s; means, where it is made: %s):\n  %s' % (
                '\n'.join('  %s%s. %s' % (c['do'], ': run it again with --with "%s"' % c['line'] if c['line'] else '', c['say']) for c in rows), ', '.join(a.goals), ', '.join(a.means), TRY % tuple(rows[0][k] for k in ('do', 'goal', 'means')))
        return 'Next. Write down one change you could try. goal: what shall get better; means: what you change; in words you will use again:\n  %srecord changes what="A shorter first line" goal=signups means=text' % SAY
    return ''


def named(a, text):
    """the cards of this atlas a person means, by whatever a card is called: its id, the end of it, its kind, its name, or as shops and drivers write it"""
    mine = [c for c in a.rows['cards'].values() if a.ours(c)]
    kinds = {c['kind'] for c in fits.called(a, text) if c.get('ours')}
    return [c for c in mine if text in (c['id'], c['id'].split('/')[-1], c['kind'], c['name'])] or [c for c in mine if fits.word(text) in (fits.word(c['name']), fits.word(c['kind']))] or [c for c in mine if c['kind'] in kinds]


GOAL_WORDS = {'speed': 'fast faster throughput tps tok/s tokens agents raw latency wait time', 'smarts': 'smart quality answers right accuracy exam score better', 'room': 'memory context kv size vram fit',
              'reliability': 'reliable stable stability loops loop crash crashes errors', 'cost': 'power watts watt money price energy cheap', 'reach': 'new more hardware boxes'}


def goal_of(a, text):
    """the goal somebody means: its id, its name, or a plain word for it; else the list"""
    w = text.lower().strip()
    for hit in ([g for g, n in a.goals.items() if w in (g.lower(), str(n).lower())], [g for g in a.goals if w in GOAL_WORDS.get(g, '').split()], [g for g, n in a.goals.items() if len(w) > 2 and (g.lower().startswith(w) or str(n).lower().startswith(w))]):
        if len(hit) == 1:
            return hit[0]
    raise record.Refused('no goal is called "%s". The goals: %s' % (text, ', '.join(g if g.lower() == str(n).lower() else '%s (%s)' % (g, n) for g, n in a.goals.items())))


def kind_of(a, text):
    """the kind of card somebody means: by its id, its name, a part of either that only one card has (3090, arc), the number a box gives it (b70-1) or the box it is in; else the list"""
    kinds, w = {c['kind'] for c in a.rows['cards'].values()}, fits.word(text)
    part = lambda s: re.search(r'(?<![a-z0-9])' + re.escape(text.lower()), str(s).lower())
    for hit in ({text} & kinds, {c['kind'] for c in named(a, text)}, {k for k in kinds if fits.word(re.sub(r'-\d$', '', text)) == fits.word(k)}, {k for k in kinds if w and fits.word(k).startswith(w)},
                {c['kind'] for c in a.rows['cards'].values() if part(a.kinds.get(c['kind'], '')) or part(c['name'])}):
        if len(hit) == 1:
            return hit.pop()
        if hit:
            raise record.Refused('"%s" can be %s: which one?' % (text, ' or '.join(sorted(hit))))
    raise record.Refused('--card: one of ' + ', '.join(sorted(kinds)))


def fill(a, noun, row):
    """a line as a person writes it: what can only be one thing need not be written, and a word nobody can compare is refused with the list"""
    slug = lambda s: re.sub(r'[^a-z0-9]+', '-', str(s).lower()).strip('-')[:40]
    cards = [c for c in a.rows['cards'].values() if a.ours(c)]
    row.setdefault('when', record.today())
    if noun == 'cards' and row.get('name'):
        row.setdefault('kind', slug(row['name']))
        row.setdefault('id', '%s/%s' % (a.name, slug(row['name'])))
        if not row.get('gb') and row['kind'] != 'none' and not a.meta.get('reader'):   # its maker says what a person need not know
            got = fits.called(None, row['name'])
            if len(got) > 1:
                raise record.Refused('which one: %s? Then again: %srecord cards name="%s"' % (', '.join(c['name'] for c in got), SAY, got[0]['name']))
            row.update(fits.sized(row['name']) or {})
            if row.get('gb'):
                src = row.get('src')
                print('%s: %g GB read at %g GB/s%s.' % (row['name'], size_of(row), row['gb_s'], ', by ' + (src if isinstance(src, str) else ' and '.join(src)) if src else ''))
    if noun == 'models' and row.get('name'):
        row.setdefault('id', '%s/m-%s' % (a.name, slug(row['name'])))
    if noun == 'recipes' and row.get('model'):
        got = [m['id'] for m in a.rows['models'].values() if row['model'] in (m['id'], m['id'].split('/')[-1], m['name'])]
        if len(got) != 1:
            raise record.Refused('model: one of %s' % ', '.join(m['name'] for m in a.rows['models'].values()) if a.rows['models'] else 'no model is named yet: %srecord models name="My model"' % SAY)
        row['model'] = got[0]
        row.setdefault('state', 'open')
    if noun == 'runs' or noun == 'recipes' and (row.get('since') or row.get('card')):
        if 'card' not in row and len(cards) == 1:
            row['card'] = cards[0]['id']
        got = [c['id'] for c in named(a, row['card'])] if row.get('card') else []
        if not got and row.get('card') and not a.meta.get('reader') and len(new := fits.called(None, row['card'])) == 1:   # a run on a card this atlas has not met: the makers' list knows it
            got = [a.append('cards', fill(a, 'cards', {'name': new[0]['name']}))['id']]
        if len(got) != 1:
            if cards or row.get('card'):
                raise record.Refused(('card: one of %s. ' % ', '.join(c['name'] for c in cards) if cards else 'no card is named yet. ') + 'A new one first: %srecord cards name="%s"' % (SAY, row.get('card') or 'My card'))
            got = [a.append('cards', {'id': '%s/%s' % (a.name, a.name), 'name': a.meta.get('title') or a.name, 'kind': a.name, 'thing': 1, 'when': record.today()})['id']]   # what is climbed goes by the name its atlas was given
        row['card'] = got[0]
    if noun == 'runs' and not record.DAY.match(str(row['when'])):   # "week 50": kept as it was said, beside the day it was written down
        row.update(span=str(row['when']), when=record.today())
    for k, of in record.NAMES.get(noun, {}).items():   # its end is enough when it names one: written whole, or nobody finds the line by it
        ends = [i for i in a.rows[of] if row.get(k) and row[k] == i.split('/', 1)[-1]]
        if row.get(k) not in a.rows[of] and len(ends) == 1:
            row[k] = ends[0]
    if noun == 'levers':
        row.setdefault('state', 'open')
        if row['state'] == 'open' and len(str(row.get('what') or '').split()) <= record.PLAIN_WORDS:
            row.setdefault('plain', row.get('what'))
        if row.get('card') and not a.meta.get('reader'):
            got = named(a, row['card'])
            if len(got) != 1:
                raise record.Refused('card: one of %s' % ', '.join(c['name'] for c in cards))
            row['cards'] = [got[0]['kind']]
            del row['card']
        ran = [a.rows['cards'][r['card']]['kind'] for r in a.rows['runs'].values() if a.ours(r) and r.get('card') in a.rows['cards']][-1:]
        if 'cards' not in row and (len(cards) == 1 or ran and not a.meta.get('reader')):   # of several cards the one the last run was on
            row['cards'] = ran or [cards[0]['kind']]
            if len(cards) > 1:
                print('For the %s, as your last run. Another: card="NAME".' % next(c['name'] for c in cards if c['kind'] == ran[0]))
        for k, names in (('goal', a.goals), ('means', a.means)):
            if row.get(k) and row[k] not in names and not hard(a) and not a.meta.get('reader'):
                known = a.learn(k, str(row[k]))
                print('A new word for %s: %s%s' % (k, row[k], '. The others: ' + ', '.join(known) if known else ''))
            elif row.get(k) not in names:
                raise record.Refused('%s: one of %s' % (k, ', '.join('%s (%s)' % (i, w) if i != w.lower() else i for i, w in names.items())))
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(prog='hillclimb', description=ABOUT, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--record', '--atlas', dest='atlas', metavar='DIR', help='the folder of the record; default: the one here')
    sub = ap.add_subparsers(dest='cmd', metavar='COMMAND')
    for c in ('best', 'next', 'last', 'closed', 'forecasts'):
        p = sub.add_parser(c)
        p.add_argument('--card')
        p.add_argument('--json', action='store_true')
        if c != 'best':
            p.add_argument('--goal')
            p.add_argument('-n', type=int, default=3 if c == 'next' else 10)
        if c == 'next':
            p.add_argument('--brake', choices=list(engine.BRAKES), help='instead: every change on that part of the machine, dead with why and living with its worth, whatever the model')
            p.add_argument('words', nargs='*', help='your own idea in a few words: what is closed near it is said first')
            p.add_argument('--brief', action='store_true', help='one text for the agent that is to propose: what is known of the card, and the question')
    p = sub.add_parser('models')
    p.add_argument('name', nargs='?')
    p.add_argument('--card')
    p.add_argument('--goal')
    p.add_argument('--json', action='store_true')
    p = sub.add_parser('fits')
    p.add_argument('name', nargs='?', help='the model, as --model')
    p.add_argument('--card', action='append', help='without it: every card for this model; twice, with --boxes 2: what a split over two boxes does')
    p.add_argument('--model', help='without it: every file with an exam on this card, quality beside speed')
    p.add_argument('--file', type=float, help='GB of a file nobody wrote down')
    p.add_argument('--memory', type=float, help='GB of the computer; default: of the one the card is in')
    p.add_argument('--memory-speed', type=float, help='GB a second; default: as in a computer of the record')
    p.add_argument('--cards', type=int, default=1)
    p.add_argument('--boxes', type=int, default=1, help='computers the cards stand in')
    p.add_argument('--agents', type=int, help='chats at once: what each gets, where fewer and more were measured')
    p.add_argument('--context', type=int, help='tokens a chat has room for; what they take of the card grows with it')
    p.add_argument('--json', action='store_true')
    p = sub.add_parser('tried')
    p.add_argument('--goal')
    p.add_argument('--card')
    p.add_argument('--json', action='store_true')
    p = sub.add_parser('like')
    p.add_argument('words', nargs='*')
    p.add_argument('--brake', choices=list(engine.BRAKES), help='every change on that part of the machine, dead and living, whatever the model')
    p.add_argument('--card', help='only what names this card')
    p.add_argument('--json', action='store_true')
    p = sub.add_parser('show')
    p.add_argument('id')
    p = sub.add_parser('record', epilog='nouns and the fields each needs: ' + '; '.join('%s: %s' % (SAID.get(k, k), ' '.join(v)) for k, v in record.NOUNS.items()))
    p.add_argument('noun', choices=[SAID.get(n, n) for n in record.NOUNS] + list(SAID), metavar='NOUN')
    p.add_argument('fields', nargs='+')
    p = sub.add_parser('predict')
    p.add_argument('id', metavar='ID_OR_WORDS', help='an open try; or, for one the record does not hold yet, what will be changed, in your words')
    for k, words in (('card', 'for a try in words: the card it runs on'), ('model', 'for a try in words: the model'), ('goal', 'for a try in words; default: speed'), ('means', 'for a try in words; default: engine')):
        p.add_argument('--' + k, help=words)
    for k in ('value', 'low', 'high'):
        p.add_argument('--' + k, type=float, required=True)
    p.add_argument('--unit', required=True)
    p.add_argument('--better', choices=('less', 'more'), help='for a unit that does not say it')
    p.add_argument('--what', help='the number it is about, when the try alone does not say it')
    p.add_argument('--job')
    p.add_argument('--agents', type=int)
    p.add_argument('--proof', help='where the reasoning lies')
    p.add_argument('--sure', metavar='WHY', help='why a range narrower than our results usually were will hold this time')
    p = sub.add_parser('score')
    p.add_argument('id')
    p.add_argument('--measured', type=float)
    p.add_argument('--proof')
    p.add_argument('--missed', help='for a result outside its range: the cause, in one line')
    p = sub.add_parser('close')
    p.add_argument('id', metavar='ID_OR_WORDS', help='the line that ends; or, for a change nobody wrote down before it ran, what was changed, in your words')
    p.add_argument('--verdict', choices=('kept', 'closed', 'noted'), required=True)
    p.add_argument('--why', required=True)
    p.add_argument('--proof', required=True)
    p.add_argument('--gain', help='its result where no --before and --after are at hand, with its range: "+1.4 %% [-0.3, 3.1]", more is better; or X:TEXT, 1.15:612 to 704 tok/s')
    p.add_argument('--said', help='what was forecast before it ran, as --gain says it: "+3 %% [1, 5]"')
    p.add_argument('--back', help='the way back: how it is undone')
    p.add_argument('--goal', help='for a change in words: what it was for')
    p.add_argument('--means', help='for a change in words: what was changed')
    p.add_argument('--model', help='for a change in words: the model it ran with')
    p.add_argument('--on-paper', action='store_true', help='for a change in words: its number was worked out, nothing ran')
    p.add_argument('--plain', help='what changed and what it gave, 15 words at most; needed once')
    p.add_argument('--job', help='the work it was measured on; a job of the record, so runs can be compared')
    p.add_argument('--agents', type=int, default=1)
    p.add_argument('--before', type=float)
    p.add_argument('--after', type=float)
    p.add_argument('--unit')
    p.add_argument('--slowest', type=float, help='what the slowest chat got, when many shared it')
    p.add_argument('--better', choices=('less', 'more'), help='for a unit that does not say it')
    p.add_argument('--card', help='the id of the card; default: the one card of its kind')
    p.add_argument('--no-number', help='why this change has no number')
    p = sub.add_parser('plain')
    p.add_argument('id')
    p.add_argument('line')
    p = sub.add_parser('act')
    p.add_argument('id')
    p.add_argument('line')
    p.add_argument('--who', help='who does it; with --by it stands at the top of next')
    p.add_argument('--by', help='the day it is done, at most a week away')
    p.add_argument('--minutes', type=float, help='how long it needs the card; next puts first what gives most for an hour of it')
    p = sub.add_parser('start')
    p.add_argument('dir', nargs='?', help='default: the record here, else my-record')
    p.add_argument('--card', help='a card that shops know, or GBxGB/s, 24x1008')
    p.add_argument('--no-open', action='store_true', help='do not open the page')
    p.add_argument('--memory', type=float, help='GB of main memory; default: what this computer has')
    p.add_argument('--memory-speed', type=float, help='GB/s it is read at; default: %g, two channels of DDR4' % fits.SLOW)
    p = sub.add_parser('pick')
    p.add_argument('--card', help='a card that shops know, GBxGB/s, or none; default: yours')
    p.add_argument('--context', type=int, help='tokens a chat has room for; default: 16384')
    p.add_argument('--agents', type=int, help='chats at once')
    p.add_argument('--memory', type=float)
    p.add_argument('--memory-speed', type=float)
    p.add_argument('--json', action='store_true')
    p.add_argument('-n', type=int, default=3)
    p.add_argument('--why', action='store_true', help='also what each word in a line does, why these models and how sure it is')
    p = sub.add_parser('run')
    p.add_argument('name', nargs='?', help='a file or a model that pick names; default: the one it says to start with')
    p.add_argument('--with', dest='more', default='', metavar='WORDS', help='added to the line of llama-server, "-ctk q8_0"')
    p.add_argument('--stay', action='store_true', help='keep it open afterwards, for a chat in the browser')
    p.add_argument('--fetch', action='store_true', help='bring the newest llama.cpp first')
    p.add_argument('--vulkan', action='store_true', help='on an Arc card: the Vulkan build of llama.cpp, not its SYCL build')
    p.add_argument('--card')
    p.add_argument('--memory', type=float)
    p.add_argument('--memory-speed', type=float)
    p = sub.add_parser('climb')
    p.add_argument('id', metavar='NAME')
    for k, words in (('says', 'its plain name, six words at most'), ('unit', None), ('who', 'who climbs'), ('from', 'the program its number comes from, or why there is none')):
        p.add_argument('--' + k, help=words, dest='source' if k == 'from' else k)
    p.add_argument('--better', choices=('less', 'more'))
    p.add_argument('--tell', help='who is told when the goal is reached or lost')
    p.add_argument('--say-goal', metavar='TEXT', help='the sentence told when the goal is reached')
    p.add_argument('--say-lost', metavar='TEXT', help='the sentence told when a gain is lost')
    p.add_argument('--goal', action='append', metavar='N[:WHAT]')
    p.add_argument('--days', type=int, help='whole days in a row the goal must hold')
    p.add_argument('--stale', type=float, metavar='HOURS', help='a number older than this is called old')
    sub.add_parser('climbs').add_argument('--json', action='store_true')
    p = sub.add_parser('add')
    p.add_argument('value', help='a run: its number. A climb: its name, and then its number')
    p.add_argument('more', nargs='*', metavar='UNIT')
    p.add_argument('--at', help='for a climb: when it was so; default: now')
    p.add_argument('--did', help='for a climb: what was changed before this number, in plain words')
    for k, words in (('job', 'the kind of work, in words you will use again'), ('proof', 'where the number can be checked'), ('card', None), ('model', None), ('pack', 'the file it ran with'), ('what', None), ('when', 'a day, or in words, "week 50"; default: today'), ('out', 'the folder of the page')):
        p.add_argument('--' + k, *(['--file'] if k == 'pack' else []), help=words)
    p.add_argument('--agents', '--chats', type=int, help='how many chats at once; the number is then what all of them got together; default: one')
    p.add_argument('--drafts', action='store_true', help='it wrote with drafts (speculative decoding): a forecast is of plain writing')
    p.add_argument('--slowest', type=float, help='what the slowest of them got')
    p.add_argument('--gb', type=float, help='the size of its file, for one that is not in the list: with it the run corrects the next forecast')
    p.add_argument('--reads', type=float, help='GB of it read for one word, for a mixture of experts')
    p.add_argument('--watts', type=float, help='the power limit set on the card')
    p.add_argument('--drawn', type=float, help='the watts it really took')
    p.add_argument('--held', type=float, help='minutes under load')
    p.add_argument('--ended', help='time (as long as asked), heat, error or stopped; with the hottest degrees C if known: "heat 92"')
    for c in ('pairs', 'wanted'):
        p = sub.add_parser(c)
        p.add_argument('--card')
        p.add_argument('--json', action='store_true')
    p = sub.add_parser('held')
    p.add_argument('--card')
    p.add_argument('--json', action='store_true')
    p = sub.add_parser('init')
    p.add_argument('dir')
    p.add_argument('--name')
    for c in ('page', 'check'):
        p = sub.add_parser(c)
        p.add_argument('--out', help='the folder of the page (default: that of the record)')
    p = sub.add_parser('skills')
    p.add_argument('--to', help='another folder skills are read from; default: that of each agent program found here')
    for c in ('export', 'merge'):
        sub.add_parser(c).add_argument('dir')
    for out in (sys.stdout, sys.stderr):   # a Windows program that writes into a file or a pipe knows few letters: one it does not know becomes a "?", not the end of the run
        if hasattr(out, 'reconfigure'):
            out.reconfigure(errors='replace')
    o = ap.parse_args(argv)
    if not o.cmd:
        ap.print_help()
        print('\nNew here: %sstart' % SAY)
        return 0
    try:
        code = run(o)
        if o.cmd in ('record', 'predict', 'score', 'close', 'act', 'plain', 'merge'):   # as start and add do: who writes a line sees it on the page
            if o.cmd == 'act' and o.id in climbs.names(climbs.home(o.atlas or nearest())):
                return code   # a climb stands on no page of ours
            a = record.open_atlas(o.atlas or nearest())
            if not a.meta.get('reader') and os.path.exists(os.path.join(a.root, 'hillclimb.html')):
                draw(a)
        return code
    except record.Refused as e:
        print('hillclimb: %s' % e, file=sys.stderr)
        return 2


def unused(a, card=None):
    """one line each for what was proven and is not in service"""
    rows = engine.idle(a, card)
    out = ['PROVEN, NOT IN SERVICE:'] if rows else []
    for r in rows:
        out.append('   %s%s, %s: %s (%s). Not used: %s. Would pay: %s' % ('%.3gx, ' % r['gain']['x'] if (r.get('gain') or {}).get('x') else '', '/'.join(engine.cards_of(r)), str(r.get('when') or 'undated')[:10],
                                                                        cut(r.get('plain') or r['what'], 80), r['id'].split('/')[-1], r['idle'].get('why'), r['idle'].get('pays')))
    return out


def on_brake(a, o):
    """every change and recipe that works on one brake, one line each"""
    living, dead = engine.braked(a, o.brake)
    card = kind_of(a, o.card) if o.card else None
    def line_(r, why):
        cards = engine.cards_of(r)
        return '   %s%s, %s, %s: %s (%s)%s' % ('* ' if card in cards else '', '/'.join(cards) or 'any card', str(r.get('when') or 'undated')[:10], r.get('word') or r.get('state'),
                                              cut(engine.told(r.get('plain') or r['what']), 100), r['id'].split('/')[-1], ': ' + cut(why, 110) if why else '')
    print('BRAKE %s, any model%s. Which brake a line works on is read from its words; a line that says brake=[...] is believed.' % (o.brake, ', * on %s' % a.kinds.get(card, card) if card else ''))
    print('LIVING, %d, worth most first:' % len(living))
    for r in living:
        print(line_(r, gain(r)))
    print('DEAD, %d, newest first, each with why:' % len(dead))
    for r in dead:
        print(line_(r, engine.told(r.get('why') or r.get('note'))))
    return 0


def run(o):
    if o.cmd == 'init':
        a = record.init(o.dir, o.name)
        print('%s is an empty record named %s.\n%s' % (a.root, a.name, then(a)))
        return 0
    if o.cmd == 'start':
        return start(o)
    if o.cmd == 'skills':
        got = [('the one that reads it', o.to)] if o.to else agents.found()
        if not got:
            raise record.Refused('no agent program is found here (Claude Code, Codex, Gemini). For another one, name the folder it reads skills from: %sskills --to DIR   The skills lie in %s' % (SAY, agents.HERE))
        print('\n'.join(agents.put([d for _, d in got])))
        print('Then tell your agent, %s: "Climb with me, by the hillclimb skill. Hillclimb is in %s"' % (', '.join(n for n, _ in got), os.path.dirname(os.path.dirname(agents.HERE))))
        return 0
    root = o.atlas or nearest()
    if o.cmd == 'add' and climbs.number(o.value) is None and len(o.value.split()) > 1:
        raise record.Refused('add takes a number, or the name of a climb. A change you made and measured is one line too:\n  %sclose %s --verdict kept|closed|noted --plain "what changed and what it gave" --gain "+5 %% [2, 8]" --why "why it is so" --proof "where it can be checked"' % (SAY, shlex.quote(o.value)))
    if o.cmd in ('climb', 'climbs', 'act') or o.cmd == 'add' and climbs.number(o.value) is None:
        at = climbs.home(root)
        if o.cmd == 'climbs':
            print(json.dumps(climbs.read(at), ensure_ascii=False, indent=1) if o.json else '\n'.join(climbs.told(at)) or 'No climb yet. The first: %sclimb NAME --says "Plain name" --unit U --better more --goal N' % SAY)
            return 0
        if o.cmd != 'act' or o.id in climbs.names(at):
            if o.cmd == 'act' and not 1 < len(o.line.split()) <= record.PLAIN_WORDS:
                raise record.Refused('at most %d words, the first one says what to do' % record.PLAIN_WORDS)
            print((climbs.define(at, o) if o.cmd == 'climb' else climbs.reading(at, o.value, o.more, o.at, o.did) if o.cmd == 'add' else
                   climbs.write(at, o.id, {k: v for k, v in (('at', climbs.moment()), ('next', o.line), ('who', o.who), ('by', o.by)) if v}))['line'])
            return 0
    if o.cmd == 'add':
        o.value, o.unit = climbs.number(o.value), ' '.join(o.more) or None
        if o.at or o.did:
            raise record.Refused('--at and --did are for a climb: add NAME VALUE. A run says --when and --what')
    if o.cmd in ('pick', 'fits') and not o.atlas and not os.path.exists(os.path.join(root, 'atlas.json')):   # a question before there is an atlas: answered from the public models, nothing is kept
        with tempfile.TemporaryDirectory() as d:
            a = record.init(os.path.join(d, 'my-record'))
            done = pick(o, a) if o.cmd == 'pick' else what_fits(o, a)
        if not o.json:
            print('No record is here yet. Before the first number, once: %sstart%s%s' % (SAY, ' --card %s' % shlex.quote(o.card) if o.card else '', ' --memory %g' % o.memory if o.memory else ''))
        return done
    if o.cmd == 'run' and not o.atlas and not os.path.exists(os.path.join(root, 'atlas.json')):   # the line of the public page, in a folder fresh from the clone: the record its number goes into is made first
        o.dir, o.no_open = None, True
        start(o)
        root = 'my-record'
    a = record.open_atlas(root)
    asked.one(a.root, o.cmd)
    if o.cmd in ('next', 'like') and o.brake:
        return on_brake(a, o)
    if o.cmd == 'like' and not o.words:
        raise record.Refused('like WORDS, or like --brake ' + '|'.join(engine.BRAKES))
    if o.cmd == 'add':
        return add(o, a)
    if o.cmd in ('next', 'last', 'closed', 'forecasts', 'models', 'tried') and o.goal:
        o.goal = goal_of(a, o.goal)
    if o.cmd in ('last', 'closed', 'next', 'best', 'forecasts', 'models'):
        return ask(o, a)
    if o.cmd == 'pick':
        return pick(o, a)
    if o.cmd == 'run':
        return play_one(o, a)
    if o.cmd == 'fits':
        return what_fits(o, a)
    if o.cmd == 'pairs':
        rows = engine.pairs(a)
        print(json.dumps(rows, ensure_ascii=False, indent=1) if o.json else '\n'.join('%5.2fx  %s\n        %s: %s; against %s%s' % (r['value'], r['job'] + (' (less is better)' if record.lower_is_better(r['unit'], r.get('better')) else ''), r['when'], r.get('what') or r.get('model'), r['against'], '. ' + r['note'] if r.get('note') else '') for r in rows) or
              'nothing was set side by side yet: %srecord runs job="one long prompt" value=1.4 unit=x what="two computers" against="one computer" proof="my log"' % SAY)
        return 0
    if o.cmd == 'wanted':
        rows = [r for r in engine.wanted(a) if not o.card or o.card in engine.cards_of(r)]
        print(json.dumps(rows, ensure_ascii=False, indent=1) if o.json else '\n'.join('%8s  %-13s %s: %s' % ('~' + num(float('%.3g' % r['value'])), '/'.join(engine.cards_of(r)), ', '.join(x for x in (r['what'], r.get('pack')) if x), ', '.join(s['word'] for s in r['stops']) or r.get('first') or 'fits') for r in rows) or 'no model of others is written down with a speed')
        return 0
    if o.cmd == 'held':
        return watts_held(o, a)
    if o.cmd == 'tried':
        t, h = engine.table(a, o.goal), [x for x in engine.holes(a, o.goal) if not o.card or x['card'] == o.card]
        kinds = [o.card] if o.card else sorted({k for row in t.values() for k in row}, key=lambda k: -sum(row.get(k, [0, 0, 0])[2] for row in t.values()))
        if o.json:
            print(json.dumps({'table': t, 'holes': h}, ensure_ascii=False, indent=1))
            return 0
        print('kept/settled; . = tried, nothing settled; o = never tried there, paid on another card\n%-34s%s' % ('', ''.join('%11s' % k for k in kinds)))
        for m, row in t.items():
            cell = lambda k: ('%d/%d' % tuple(row[k][:2]) if row[k][1] else '.') if k in row else 'o' if any(x['means'] == m and x['card'] == k for x in h) else ''
            print('%-34s%s' % (cut(a.means.get(m, m), 33), ''.join('%11s' % cell(k) for k in kinds)))
        return 0
    if o.cmd == 'like':
        o.card = o.card and kind_of(a, o.card)
        hits, none = engine.like_words(a, ' '.join(o.words), card=o.card), engine.unknown(a, ' '.join(o.words))
        if none and not o.json:   # a name nobody wrote down is said to be missing; what holds only the other words is no answer to it
            print('No line of the record holds %s.' % ' or '.join('"%s"' % w for w in none) + (' With the other words:' if hits else ''))
            if not hits:
                return 0
        print(json.dumps([dict(r, noun=n) for n, r in hits], ensure_ascii=False, indent=1, default=str) if o.json else
              '\n'.join('%s: %s' % (n[:-1], line(dict(r, what=r['goal'], goal=r.get('for')) if n == 'plans' else r)) for n, r in hits) or 'nothing like it is recorded')
        if o.card and not o.json:
            print('Only what names the %s was searched. Without --card: every line.' % o.card)
        return 0
    if o.cmd == 'show':
        hand = [r for r in a.frozen() if o.id in (r['id'], r['id'].split('/')[-1])]   # a try that somebody else has in hand is no line of the record
        noun, r = ('in hands', {k: v for k, v in hand[0].items() if k[0] != '_'}) if hand else a.find(o.id)
        print('%s %s' % (noun[:-1], r['id']))
        for k, v in r.items():
            if k not in ('id', 'proof') and v not in (None, '', []):
                print(textwrap.fill('%s: %s' % (k, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)), 150, subsequent_indent='    '))
        for p in r.get('proof') or []:
            print('proof: %s' % ' '.join(x for x in (p['text'], p.get('href')) if x))
        if noun == 'levers':
            k = engine.alike(a, r)
            print('like it: ' + like_text(a, r, k))
            for i in k['near']:
                print('  ' + line(a.rows['levers'][i]))
        return 0
    if o.cmd == 'record':
        young = bool(then(a))
        row, o.noun = pairs(o.fields), {v: k for k, v in SAID.items()}.get(o.noun, o.noun)
        if 'file' in row and o.noun in ('runs', 'recipes'):
            row['pack'] = row.pop('file')
        old = a.rows[o.noun].get(row.get('id'))
        if old and a.ours(old):   # a line that is there is added to: nobody writes it whole again to name one thing it lacks
            row = dict({k: v for k, v in old.items() if k != 'older'}, **row)
        if o.noun == 'runs':
            first.bring(a, row.get('pack'))
        row = a.append(o.noun, fill(a, o.noun, row))
        print('written: ' + row['id'])
        if o.noun == 'runs':
            effect(o, a, row)
        if young and then(a):
            print(then(a))
        elif o.noun == 'levers' and row['state'] == 'open' and not a.meta.get('reader'):
            print('Before you run it, say what you expect; x is how many times as good:\n  %spredict %s --value 1.2 --low 1.1 --high 1.3 --unit x' % (SAY, row['id'].split('/')[-1]))
        return 0
    if o.cmd == 'predict':
        noun, r = begun(o, a)
        if noun != 'levers' or r['state'] in engine.SETTLED:
            raise record.Refused('%s is %s: a forecast is for an open try, before its result' % (r['id'], r.get('state') if noun == 'levers' else 'a line of ' + noun))
        ran = [x for x in a.rows['runs'].values() if a.ours(x) and x.get('job') and x.get('value') is not None][-1:]   # what is left out is as in the last run
        if ran and not a.meta.get('reader') and not (o.job or o.agents or o.what):   # a forecast of one arm of several names its own
            o.job, o.agents = ran[0]['job'], ran[0].get('agents') or 1
            print('For "%s"%s, as in your last run. Another: --job, --agents.' % (o.job, ', %d agents' % o.agents if o.agents > 1 else ''))
        row = {k: v for k, v in {'when': record.today(), 'lever': r['id'], 'what': o.what or r.get('plain') or r['what'], 'value': o.value, 'low': o.low, 'high': o.high, 'unit': o.unit,
                                 'better': o.better, 'job': o.job, 'agents': o.agents, 'proof': [{'text': o.proof}] if o.proof else None}.items() if v is not None}
        if o.sure:
            row['sure'] = o.sure
        elif narrow(a, row):
            raise record.Refused(narrow(a, row))
        print('frozen: %s\n%s' % (a.append('forecasts', row)['id'], engine.trust(engine.usual(a, r['means']))))
        for card in engine.cards_of(r)[:1]:
            print('\n'.join(before(a, card, '%s %s' % (r['what'], o.what or ''))))
        if not (o.job and o.agents):
            print('It does not say --job and --agents: close will not give it a result by itself, but ask.')
        elif not a.meta.get('reader'):
            was = next((h for b in engine.best(a) for h in b['heads'] if ran and b['card']['id'] == ran[0]['card'] and (h['job'], h.get('agents') or 1) == (o.job, o.agents)), None)
            print('Run it, then close it with what came out; that scores the forecast too:\n  %sclose %s --verdict kept --why "why it helped" --proof "my log" --job "%s"%s --before %s --after NUMBER --unit "%s"\nWhen it did not help: --verdict closed.' % (
                SAY, r['id'].split('/')[-1], o.job, ' --agents %d' % o.agents if o.agents > 1 else '', num(was['value']) if was else 'NUMBER', was['unit'] if was else 'tok/s'))
        return 0
    if o.cmd == 'score':
        noun, f = a.find(o.id)
        if noun != 'forecasts':
            raise record.Refused('%s is a line of %s; only a forecast gets a result' % (f['id'], noun))
        if f.get('measured') is not None and o.missed and o.measured is None:
            if engine.held(f):
                raise record.Refused('%s lies inside its range: there is no miss to explain' % f['id'])
            a.append('forecasts', dict(f, missed=o.missed))
            print('%s: %s' % (f['id'], o.missed))
            return 0
        if o.measured is None or not o.proof:
            raise record.Refused('--measured N --proof TEXT; and --missed "the cause" when it lies outside the range')
        print(scored(a, f, o.measured, o.proof, o.missed))
        return 0
    if o.cmd == 'close':
        words = len(o.id.split()) > 1
        noun, r = ('levers', finished(o, a)) if words else a.find(o.id)
        if noun != 'levers':
            raise record.Refused('%s is a line of %s; only a change is closed' % (r['id'], noun))
        if not words and (o.goal or o.means or o.model or o.on_paper):
            raise record.Refused('--goal, --means, --model and --on-paper are for a change in words; %s has them' % r['id'])
        came, thought = percent('--gain', o.gain), percent('--said', o.said)
        number = measured(o, a, r)
        loose = '' if number or o.no_number or o.before is None else ' Measured: %s to %s%s%s.' % (num(o.before), num(o.after), '' if o.unit == '%' else ' ', o.unit)
        new = dict(r, state=o.verdict, why=o.why + (' No number: ' + o.no_number if o.no_number else loose) + (' Way back: %s.' % o.back.rstrip('.') if o.back else ''), when=record.today(), proof=(r.get('proof') or []) + [{'text': o.proof}], plain=o.plain or r.get('plain'))
        new.pop('word', None)
        if o.gain and o.verdict != 'kept':   # a gain is what a kept change brought; what another one measured stands in its words
            new['why'] += ' %s: %s.' % ('Worked out' if r.get('label') == 'DERIVED' else 'Measured', o.gain)
        elif came:
            new['gain'] = {'x': round(1 + came[0] / 100, 4), 'text': o.gain}
        elif o.gain:
            x, _, text = o.gain.partition(':')
            new['gain'] = {'x': float(x), 'text': text}
        if words:
            del new['id']
        r = dict(r, id=a.append('levers', dict(new, proof=new['proof'][-1:]) if a.meta.get('reader') else new)['id'])
        if number:
            a.append('runs', dict(number, lever=r['id'], id='%s/r-%s' % (a.name, record.short_id(r['id'], o.job, o.agents, record.today()))))
        print('%s: %s' % (r['id'], o.verdict))
        if thought:
            v, low, high = thought
            got = came[0] if came else result({'unit': '% change', 'job': number['job'], 'agents': number['agents']}, number, []) if number else None
            f = a.append('forecasts', dict({'when': record.today(), 'lever': r['id'], 'what': new.get('plain') or r['what'], 'value': v, 'low': low, 'high': high, 'unit': '% change', 'means': r.get('means'), 'proof': [{'text': 'said before it ran, written down after: ' + o.proof}]}, **({'job': o.job, 'agents': o.agents} if o.job else {})))
            print(scored(a, f, got, o.proof) if got is not None else 'its forecast waits: %sscore %s --measured N --proof TEXT' % (SAY, f['id'].split('/')[-1]))
        if loose:
            print('Its numbers stand in its words. With --job "the work it was measured on" they are a line of their own, to compare others with.')
        said = [f for f in a.rows['forecasts'].values() if f.get('lever') == r['id']]
        for f in [f for f in said if f.get('measured') is None]:
            got = result(f, number, said)
            print(scored(a, f, got, o.proof) if got is not None else 'its forecast waits, was this measured? "%s": %sscore %s --measured N --proof TEXT' % (f['what'], SAY, f['id'].split('/')[-1]))
        if not a.meta.get('reader'):
            print('What is still open: %snext' % SAY)
        return 0
    if o.cmd == 'act':
        r = next((r for r in engine.next_(a, record.today())['rows'] if o.id in (r['id'], r['id'].split('/')[-1])), None)
        if r is None:
            raise record.Refused('%s is no open try and no ready step of a plan: next lists them' % o.id)
        if not 1 < len(o.line.split()) <= record.PLAIN_WORDS:
            raise record.Refused('at most %d words, the first one says what to do' % record.PLAIN_WORDS)
        held = {k: v for k, v in (('who', o.who), ('by', o.by)) if v}
        long = {'minutes': o.minutes} if o.minutes else {}
        if held and not engine.taken(held, record.today()):
            raise record.Refused('--who and --by belong together, and the day lies within a week')
        a.act(a.rows['levers'].get(r['id'], r), o.line, **held, **long)
        print('%s: %s%s%s' % (r['id'], o.line, ', %s, by %s' % (o.who, o.by) if held else '', ', %g minutes of the card' % o.minutes if long else ''))
        return 0
    if o.cmd == 'plain':
        noun, r = a.find(o.id)
        if noun != 'levers':
            raise record.Refused('%s is a line of %s; only a change has a plain line' % (r['id'], noun))
        a.append('levers', dict({k: v for k, v in r.items() if k != 'why'} if a.meta.get('reader') else r, plain=o.line))
        print('%s: %s' % (r['id'], o.line))
        return 0
    if o.cmd == 'page':
        out = o.out or a.root
        path, files = draw(a, out)
        print('%s: %d KB, and %d files beside it' % (path, len(files['hillclimb.html'].encode()) // 1024, len(files) - 1))
        return 0
    if o.cmd == 'check':
        bad = a.stale() or page.check(record.open_atlas(a.held) if a.held else a, o.out or a.root)
        got = look.look(o.out or a.root)
        bad += look.over(got, a.meta.get('limits'))
        print('\n'.join(bad) or 'the page is what the record says')
        print('on a phone: not looked at, %s' % got['why'] if 'why' in got else 'on a phone: %d words, %g screens. The picture: %s' % (got['words'], got['screens'], os.path.abspath(got['picture'])))
        return 1 if bad else 0
    if o.cmd == 'export':
        n, left = record.export(a, o.dir)
        print('%d records in %s%s' % (n, o.dir, '; %d left out: no day, or no job, number and unit' % left if left else ''))
        return 0
    print('%s: %d records, beside ours' % record.merge(a, o.dir))
    return 0


def said(f):
    return '%s %s [%s to %s]' % (num(f['value']), {'x': 'times'}.get(f['unit'], f['unit']), num(f['low']), num(f['high']))


def percent(name, text):
    """"+1.4 % [-0.3, 3.1]" -> (1.4, -0.3, 3.1); without a range the number alone stands three times; None when it is written another way"""
    n = r'([+-]?\d+(?:\.\d+)?)'
    got = re.match(n + r'\s*%(?:\s*\[\s*' + n + r'\s*(?:,|to)\s*' + n + r'\s*\])?$', str(text or '').strip())
    if not got:
        if text and (name == '--said' or not re.match(r'\d+(\.\d+)?:.', text)):
            raise record.Refused('%s: "+1.4 %% [-0.3, 3.1]", the lowest and the highest in the brackets%s' % (name, '' if name == '--said' else '; or X:TEXT, 1.15:612 to 704 tok/s'))
        return None
    v, low, high = float(got[1]), *(float(x) if x else float(got[1]) for x in got.groups()[1:])
    if name == '--said' and got[2] is None or not low <= v <= high:
        raise record.Refused('%s: a number inside its range, "+3 %% [1, 5]"' % name)
    return v, low, high


def finished(o, a):
    """the line of a change that ran before anybody wrote it down: what a person cannot leave out is asked for in one answer"""
    old = next((r for r in a.rows['levers'].values() if a.ours(r) and str(r['what']).strip().lower() == o.id.strip().lower()), None)
    if old:
        raise record.Refused('that change stands already: close %s' % old['id'].split('/')[-1])
    lack = ['--goal ' + '|'.join(a.goals)] * (not o.goal) + ['--means ' + '|'.join(a.means)] * (not o.means) + ['--plain "what changed and what it gave, 15 words at most"'] * (not o.plain) + ['--model NAME'] * bool(a.meta.get('reader') and not o.model)
    if lack:
        raise record.Refused('a change nobody wrote down before it ran needs also:\n  ' + '\n  '.join(lack))
    row = {'what': o.id, 'goal': goal_of(a, o.goal) if hard(a) or a.meta.get('reader') else o.goal, 'means': o.means, 'plain': o.plain}
    if o.on_paper:
        if o.said or o.job:
            raise record.Refused('--on-paper: nothing ran, so there is no --job, and no --said that it could answer')
        row['label'] = 'DERIVED'
    if o.model:
        row['model'] = o.model
    if o.card:
        got = named(a, o.card)
        if not got:
            raise record.Refused('--card: one of ' + ', '.join(sorted(c['id'].split('/')[-1] for c in a.rows['cards'].values() if a.ours(c))))
        row['cards'] = [got[0]['kind']]
        if got[0].get('box'):
            row['box'] = got[0]['box']
    return dict(fill(a, 'levers', row), id='%s/new' % a.name)


def begun(o, a):
    """the try a forecast is about. One that the record does not hold, said in words, is written down with it, and so are a card and a model new to the record:
    nobody is sent away to do that first. A mistyped id is still refused"""
    try:
        return a.find(o.id)
    except record.Refused:
        if len(o.id.split()) < 2:
            raise
    old = next((r for r in a.rows['levers'].values() if a.ours(r) and str(r['what']).strip().lower() == o.id.strip().lower()), None)
    if old:
        return 'levers', old
    reader = a.meta.get('reader')
    row = {'what': o.id, 'goal': o.goal or 'speed', 'means': o.means or ('engine' if 'engine' in a.means else 'other'), 'state': 'open', 'plain': ' '.join(o.id.split()[:record.PLAIN_WORDS]), 'label': 'PREDICTED'}
    if o.card:
        got = named(a, o.card)
        if not got and not reader:
            got = [a.append('cards', fill(a, 'cards', {'name': o.card}))]
            print('%s: a card new to the record, written down' % got[0]['name'])
        row['cards'] = [got[0]['kind'] if got else o.card]
        if got and got[0].get('box'):
            row['box'] = got[0]['box']
    if o.model:
        row['model'] = o.model
        if not reader and not any(engine.same_model(m['name'], o.model) for m in a.rows['models'].values()):
            a.append('models', fill(a, 'models', {'name': o.model}))
    if reader:   # our own record says of each line which box, model and reason
        row = dict({'box': 'not said', 'model': 'not said'}, **row, note='Written down with its forecast, before any run.', proof=[{'text': o.proof or 'said with a forecast'}])
    r = a.append('levers', dict(fill(a, 'levers', row) if not reader else dict(row, when=record.today())))
    print('%s: new to the record, written down as an open try' % r['id'].split('/')[-1])
    return 'levers', r


def scored(a, f, value, proof, missed=None):
    row = dict(f, measured=value, scored=record.today(), proof=(f.get('proof') or []) + [{'text': proof}])
    if missed and engine.held(row):
        raise record.Refused('it lies inside its range: there is no miss to explain')
    a.append('forecasts', dict(row, missed=missed) if missed else row)
    return 'forecast %s, measured %s: %s the range' % (said(f), num(value), 'inside' if engine.held(row) else 'outside') + (
        '' if missed or engine.held(row) else '. Say why, so that the next one is wiser: %sscore %s --missed "the cause"' % (SAY, f['id'].split('/')[-1]))


def narrow(a, f):
    """why a range is tighter than our own results of this unit ever kept to; '' when it is not. Said before it is frozen, with the range that would do"""
    n, far = engine.width(a, f['unit'])
    far = (far or 0) * (1 if 'points' in f['unit'] else abs(f['value']))
    if n < engine.ENOUGH or max(f['high'] - f['value'], f['value'] - f['low']) >= .95 * far:
        return ''
    near = lambda v: num(float('%.3g' % v))
    return ('that range is narrower than our results were: of %d in %s, 8 of 10 lay up to %s from the number said. Say --low %s --high %s, or --sure "why this one is known better"' % (
        n, {'x': 'times'}.get(f['unit'], f['unit']), near(far), near(f['value'] - far), near(f['value'] + far)))


def result(f, run, said):
    """the number a closing try brings for its forecast. None when that is not certain: the forecast does not say job and agents, says others, or
    the try has another forecast (said; one with its result counts too) that could be meant by this run. Then a person says which, with score"""
    fits = lambda g, k: g.get(k) in (None, run.get(k))
    if not run or None in (f.get('job'), f.get('agents')) or not all(fits(f, k) for k in ('job', 'agents', 'card')):
        return None
    if any(g['what'] != f['what'] and all(fits(g, k) for k in ('job', 'agents', 'card')) for g in said):
        return None
    if f['unit'] == run['unit']:
        return run['value']
    if f['unit'] not in ('x', '% change') or not run['before'] or not run['value']:
        return None
    x = run['value'] / run['before']
    if f['unit'] == 'x' and record.lower_is_better(run['unit'], run.get('better')) and f.get('better') != 'less':
        x = 1 / x   # times as good
    return round(x if f['unit'] == 'x' else 100 * (x - 1), 4)


def measured(o, a, r):
    """the run line a closing lever brings, checked before anything is written; None with --no-number"""
    if o.no_number:
        return None
    if o.gain and o.before is None and o.after is None:
        return None
    lack = [k for k in ('before', 'after', 'unit') if getattr(o, k) is None]
    if not lack and not o.job:   # a number without the work it was measured on is told in the words; it is no line that can be compared
        return None
    if lack:
        raise record.Refused('a change ends with its numbers: --%s; or --gain "+1.4 %% [-0.3, 3.1]", or --no-number with the reason' % ', --'.join(lack))
    here = [c['id'] for c in named(a, o.card)] if o.card else [c['id'] for c in a.rows['cards'].values() if a.ours(c) and c['kind'] in engine.cards_of(r)]
    if not here and not o.card:   # the try names no card: the one its job was measured on
        here = [x['card'] for x in a.rows['runs'].values() if a.ours(x) and x.get('job') == o.job][-1:]
    if len(here) != 1:
        raise record.Refused('--card: one of ' + ', '.join(sorted(c['id'].split('/')[-1] for c in a.rows['cards'].values() if a.ours(c))))
    row = {'id': '%s/r-%s' % (a.name, record.short_id(r['id'], o.job, o.agents, record.today())), 'when': record.today(), 'card': here[0], 'job': o.job, 'agents': o.agents, 'value': o.after,
           'before': o.before, 'unit': o.unit, 'lever': r['id'], 'proof': [{'text': o.proof}]}
    if o.better:
        row['better'] = o.better
    if o.slowest is not None:
        row['slowest'] = o.slowest
    bad = record.problems('runs', row, a.name)
    if bad:
        raise record.Refused('; '.join(bad))
    return row


def speed(a, r):
    who = '' if not r.get('agents') else ', one agent' if r['agents'] == 1 else ', %s%s agents' % ('%d to ' % r['from'] if r.get('from') else '', r['agents'])
    who = '' if (a.rows['cards'].get(r.get('card')) or {}).get('thing') and r.get('agents') == 1 else who
    return '%s %s%s, %s%s%s' % (num(r['value']), r['unit'], who, r['job'][:1].lower() + r['job'][1:], ', ' + r['span'] if r.get('span') else '', ' (%s)' % engine.but(a, r)[1] if engine.but(a, r)[1] else '')


def bare(s):
    return re.sub(r'\W', '', str(s).lower())


def ask_for(words, default=''):
    """a person's answer at the keyboard; '' when nobody sits there"""
    if not sys.stdin.isatty():
        return ''
    try:
        return input('%s%s: ' % (words, ' [%s]' % default if default else '')).strip() or default
    except EOFError:
        return default


SYS = '/sys/bus/pci/devices'
IN_USE = 1   # GB of a card that others hold; less than that is its driver and a desktop


def now(used, cap, stock):
    """what stands between a card and what it could do at this minute: GB of it other programs hold, and a power limit under its maker's"""
    return {**({'used': round(used, 1)} if used >= IN_USE else {}), **({'cap': cap, 'stock': stock} if 0 < cap < .9 * stock else {})}


def at_work(card):
    """a card as it is at this minute in this computer"""
    got = next((c for c in in_here() if c.get('name') and card.get('name') in [x['name'] for x in found(None, c['name'], c)]), {})
    return dict(card, **{k: got[k] for k in ('used', 'cap', 'stock') if k in got}, **({'by': by} if got.get('used') and (by := holders(got)) else {}))


def program(pid, path=''):
    """the name of a program, never the file it works on or what its window says: '' where the system does not tell"""
    try:
        path = os.readlink('/proc/%s/exe' % pid).replace(' (deleted)', '')
    except OSError:
        pass
    return re.split(r'[/\\]', path)[-1]


def holders(card):
    """which programs hold memory of a card now -> [(name, GB)], the largest first: NVIDIA's by its driver, those of others by what the kernel says of each program one may look at"""
    got = {}
    if card.get('at'):
        for x in glob.glob('/proc/[0-9]*/fd/*'):
            try:
                if not os.readlink(x).startswith('/dev/dri/'):
                    continue
                with open(x.replace('/fd/', '/fdinfo/'), encoding='utf-8') as f:
                    said = f.read()
            except OSError:
                continue
            kib, client = re.search(r'(?m)^drm-(?:memory|resident)-vram\d*:\s*(\d+) KiB', said), re.search(r'(?m)^drm-client-id:\s*(\d+)', said)
            if kib and re.search(r'(?m)^drm-pdev:\s*%s$' % re.escape(card['at']), said):
                got[client and client.group(1)] = program(x.split('/')[2]), int(kib.group(1)) / 2 ** 20
    else:
        try:
            tree = ElementTree.fromstring(subprocess.run(['nvidia-smi', '-q', '-x'], capture_output=True, timeout=10).stdout)
        except (OSError, subprocess.TimeoutExpired, ElementTree.ParseError):
            return []
        for g in tree.iter('gpu'):
            for p in g.iter('process_info') if card['name'] in (g.findtext('product_name') or '') else ():
                mib = re.match(r'(\d+) MiB', p.findtext('used_memory') or '')   # Windows does not say how much
                if mib:
                    got[p.findtext('pid')] = program(p.findtext('pid'), p.findtext('process_name') or ''), int(mib.group(1)) / 1024
    return sorted((x for x in got.values() if x[1] >= .1), key=lambda x: -x[1])[:5]


def in_here():
    """what is in this computer as its drivers name it, with its size in GB, NVIDIA's cards first -> [{'name', 'gb'}]. A display device nobody can name is
    {'number'}, and with no card that has a name the processor stands there too"""
    def said(*cmd):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            return r.stdout.strip() if r.returncode == 0 else ''
        except (OSError, subprocess.TimeoutExpired):
            return ''

    def read(path):
        try:
            with open(path, encoding='utf-8', errors='replace') as f:
                return f.read().strip()
        except OSError:
            return ''
    out, strange = [], []
    real = lambda x: float(x) if re.match(r'^[\d.]+$', x.strip()) else 0
    for got in said('nvidia-smi', '--query-gpu=name,memory.total,memory.used,power.limit,power.default_limit', '--format=csv,noheader,nounits').split('\n'):
        if ',' in got:
            name, mib, used, cap, stock = (got.rsplit(',', 4) + [''] * 4)[:5]
            out.append(dict({'name': re.sub(r'^NVIDIA (GeForce )?', '', name)}, **({'gb': round(float(mib) / 1024)} if mib.strip().isdigit() else {}), **now(real(used) / 1024, real(cap), real(stock))))
    asked, numbers = len(out), {n: c['of'] for c in fits.catalogue() for n in c.get('pci') or []}
    devices = [(d, read(d + '/class')[2:4], '%s:%s' % (read(d + '/vendor')[2:], read(d + '/device')[2:])) for d in sorted(glob.glob(SYS + '/*'))]
    listed = {x.split(' ', 1)[0]: x for x in said('lspci', '-Dnn').split('\n') if ' ' in x}   # it reads another place than /sys: in a container only one of the two may be there
    devices = devices or [(k, *m.groups()) for k, x in listed.items() for m in [re.search(r'\[(\d\d)\d\d\]:.*\[(\w{4}:\w{4})\]', x)] if m]
    for d, kind, number in devices:
        size, at = read(d + '/mem_info_vram_total'), os.path.basename(d)
        if kind != '03' or number[:4] not in ('10de', '1002', '8086') or number[:4] == '10de' and asked:
            continue
        if size.isdigit() and int(size) < 3 << 30 or number[:4] == '8086' and at.endswith(':00:02.0'):   # a graphics part of the processor
            continue
        name = read(d + '/product_name') or numbers.get(number) or (re.findall(r'\[([^][]+)\]', re.sub(r'\[\w{4}(:\w{4})?\]', '', listed.get(at, ''))) or [''])[-1]
        name = re.sub(r'^(AMD|Intel|NVIDIA)?\s*((Radeon|GeForce) (?!VII|Pro|AI))?', '', name).split(' / ')[0]
        if name in ('', 'Graphics') or re.match(r'\d+M\b', name):   # its maker's name for every graphics part there is
            strange += [{'number': number}] * (number[:4] != '1002' or size.isdigit())
        else:
            watts = [real(read((glob.glob(d + '/hwmon/hwmon*/' + k) or [''])[0])) / 1e6 for k in ('power1_cap', 'power1_cap_default')]
            out.append(dict({'name': name, 'at': at}, **({'gb': round(int(size) / 2 ** 30)} if size.isdigit() else {}), **now(real(read(d + '/mem_info_vram_used')) / 2 ** 30, *watts)))
    if out:
        return out + strange
    mac = said('sysctl', '-n', 'machdep.cpu.brand_string')
    if mac.startswith('Apple'):   # card and processor share the memory
        return strange + [dict({'name': mac}, **({'gb': round(int(size) / 2 ** 30)} if (size := said('sysctl', '-n', 'hw.memsize')).isdigit() else {}))]
    name = mac or next((x.split(':', 1)[1].strip() for x in read('/proc/cpuinfo').split('\n') if x.startswith(('model name', 'Model'))), '') or platform.processor()
    return strange + [{'name': re.sub(r'\((R|TM)\)|\s*(CPU|\d+-Core Processor).*$', '', name).strip(), 'kind': 'none', **({} if devices else {'blind': 1})}] if name else []


def main_memory():
    """GB of memory in this computer, as they are sold; None when nothing says"""
    try:
        gb = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') / 2 ** 30
    except (AttributeError, ValueError, OSError):
        return None
    near = min((8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048), key=lambda x: abs(math.log(x / (gb * 1.03))))
    return None if gb <= 1 else near if .9 < gb / near <= 1 else round(gb)   # the system keeps a little for itself; anything else is said as it is


def memory_speed(n, s=.3, size=32 << 20):
    """GB/s the main memory of this computer hands over when n processes each copy a piece too large for the caches; a copy reads and writes. None where
    that cannot be measured. It comes out lower than the shop's number, and too low while other programs run"""
    if not n or not hasattr(os, 'fork') or sys.platform == 'darwin':
        return None
    pipes, go = [], time.monotonic() + .2
    try:
        for _ in range(min(n, 64)):
            r, w = os.pipe()
            if not os.fork():
                try:
                    a, b, k = memoryview(bytearray(size)), memoryview(bytearray(size)), 0
                    b[:] = a
                    time.sleep(max(0, go - time.monotonic()))
                    t = time.perf_counter()
                    while time.perf_counter() - t < s:
                        b[:] = a
                        k += 1
                    os.write(w, struct.pack('d', 2 * k * size / (time.perf_counter() - t) / 1e9))
                finally:
                    os._exit(0)
            os.close(w)
            pipes.append(r)
        got = [os.read(r, 8) for r in pipes]
        return round(sum(struct.unpack('d', x)[0] for x in got)) or None if all(len(x) == 8 for x in got) else None
    except OSError:
        return None
    finally:
        for r in pipes:
            os.close(r)
            os.wait()


def at_it(s=.4):
    """(how many cores are at work now, how many there are), looked at for a moment: the load a system names holds the last minutes, and our own work in them"""
    def look():
        with open('/proc/stat', encoding='utf-8') as f:
            x = [int(v) for v in f.readline().split()[1:9]]
        return sum(x) - x[3] - x[4], sum(x)
    try:
        at, all_ = look()
        time.sleep(s)
        at2, all2 = look()
        return (at2 - at) / max(1, all2 - all_) * real_cores(), real_cores()
    except (OSError, ValueError, IndexError, TypeError):
        return None


def allowed():
    """how many cores this program may use where that is fewer than the computer has (a container, a limit somebody set); None: all of them"""
    try:
        n = float(real_cores(os.sched_getaffinity(0)) or 'inf')   # 2026-12-27: 16 of the 40 a system counted were 8 cores, and twice the speed was said
        with open('/sys/fs/cgroup/cpu.max') as f:
            most, per = f.read().split()
        n = n if most == 'max' else min(n, int(most) / int(per))
    except (OSError, ValueError):
        pass
    except AttributeError:   # not Linux
        return None
    every = real_cores()
    return max(1, int(n)) if every and n < every else None


def cores():
    """how many cores there are to work with"""
    return allowed() or real_cores()


def real_cores(only=None):
    """how many cores the processor of this computer has, each counted once though the system counts one that does two things at a time twice; None when nothing says.
    only: of these, by the numbers the system gives them"""
    try:
        with open('/proc/cpuinfo', encoding='utf-8', errors='replace') as f:
            parts = [x for x in f.read().split('\n\n') if only is None or (n := re.search(r'(?m)^processor\s*:\s*(\d+)', x)) and int(n.group(1)) in only]
        one = {tuple(re.findall(r'(?m)^(?:physical id|core id)\s*:\s*(\d+)', x)) for x in parts} - {()}
        return len(one) or (os.cpu_count() if only is None else len(only))
    except OSError:
        return (os.cpu_count() or 0) // 2 or None   # Windows counts each twice; a Mac has no memory beside its card


def size_of(c):
    return c.get('shared') or c['gb']


def found(a, name, here):
    """the cards called so; what the driver of this computer says of the size decides between two sizes"""
    got = [c for one in ([name] if '/' not in name else [name.split('/')[0]] + [re.match(r'\D*', name).group(0) + x if x[0].isdigit() else x for x in name.split('/')[1:]]) for c in fits.called(a, one)]
    return [c for c in got if not here.get('gb') or abs(size_of(c) - here['gb']) < max(1.5, .1 * size_of(c))] if here.get('name') == name else got


def one_card(o, a, text, again):
    """the one card a person means. --memory says which of the sizes a computer was sold in whose card shares the memory; else it is asked, or refused with the names"""
    if bare(text) == 'none':
        return dict(first.NONE)
    got = fits.called(a, text)
    if len(got) > 1 and getattr(o, 'memory', None):
        got = [c for c in got if not c.get('shared') or c['shared'] == o.memory] or got
    if len(got) > 1:
        said = ask_for('Which one: %s' % ', '.join(c['name'] for c in got))
        got = [c for c in got if said and c in fits.called(a, said)] or got
    if len(got) == 1:
        return got[0]
    slow = next((c for c in a.rows['cards'].values() if a and a.ours(c) and c.get('gb') and not c.get('gb_s') and fits.word(text) in (fits.word(c['name']), fits.word(c['kind']))), None) if a else None
    if slow and not got:
        raise record.Refused('%s is written down with %g GB and no memory speed, and no speed can be worked out without it. Its maker says it, GB a second: %srecord cards id=%s name="%s" gb=%g gb_s=GB_A_SECOND' % (slow['name'], slow['gb'], SAY, slow['id'], slow['name'], slow['gb']))
    near = [c['name'] for c in got] or fits.close(a, text)
    raise record.Refused(('which one: %s? ' % ', '.join(near) if got else 'no card is called %s. %s' % (text, 'Near it: %s. ' % ', '.join(near) if near else '')) + 'Then again: %s%s --card "%s"%s' % (
        SAY, again, near[0] if near else '24x1008', '' if got or near else '  (its GB, and the GB/s its memory is read at)'))


def beside(o, a, card):
    """the main memory a card stands beside -> ({'gb', 'gb_s'}, where that is from)"""
    gb, speed = getattr(o, 'memory', None), getattr(o, 'memory_speed', None)
    mine = [c for c in a.rows['cards'].values() if a.ours(c) and c['kind'] == card.get('kind')] if a and not a.meta.get('reader') else []
    if gb and len(mine) == 1 and not mine[0].get('box') and not card.get('shared'):   # a card in a computer nobody wrote down: this is it
        name = 'the computer of the ' + mine[0]['name']
        a.append('boxes', {'id': '%s/computer-of-%s' % (a.name, mine[0]['id'].split('/')[-1]), 'name': name, 'gb': gb, 'gb_s': speed or fits.SLOW, 'when': record.today()})
        a.append('cards', dict(mine[0], box=name))
        if os.path.exists(os.path.join(a.root, 'hillclimb.html')):
            draw(record.open_atlas(a.root))
        print('Kept: the %s stands beside %g GB of main memory.' % (mine[0]['name'], gb))
    if gb:
        return {'gb': gb, 'gb_s': speed or fits.SLOW}, ''
    n, few = cores(), {'threads': allowed()} if allowed() else {}
    others = at_it()
    if others and others[0] > others[1] / 4:
        few['busy'] = max(1, round(others[0])), others[1]
    mine = fits.own(a, card)
    if mine:
        return dict(mine, gb_s=speed or mine['gb_s'], **(few if card.get('box') == 'this computer' else {})), ''
    gb = main_memory()
    seen = memory_speed(n) if gb and not speed and not card.get('shared') else None
    return dict({'gb': gb or 32, 'gb_s': speed or seen or fits.SLOW}, **({'cores': n} if gb and n else {}), **(few if gb else {}), **({'how': 'measured'} if seen else {})), ' (what this computer has' + '; --memory 64 says another)' if gb else ' (assumed; --memory 64 says another)'


def room(o):
    """the list of models for the chats asked for"""
    if (o.context or 1) < 1 or (o.agents or 1) < 1:
        raise record.Refused('--context and --agents: one or more')
    return first.shelf(o.context, o.agents) if o.context or o.agents else None


def here_now(a):
    """the card of this record as it is at this minute"""
    card = first.mine(a)
    if not card:
        raise record.Refused('no card with a size and a speed is recorded: --card "RTX 4090", or 24x1008')
    return at_work(card) if card.get('gb') and card.get('box') == 'this computer' else card


def play_one(o, a):
    """a model of the list, from nothing to a number"""
    card = at_work(one_card(o, a, o.card, 'run')) if o.card else here_now(a)
    memory, d = beside(o, a, card)[0], first.shelf()
    m = next((m for m in d['models'] for f in m['files'] if f['id'] == o.name), None) or (first.listed(o.name) if o.name else None)
    if o.name and not m:
        raise record.Refused('no file and no single model of the list is called %s. The models: %s. Their files: %sfits --model NAME' % (o.name, ', '.join(m['name'] for m in d['models']), SAY))
    rows = first.files(a, m, card, memory, d) if m else [first.answer(a, card, memory, 3, d)[1]]
    p = next((p for p in rows if p and p['file']['id'] == o.name), None) or next((p for p in first.pick(a, card, memory, 99, d) if not m or p['model']['name'] == m['name']), None)
    if not p or any(f['id'] == o.name for f in (m or {}).get('files', ())) and p['file']['id'] != o.name:
        raise record.Refused('%s does not fit here now. %spick says what does' % (o.name or 'any model of the list', SAY))
    print('\n'.join(first.right_now(card, SAY, memory, [p])), flush=True)
    again = SAY + 'run %s%s%s' % (p['file']['id'], ' --card %s' % shlex.quote(o.card) if o.card else '', ' --with "%s"' % o.more if o.more else '') + ' --vulkan' * o.vulkan
    try:
        return play.play(a, p, card, memory, again, (fits._solo(a) or ['one chat'])[0], o.more, o.fetch, o.stay, o.vulkan)
    except KeyboardInterrupt:
        print('\nStopped. The same line goes on from here: ' + again)
        return 130


def pick(o, a):
    """the models to begin with on a card: asked again after each run, or for a card one thinks of buying"""
    if o.card:
        card = one_card(o, a, o.card, 'pick')
        card = {k: v for k, v in at_work(card).items() if k not in ('used', 'by')} if card.get('box') == 'this computer' else card   # asked for by name it is the whole card
    else:
        card = here_now(a)
        for c in fits.cards(a) if not o.json else ():
            if c.get('ours') and c.get('gb') and c.get('gb_s') and c['kind'] != card['kind']:
                p = next(iter(first.pick(a, c, beside(o, a, c)[0], 1)), None)
                print('On the %s: %s. Whole: %spick --card "%s"' % (c['name'], '%s, %s, %s' % (p['model']['name'], p['file']['name'], first.speed(p)) if p else 'no model of the list fits', SAY, c['name']))
    memory, whose = beside(o, a, card)
    if o.json:
        print(json.dumps({'card': card, 'memory': memory, 'reach': first.shelf()['reach'], 'answers': first.pick(a, card, memory, o.n, room(o))}, ensure_ascii=False, indent=1, default=str))
    else:
        print('\n'.join(first.told(a, card, memory, SAY, whose, o.n, room(o), o.why)))
    return 0


def draw(a, out=None):
    out = out or a.root
    files = page.build(a.plain(), out)
    page.write(files, out)
    return os.path.abspath(os.path.join(out, 'hillclimb.html')), files


def start(o):
    again = ' '.join([o.cmd] + [shlex.quote(w) for w in (o.dir or getattr(o, 'name', None),) if w])
    at = nearest()
    theirs = record.copied(at)   # a copy of another's record is never taken for the own: the card named here would read their runs as theirs
    root = o.dir or (at if os.path.exists(os.path.join(at, 'atlas.json')) and not theirs else 'my-record')
    if theirs and not o.dir:
        print('The record in %s is a copy of somebody else\'s. Yours is %s; ask theirs with %s--record %s next\n' % (at, os.path.abspath(root), SAY, shlex.quote(at)))
    new = not os.path.exists(os.path.join(root, 'atlas.json'))
    every = in_here() if new and not o.card else []
    strange = [c['number'] for c in every if c.get('number')]
    every = [c for c in every if c.get('name')]
    here = {k: v for k, v in every[0].items() if k != 'at'} if every else {}
    if new and not (o.card or here or sys.stdin.isatty()):
        raise record.Refused('nobody is here to ask: %s%s --card "RTX 4090"   (or "M3 Max 64 GB", or none)' % (SAY, again))
    rest = []
    a, whose = None if new else record.open_atlas(root), ''   # a new one is made when its card is known: a question leaves nothing half done
    if new or not any(a.ours(c) and (c['kind'] != 'none' or not o.card or bare(o.card) == 'none') for c in a.rows['cards'].values()):   # a card named after a start that saw none is the card
        name = o.card or ask_for('Which card do you measure? A name like RTX 4090 or M3 Max 64 GB, or none', here.get('name', '') if here.get('kind') != 'none' else 'none') or here.get('name')
        if here.get('name') == name and not sys.stdin.isatty():
            rest = [c for c in every[1:] if c['name'] != name]
            for n in dict.fromkeys(strange):
                print('I see a display device %s I do not know. Name it, and the answer is for it: %srecord cards name="ITS NAME"' % (n, SAY))
            name_it = '%srecord cards name="ITS NAME"' % SAY
            if here.get('kind') != 'none':
                count = [c['name'] for c in every]
                print('Found in this computer: %s.%s' % (', '.join(('%d times ' % count.count(x) if count.count(x) > 1 else '') + x for x in dict.fromkeys(count)), (' The answer is for one %s alone.' % name if count.count(name) > 1 else '') + ('' if rest else ' To measure another one: %sstart another-computer --card "RTX 4090"' % SAY)))
            elif here.pop('blind', 0):
                print('I cannot look at the hardware from here, as in a container. If there is a graphics card, name it: %s\nUntil then the answer is for the processor alone, %s.' % (name_it, name))
            else:
                print('Until then the answer is for the processor alone, %s.' % name if strange else 'No graphics card is seen in this computer: the answer is for the processor alone, %s. If there is one: %s' % (name, name_it))
        if name and here.get('name') == name:   # the driver's word: a card it names that is not in the list is a card all the same
            got = found(a, name, here)
            got = got if len(got) < 2 else [one_card(o, a, got[0]['of'], again)]
        else:
            got = [c for c in [one_card(o, a, name, again)] if c.get('gb')] if name else []
        if got:   # its size and the speed of its memory, by its maker's numbers
            row = {k: got[0][k] for k in ('name', 'gb', 'gb_s', 'maker', 'shared') if got[0].get(k)}
            print('%s%s read at %g GB/s.' % (got[0]['name'], '' if got[0]['name'].endswith('GB') else ', %g GB' % size_of(got[0]), got[0]['gb_s']))
        elif bare(name) == 'none' or here.get('name') == name and here.get('kind') == 'none':
            row = dict(first.NONE, **({} if bare(name) == 'none' else here))
        else:
            row = dict(here) if name and here.get('name') == name else {'name': name or 'My card'}
            print('How fast its memory is read is not known here. With that "What fits?" can answer, the numbers are its maker\'s: %srecord cards name="%s" gb=%s gb_s=GB_A_SECOND' % (SAY, row['name'], '%g' % row['gb'] if row.get('gb') else 'ITS_SIZE'))
        a = a or record.init(root)
        if not row.get('shared'):
            memory, whose = beside(o, a, row)
            row['box'] = 'this computer'
            a.append('boxes', {'id': a.name + '/this-computer', 'name': 'this computer', **{k: v for k, v in memory.items() if k not in ('threads', 'busy')}, 'when': record.today()})
        if here.get('used') and here.get('name') == row.get('name'):
            row['taken'] = here['used']   # what other programs had of it when the first answer was given
        a.append('cards', fill(a, 'cards', row))
        for c in rest:   # every other card of this computer, with its maker's numbers
            got = found(a, c['name'], c)
            if len(got) == 1 and got[0]['name'] != row.get('name'):
                also = {k: got[0][k] for k in ('name', 'gb', 'gb_s', 'maker', 'shared') if got[0].get(k)}
                a.append('cards', fill(a, 'cards', dict(also, box='this computer')))
                print('Also here: %s, %g GB read at %g GB/s. The answer for it: %spick --card "%s"' % (also['name'], size_of(also), also['gb_s'], SAY, also['name']))
            else:
                print('Also here: %s; its size and speed are not known here: %srecord cards name="%s" gb=ITS_SIZE gb_s=GB_A_SECOND' % (c['name'], SAY, c['name']))
        a = record.open_atlas(root)
    elif o.card or o.memory:
        have = next(c['name'] for c in a.rows['cards'].values() if a.ours(c))
        if not o.card or have not in [c['name'] for c in fits.called(a, o.card)]:
            print('%s is about the %s already, --%s changes nothing in it. For another computer make another record: %sstart another-computer --card "%s"%s' % (
                a.root, have, 'card' if o.card else 'memory', SAY, o.card or have, ' --memory %g' % o.memory if o.memory else ''))
    path, _ = draw(a)
    if o.cmd == 'run':
        print('Your record is new, in %s\n' % a.root, flush=True)
        return 0
    card = first.mine(a)
    if card and first.begun(a):
        card = at_work(card) if card.get('gb') and card.get('box') == 'this computer' else card
        print('\n' + '\n'.join(first.told(a, card, beside(o, a, card)[0], SAY, whose)))
    elif not any(a.ours(r) for r in a.rows['runs'].values()):
        print('Next. Measure one number and add it:\n  %sadd 41.5 tok/s --job "one chat" --proof "my log of today"' % SAY)
    print('\nYour record: %s\nThe page: %s' % (a.root, path))
    if agents.hint(SAY):
        print(agents.hint(SAY))
    if not o.no_open and sys.stdin.isatty():
        webbrowser.open(pathlib.Path(path).resolve().as_uri())
    return 0


def effect(o, a, row):
    """what a run does to the forecasts is said each time one is written: a number that corrects nothing must not look like one that does"""
    c = a.rows['cards'][row['card']]
    if row['unit'] == 'tok/s' and row.get('value') and not c.get('thing') and a.ours(c) and first.begun(a):
        a = record.open_atlas(a.root)
        card = next((x for x in fits.cards(a) if x.get('ours') and x['kind'] == c['kind']), None) or (dict(first.NONE, box=c.get('box')) if c['kind'] == 'none' else c)
        print('\n'.join(first.effect(a, row, dict(card, used=row.get('taken') or 0), beside(o, a, card)[0], SAY)))


def add(o, a):
    """one run, and the page is new; what is left out is as in the last run"""
    mine = [r for r in a.rows['runs'].values() if a.ours(r) and r.get('value') is not None]
    old = mine[-1] if mine else {}
    row = {k: v for k, v in {'job': o.job or old.get('job') or ask_for('What kind of work was it, in words you will use again', 'one chat'), 'value': o.value, 'unit': o.unit or (old.get('unit') if o.job in (None, old.get('job')) else None) or 'tok/s',
                             'agents': o.agents or 1, 'slowest': o.slowest, 'model': o.model or (old.get('model') if not o.card else None), 'card': o.card, 'what': o.what, 'pack': o.pack, 'gb': o.gb, 'reads': o.reads, 'drafts': 1 if o.drafts else None, 'when': o.when}.items() if v not in (None, '')}
    if not row.get('job'):
        raise record.Refused('--job: the kind of work, in words you will use again, "one chat"; only runs of one job are compared')
    said = o.proof or ask_for('Where can the number be checked: a file, an address, a line of your notes')
    if not said:
        raise record.Refused('--proof: where the number can be checked, a file, an address, a line of your notes')
    row.update(on_power(o))
    first.bring(a, o.pack)
    mine = first.mine(a) if first.begun(a) and not o.card else None
    if mine and mine.get('taken') and row['unit'] == 'tok/s':   # the model server itself may still be running: never more than others had before it
        row['taken'] = min(mine['taken'], at_work(mine).get('used') or 0) or None
        row = {k: v for k, v in row.items() if v is not None}
    row = a.append('runs', fill(a, 'runs', dict(row, proof=pairs(['proof=' + json.dumps(said)])['proof'])))
    path, _ = draw(a, o.out)
    head = next((r for b in engine.best(a) if b['card']['id'] == row['card'] for r in b['runs'] if (r['job'], r['unit'], r.get('agents') or 1) == (row['job'], row['unit'], row['agents'])), None) or row
    card = a.rows['cards'].get(row['card'], {})
    print('written: %s, %s, on %s, %s' % (row['id'], speed(a, row), 'the processor' if card.get('kind') == 'none' else 'the ' + str(card.get('name')), row.get('when')))
    limit = engine.but(a, row)[1]
    print('It is the best so far.' if head['id'] == row['id'] and not limit else 'It leads nothing: %s' % limit if limit and head['id'] != row['id'] else 'The best for this is %s, %s%s.' % (speed(a, head), head['when'], ', with another model' if head.get('pack') and row.get('pack') and head['pack'] != row['pack'] else ''))
    effect(o, a, row)
    if not o.agents and row['unit'] == 'tok/s' and hard(a):
        print('Taken as one chat alone, without drafts. If more ran at once: %srecord runs id=%s agents=HOW_MANY value=ALL_OF_THEM_TOGETHER; with drafts: drafts=1' % (SAY, row['id']))
    print('The page: ' + path)
    if then(a):
        print(then(a))
    return 0


def on_power(o):
    """watts, minutes and the end of a run, where they are given; what nobody knows stays out: it is never filled in and never asked for"""
    out, end = {'watts': o.watts, 'drawn': o.drawn, 'held_minutes': o.held}, str(o.ended or '').split()
    if end:
        if end[0] not in record.ENDED or len(end) > 2 or len(end) == 2 and not re.match(r'^\d+(\.\d+)?$', end[1]):
            raise record.Refused('--ended: one of %s, and the hottest degrees C if known: "heat 92"' % ', '.join(record.ENDED))
        out.update(ended=end[0], degrees=float(end[1]) if len(end) == 2 else None)
    return {k: v for k, v in out.items() if v is not None}


def lasted(r):
    """how long a run held and how it ended, in words"""
    end = r.get('ended')
    return ', '.join(x for x in ('held %s min' % num(round(r['held_minutes'], 1)) if r.get('held_minutes') is not None else 'how long: not known', record.ENDED[end] if end else '', 'paused %.0f %% of it to cool' % (100 * r['paused']) if r.get('paused') else '', '%s C at the hottest' % num(r['degrees']) if r.get('degrees') else '') if x)


def watts_held(o, a):
    out = {b['card']['kind']: [r for r in a.rows['runs'].values() if r.get('card') == b['card']['id'] and r.get('watts') and r.get('value') is not None] for b in engine.best(a) if not o.card or o.card in (b['card']['kind'], b['card']['name'], b['card']['id'])}
    if o.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 0
    for kind, rows in out.items():
        if rows:
            top = next((h for c in dict.fromkeys(r['card'] for r in rows) for h in [engine.holds(a, c)] if h), None)
            print(a.kinds.get(kind, kind) + (': its cooling holds %s W, held for %s min' % (num(top['watts']), num(round(top['held_minutes'], 1))) if top else ''))
        for r in sorted(rows, key=lambda r: (r['watts'], -(r.get('held_minutes') or 0))):
            print('%6s W: %s\n          %s; %s, %s' % (num(r['watts']), lasted(r), speed(a, {k: v for k, v in r.items() if k != 'limit'}), r.get('model') or 'model not said', r['when']))
    if not any(out.values()):
        print('no run says at how many watts it ran: add --watts, --held and --ended')
    return 0


def which_model(o, a):
    """the model a person means, or a file of so many GB"""
    if o.file:
        m = {'id': a.name + '/m-asked', 'name': 'a file of %g GB' % o.file}
        a.rows['models'][m['id']] = m
        a.rows['packs'][a.name + '/asked'] = {'id': a.name + '/asked', 'model': m['id'], 'name': 'the file', 'gb': o.file}
    else:
        have = [m for m in a.rows['models'].values() if engine.packs(a, m['id'])]
        hits = [m for m in have if o.model and bare(o.model) == bare(m['name'])] or [m for m in have if o.model and (bare(o.model) in bare(m['name']) or o.model == m['id'].split('/')[-1])]
        if len(hits) != 1:
            raise record.Refused('--model: one of %s; or --file GB' % ', '.join(dict.fromkeys(m['name'] for m in (hits or have + first.shelf()['models']))) if have or o.model else 'no file of a model is written down yet: --file GB asks for one of that size, or\n  %srecord models name="My model"\n  %srecord files id=%s/my-file model=%s/m-my-model name="4 bits" gb=13.4' % (SAY, SAY, a.name, a.name))
        m = hits[0]
    return m


def of_the_list(o, a):
    """the model of the list that is asked for, when this atlas has no files of its own for it"""
    m = first.listed(o.model) if o.model else None
    ids = {f['id'] for f in m['files']} if m else ()
    return m if m and not any(p['id'].split('/')[-1] not in ids for x in a.rows['models'].values() if x['name'] == m['name'] for p in engine.packs(a, x['id'])) else None


def drew(f):
    """at how many watts the run was made, where it says so"""
    w = f['how'] == 'measured' and (f['near'].get('drawn') or f['near'].get('watts'))
    return ', at %s W' % num(w) if w else ''


def which_card(o, a):
    listed = None if o.file else of_the_list(o, a)
    if listed:
        memory, rows = {'gb': o.memory or 32, 'gb_s': o.memory_speed or fits.SLOW}, []
        for c in fits.cards(a):
            got = first.files(a, listed, c, memory)
            if got:
                rows.append((c, max(got, key=lambda p: (bool(p['run']), (p.get('low') or 0) >= first.LEAST, p['file']['always'] + p['file']['picked'] if (p.get('low') or 0) >= first.LEAST else p['value']))))
        if o.json:
            print(json.dumps([dict(p, card=c) for c, p in rows], ensure_ascii=False, indent=1, default=str))
            return 0
        if not rows:
            small = min(f['always'] + f['picked'] + (f.get('table') or 0) for f in listed['files'])
            print('%s: no card of the list holds any file of it in a computer with %g GB of memory. Its smallest file is %.3g GB. With more memory: %sfits "%s" --memory %d' % (listed['name'], memory['gb'], small, SAY, listed['name'], next((g for g in (64, 96, 128, 192, 256, 512) if g * fits.GIB * fits.USABLE >= small and g > memory['gb']), 512)))
            return 0
        print('%s, one chat, in a computer with %g GB of memory; on each card its largest file that is quick enough' % (listed['name'], memory['gb']))
        for c, p in sorted(rows, key=lambda x: -x[1]['value']):
            print('%-22s %-12s %s' % (c['name'], p['file']['name'], first.speed(p)))
        print(first.sure(first.shelf(), [p for _, p in rows], memory))
        return 0
    m, mem = which_model(o, a), fits.memories(a)
    memory = dict(next((x for x in mem if x['gb'] >= (o.memory or 32)), mem[-1]), gb=o.memory or 32)
    memory['gb_s'] = o.memory_speed or memory['gb_s']
    rows = fits.across(a, m['id'], memory)
    if o.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1, default=str))
        return 0
    print('%s, one chat, writing, in a computer with %g GB of memory read at %g GB/s' % (m['name'], memory['gb'], memory['gb_s']))
    for x in rows:
        f = x['f']
        print('%8s tok/s  %-26s %-28s %s%s' % ({'measured': '', 'maker': '<'}.get(f['how'], '~') + '%.3g' % f['value'], cut(x['card']['name'], 25), cut(fits.short(f['pack'], m), 27), {'measured': 'measured', 'maker': "the makers' numbers only"}.get(f['how'], 'worked out'),
                                               ', $%g, $%.2g for a token a second' % (x['usd'], x['each']) if x['each'] else ', $%g' % x['usd'] if x['usd'] else '') + drew(f))
    note = next((x['card'].get('usd_note') for x in rows if x['card'].get('usd_note')), None)
    print('The price of the card alone%s.' % (': ' + note if note else '') if any(x['usd'] for x in rows) else 'No price is written down: %srecord cards name="Tesla P40" gb=24 gb_s=346 usd=175' % SAY)
    return 0


def house(a, at):
    """the calculators and gates of this house, where a climber needs them"""
    for t in engine.tools(a, at):
        print('%s: %s' % (t.get('does') or 'See too', t['line']))


def by_misses(a, sum_, job):
    """a sum for 4 agents or more on a model larger than its card, said with what our scored forecasts of that case make of it; '' where none is scored"""
    got = engine.sum_share(a, job)
    return got and 'sum %.3g, by our misses about %.3g %s (%d scored forecast%s)' % (sum_, sum_ * got[0], {'agent work': 'with reading counted', 'writing only': 'writing alone'}.get(job, job), got[1], 's'[:got[1] != 1]) or ''


def for_so_many(a, at, n, job=None, over=False):
    """what n chats get, in words; over: the file does not lie whole on the card"""
    if n in at:
        return '%d at once: measured, %s tok/s, %.3g each' % (n, num(at[n]['value']), at[n]['value'] / n)
    v, u = fits.shared({k: r['value'] for k, r in at.items()}, n), fits.shared_off(a)
    if not v:
        return '%d at once: not measured here%s' % (n, ', and outside of what was' if at else '')
    said = '%d at once: about %.3g tok/s, %.3g each, worked out from the runs with fewer and with more; %s' % (n, v, v / n, 'done for %d measured ones that was off by %.2f times at the middle, 8 of 10 inside %.2f' % (
        u['n'], u['middle'], u['most']) if u['n'] >= fits.ENOUGH else 'too few runs to say how far off that is')
    ours = over and n >= engine.CROWD and by_misses(a, v, str(job or 'writing only').lower())
    return '%d at once: %s' % (n, ours) if ours else said


def split(o, a, one, two):
    """two cards in two boxes as one: the measured link between them, the room the second adds for the chats of one and of eight, and what a split did to speed where it was measured"""
    out = ['TWO BOXES AS ONE: %s and %s' % (one['name'], two['name'])]
    got = sorted((x for x in a.meta.get('wires') or () if x.get('gbps') and set(x['ends']) >= {one['box'], two['box']}), key=lambda x: -x['gbps'])
    out.append('LINK, measured: ' + '; '.join('%.3g Gb/s %s' % (x['gbps'], x['how']) for x in got[:3]) if got else 'LINK: none measured between %s and %s is recorded. Measure it first.' % (one['box'], two['box']))
    m = which_model(o, a)
    memory = fits.own(a, one) or fits.memories(a)[-1]
    fit = (f for card in (one, two) if card.get('gb_s') for f in fits.answers(a, m['id'], card, memory, 1, 1, fits.KEEP)['answers'])   # a card nobody timed places no file
    f = next(fit, None)
    size = f['pack'].get('gb') if f else max((p['gb'] for p in engine.packs(a, m['id']) if p.get('gb')), default=None)
    x = next((x for x in first.shelf()['models'] if engine.same_model(x['name'], m['name'])), None)
    if size and x and x.get('chat'):
        out.append('ROOM, worked out, %s at %.3g GB, %g GB a chat of %d tokens:' % (m['name'], size, x['chat'], first.TOKENS))
        for name, gb in (('one card (the larger)', max(one['gb'], two['gb']) - size - first.HELD), ('the two', one['gb'] + two['gb'] - size - 2 * first.HELD)):
            tokens = max(gb, 0) / x['chat'] * first.TOKENS
            out.append('   %s: %s' % (name, '%.3g GB for chats: one chat of up to %d thousand tokens, or eight of %d thousand each' % (gb, tokens / 1000, tokens / 8000) if gb > 0 else 'the file does not fit'))
    else:
        out.append('ROOM: the file of %s or what a chat of it takes is not recorded; the two cards hold %g GB together.' % (m['name'], one['gb'] + two['gb']))
    said = [r for r in engine.pairs(a) if r.get('on')]
    if said:
        out.append('SPEED, what a split did where it was measured (%s only; other pairs: not measured):' % ' and '.join(a.kinds.get(k, k) for k in said[0]['on']))
        out += ['   %s: %g times, against %s' % (r['job'], r['value'], r['against']) for r in said]
    else:
        out.append('SPEED: no split is recorded as measured.')
    return out


def as_one(o, a):
    """a model no one card holds: first, all the cards of the house as one pool, which part on which card, and what that would write"""
    m = which_model(o, a)
    d = fits.pool(a, m['id'])
    if not d:
        return []
    p, on = d['pack'], d['cards']
    out = ['ALL THE CARDS AS ONE: %s, %s, %.3g GB. Worked out, no engine\'s overhead in it.' % (m['name'], fits.short(p, m), p.get('gb') or p['always'] + p['picked']),
           'No one card holds it. These %d hold %.3g GB; it needs %.3g GB on cards: %s' % (len(on), sum(d['room']), d['held'] + p['picked'], 'all of it fits' if d['over'] <= 0 else '%.3g GB stay in memory' % d['over'])]
    if not d['map']:
        out.append('Which experts go on which card needs a count of picks per expert, and none is written down. Play the model once with the engine writing its counts (NInfer: --expert-profile-out FILE), then: %srecord models id=%s picks=FILE' % (SAY, m['id']))
    else:
        for i, (c, share) in enumerate(zip(on, d['share'])):
            what = 'what every step reads, the K/V, and the busiest experts' if not i else 'experts only' + (', the rarest' if i == len(on) - 1 else '')
            out.append('   %-28s %5.1f %% of picks: %s%s' % (c['name'], 100 * share, what, ' (%s)' % c['free_note'] if c.get('free_note') else ''))
        r = d['rest']
        out.append('   %-28s %5.1f %% of picks: %d experts, %.3g GB' % ('left in memory', 100 * r['share'], r['experts'], r['gb']))
        said = ['%s to %s %s' % (on[0]['box'], c['box'], '%g ms (%s)' % (w['rtt_ms'], w['how']) if w and w.get('rtt_ms') else 'round trip not measured')
                for c, w, share in zip(on[1:], d['wires'][1:], d['share'][1:]) if share and c.get('box') != on[0].get('box')]
        out.append('Round trips: ' + ('; '.join(said) or 'none, one box holds them'))
        for hop, one, eight in d['speed']:
            out.append('   writing ALONE, a sum, no engine cost and no reading (no promise)%s: %.3g tok/s for one agent, %.3g for eight together' % (', IF a round trip were %g ms' % hop if hop else '', one, eight))
            out += ['      eight together: ' + x for x in (by_misses(a, eight, j) for j in ('writing only', 'agent work')) if x]
    out += [x for x in (d['measured'], d['note']) if x]
    if d['other']:
        out.append('Not in it: %s (another maker; no engine of ours splits across makers but llama.cpp).' % ', '.join(c['name'] for c in d['other']))
    return out + ['']


def what_fits(o, a):
    o.model = o.model or o.name
    if o.model and not o.json and not o.file and not of_the_list(o, a) and which_model(o, a).get('judged'):   # what it was good for stands above how fast it could be
        print(which_model(o, a)['judged'] + '\n')
    if not o.card:
        if o.model and not o.json and not o.file and not of_the_list(o, a):
            print('\n'.join(as_one(o, a)), end='')
        listed = None if o.json or o.file or not o.model or a.meta.get('reader') else of_the_list(o, a)
        mine = listed and first.mine(a)
        if mine and mine.get('gb'):   # who has said which card is theirs is answered for it first
            memory, whose = beside(o, a, mine)
            print('\n'.join(first.table(a, next(x for x in first.shelf()['models'] if x['name'] == listed['name']), mine, memory, whose)) + '\n\nOn other cards:')
        return which_card(o, a)
    o.card = ', '.join(o.card)
    card, *plus = [one_card(o, a, x, 'fits') for x in re.split(r'\s*[,+]\s*', o.card.strip()) if x]
    if o.boxes == 2 and len(plus) == 1 and card.get('box') and plus[0].get('box') and card['box'] != plus[0]['box']:
        print('\n'.join(split(o, a, card, plus[0])))
        return 0
    d = room(o)
    m = None if o.file or plus else of_the_list(o, a)
    m = m and next(x for x in (d or first.shelf())['models'] if x['name'] == m['name'])
    if m or first.begun(a) and not o.model and not o.file:   # nothing of one's own to answer from yet: the list start and pick answer from
        memory, whose = beside(o, a, card)
        if o.json:
            print(json.dumps(first.files(a, m, card, memory, d) if m else first.pick(a, card, memory, 99, d), ensure_ascii=False, indent=1, default=str))
        else:
            print('\n'.join(first.table(a, m, card, memory, whose, d) if m else first.told(a, card, memory, SAY, whose, 99, d)))
        return 0
    if not o.model and not o.file and card.get('ours'):
        q = fits.picture(a, card)
        if o.json or not q:
            print(json.dumps(q, ensure_ascii=False, indent=1) if q else 'no exam of a file that runs here is recorded')
            return 0
        print('%s, one chat, writing, tok/s; %s (after the bar: by the problems\' own rules)' % (card['name'], q['exam']))
        span = lambda v: '-'.join(str(x) for x in dict.fromkeys(v))
        for d in q['dots'] + q['bare']:
            print('%8s %-14s %-16s %s, %s%s' % (('' if d['how'] == 'measured' else '~') + num(d['value']), '' if d['how'] == 'measured' else '%s to %s' % (num(d['low']), num(d['high'])) if d.get('low') else 'worked out',
                                              span(d['right']) + '/%d' % q['of'] + (' | ' + span(d['own']) if d.get('own') else '') if d.get('right') else 'no exam', d['model'], d['name'], '  <- leads' if d.get('leads') and d.get('right') else ''))
        return 0
    if o.cards < 1 or o.boxes < 1 or o.boxes > o.cards:
        raise record.Refused('--cards: one or more; --boxes: no more than the cards')
    if plus and (o.cards > 1 or not all(c.get('gb') for c in [card] + plus)):
        raise record.Refused('cards of several kinds are named one by one, each with a size: --card "RTX 3090, RTX 3090, GTX 1080 Ti"')
    m, keep = which_model(o, a), fits.KEEP
    if o.context:
        x = next((x for x in d['models'] if engine.same_model(x['name'], m['name'])), None)
        if not x:
            raise record.Refused('how much of a card a chat of %s takes is not known here: ask without --context' % m['name'])
        keep = max(keep, x['chat'] + first.HELD + first.SPARE)
    plus = sorted(plus + [card], key=lambda c: -(c.get('gb_s') or 0)) if plus else []
    card, plus = (plus[0], plus[1:]) if plus else (card, plus)   # what is read most lies on the fastest
    mem = fits.memories(a)
    memory = next((x for x in mem if x['gb'] >= o.memory), mem[-1]) if o.memory else fits.own(a, card) or mem[0]
    memory = dict(memory, gb=o.memory or memory['gb'], gb_s=o.memory_speed or memory['gb_s'], of=None if o.memory_speed else memory['of'])
    d = fits.answers(a, m['id'], card, memory, o.cards, o.boxes, keep, plus)
    if o.json:
        print(json.dumps(dict(d, card=card, plus=plus, memory=memory, model=m, answers=[dict(f, trust=fits.trust(a, f['how'])) for f in d['answers']]), ensure_ascii=False, indent=1, default=str))
        return 0
    alone = card.get('shared') and not plus and o.cards == 1
    print('%s, %s' % (first.about(card, memory), m['name']) if alone else '%s%s, %g GB of memory read at %g GB/s%s, %s' % ('%d times ' % o.cards if o.cards > 1 else '', ' and '.join(c['name'] for c in [card] + plus), memory['gb'], memory['gb_s'], ' as in ' + memory['of'] if memory['of'] else ' (assumed)' if not o.memory_speed else '', m['name']))
    if o.context:
        print('Room for %d chat%s of %d tokens: %.3g GB of the card, as llama.cpp keeps them.' % (o.agents or 1, 's'[:(o.agents or 1) != 1], o.context, keep))
    for f in d['answers']:
        p, off = f['pack'], f['z']['off'] or 0
        guess = first.by_size(o.file, card, memory) if o.file and f['how'] == 'maker' and o.cards == 1 and not plus else None
        print('%s: %s' % ('worked out from its size' if guess else ', '.join(f['roles']), fits.short(p, m)))
        if guess:
            print('    one chat, writing: about %s tok/s, likely between %s and %s' % tuple(num(float('%.2g' % guess[k])) for k in ('value', 'low', 'high')))
            print('    That is for a model read whole for each word. A mixture of experts reads a part of its file and is quicker. Speeds worked out this way were off by %.2g times at the middle, 8 of 10 inside %.2g times (%d checked).' % (guess['far']['middle'], guess['far']['most'], guess['far']['n']))
            print('    lies: all of it on the card' if card.get('gb') else '    lies: in main memory')
            continue
        print('    one chat, writing: %s%s tok/s%s' % ({'measured': '', 'maker': 'under '}.get(f['how'], 'about '), '%.3g' % f['value'], ', likely between %s and %s' % tuple(num(float('%.2g' % f[k])) for k in ('low', 'high')) if f.get('low') else ''))
        if f['alone']:
            print('    one chat at work: %s' % speed(a, f['alone']))
        print('    several: %s' % (speed(a, f['crowd']) if f['crowd'] else 'no: ' + speed(a, f['thin']) if f['thin'] else 'not measured here') + (', and as much again on each other card' if f['copies'] > 1 else ''))
        job, at = f['many']
        if at:
            print('    all of them together, by how many: %s tok/s (%s)' % (', '.join('%d: %s' % (n, num(r['value'])) for n, r in at.items()), a.job_words.get(job, job)))
        if o.agents and o.agents > 1:
            print('    ' + for_so_many(a, at, o.agents, job, off > 0))
        if f['size']:
            print('    lies: %s%s%s' % (' and '.join('%.3g GB %s' % x for x in ((f['size'] - off, 'on the card'), (off, 'in memory')) if x[0] > .05), ', a lookup table of %.3g GB in main memory' % p['table'] if p.get('table') else '', ', a close fit' if f['z']['tight'] else ''))
        done = engine.newest([r for r in a.rows['runs'].values() if r.get('unit') == 's/task' and r.get('value') and r.get('pack') == p.get('id') and not r.get('set_aside') and a.rows['cards'].get(r.get('card'), {}).get('kind') == card.get('kind')])
        if done:
            print('    one task done: %s s, %s (measured %s)' % (num(done[0]['value']), done[0]['job'], str(done[0].get('when'))[:10]))
        for e in p.get('exams') or []:
            span = lambda v: '%d to %d' % tuple(v) if v[0] != v[1] else v[0]
            print('    exam: %s of %d, %s%s' % (span(e['right']), e['of'], e['set'], "; %s by the problems' own rules%s" % (
                span(e['own']), ' (%d of %d runs kept their programs)' % tuple(e['judged']) if e.get('judged') and e['judged'][0] < e['judged'][1] else '') if e.get('own') else ''))
        print('    ' + fits.trust(a, f['how']) + (' The run: %s (%s), %s' % (speed(a, f['near']), cut(f['near'].get('recipe') or f['near'].get('what'), 90), '; '.join(p['text'] for p in f['near'].get('proof') or []) or 'no proof named') if f['near'] else ''))
    if not d['answers']:
        print('No file of this model fits here.')
    house(a, 'fits')
    if d['more']:
        print('With %d GB more memory %s fits too.' % (d['more']['gb'], fits.short(d['more']['pack'], m)))
    return 0


def queue(a):
    """each card of ours with what is said to run on it, is held for it this week or is booked -> [card, [line]]; a card with none waits for a try"""
    rows, booked = [r for r in engine.next_(a, record.today())['rows'] if r['running'] or r['taken']], a.booked()
    out = []
    for c in a.rows['cards'].values():
        if a.ours(c) and not c.get('quiet') and not c.get('thing') and c['kind'] != 'none':
            out.append([c, [x['line'] for x in booked if x['card'] == c['id']] + ['%s%s' % ('runs: ' if r['running'] else 'held by %s until %s: ' % (r['who'], r['by']), cut((r.get('do') or r.get('plain') or r['what']).rstrip('.'), 90)) for r in rows if c['kind'] in engine.cards_of(r)]])
    return out


def queued(a, kind=None):
    """each card with what runs on it; an idle one names what to take up: the first change carried to it, else its first open try"""
    got = engine.advise(a, record.today())
    for c, said in queue(a):
        if not kind or c['kind'] == kind:
            first_ = [r for r in got['ideas'] if r.get('word') == 'carry' and c['kind'] in engine.cards_of(r)] + [r for r in got['rows'] if c['kind'] in engine.cards_of(r)]
            next_one = 'nothing runs; first: %s (%s)' % (cut(first_[0].get('do') or first_[0].get('plain') or first_[0]['what'], 90), (first_[0].get('from') or first_[0]['id']).split('/')[-1]) if first_ else None
            said = [x.replace('NOTHING QUEUED', next_one or 'NOTHING QUEUED') for x in said]   # of two cards of a kind, the one without a round
            print('%s: %s' % (c['name'], '; '.join(said) or next_one or 'NOTHING QUEUED'))


def carried(a, ideas, n):
    """what was kept on another card and no line of this one answers"""
    out = ['CARRIED, not answered on %s:' % a.kinds.get(ideas[0]['cards'][0], ideas[0]['cards'][0])]
    for r in ideas[:n]:
        f = a.rows['levers'][r['from']]
        out.append('   %s (%s)%s' % (cut(r['do'], 130), r['from'].split('/')[-1], ', there %s' % gain(f) if gain(f) else ''))
    if len(ideas) > n:
        out.append('   %d more: next --json lists them' % (len(ideas) - n))
    out.append('   A line with from=ID answers one: a try, or state=closed with why it does not apply or is there already')
    return out


def share(x):
    return '%s, %.0f %% of %s' % ('%.3g for %s' % (x['run']['value'], x['part'].split('for ')[-1]) if x['agents'] else '%.4g' % x['run']['value'], 100 * x['share'], num(float('%.3g' % x['top'])))


def distance(a, kind):
    """how far the card is from what it could do, and which of our cards is furthest behind, in lines; [] for a page, a text: no card at all"""
    got = engine.room(a, kind)
    if not got and not engine.where(a, kind) and all(c.get('gb') is None for c in a.rows['cards'].values() if c['kind'] == kind):
        return []
    writes, reads = [x for x in got if x['agents']], [x for x in got if not x['agents']]
    mine = [r for r in a.rows['runs'].values() if (a.rows['cards'].get(r.get('card')) or {}).get('kind') == kind and not r.get('set_aside') and r.get('value')]
    guess = [r for r in mine if r.get('drafts') and r.get('agents') and r['unit'] == 'tok/s' and (r['job'] in getattr(a, 'writes', ()) or r.get('gb')) and r.get('ended') != 'heat']
    ahead = {n: max((r for r in guess if r['agents'] == n), key=lambda r: r['value']) for n in sorted({1, 4} & {r['agents'] for r in guess})}
    says = ['writes ' + '; '.join(map(share, writes)) + ' tok/s its memory allows'] if writes else []
    says += ['With words guessed ahead it wrote ' + ', '.join('%s for %s' % (num(r['value']), NUMBERS.get(n, n)) for n, r in ahead.items())] if ahead else []
    says += ['Reads prompts at ' + share(reads[0]) + ' tok/s its arithmetic allows'] if reads else []
    out = ['HOW FAR, %s: %s.' % (a.kinds.get(kind, kind), '. '.join(says) or 'nobody can say: that needs the speed of its memory (gb_s of the card) and a run that names the size of its file (gb)')]
    line = engine.behind(a)
    if len(line) > 1:
        out.append('   furthest behind of our cards: ' + ', '.join('%s %.0f %% (%s writing)' % (a.kinds.get(k, k), 100 * s, NUMBERS.get(n, n)) for k, s, n in line))
    return out


def ended(r, n=110):
    """a try that is over, in one line: when, what, how it came out and why"""
    why = r.get('why') or r.get('note')
    return '%s, %s: %s%s%s' % (str(r.get('when') or 'undated')[:10], r.get('word') or r['state'], cut(r.get('plain') or r['what'], n), ' (%s)' % gain(r) if gain(r) else '', '. ' + cut(why, n) if why else '')


def before(a, kind, words, n=10):
    """what the one who writes a forecast is told, in lines: what was tried on this card, the most alike first, and last whether the change itself stands there with its end. It stops nobody"""
    stands, near = engine.before(a, kind, words, n)
    where = lambda r: '' if kind in engine.cards_of(r) else ' (on %s)' % '/'.join(engine.cards_of(r))
    out = ['TRIED ON %s, the most alike first:' % str(a.kinds.get(kind, kind)).upper()] + ['   %s%s (%s)' % (ended(r, 90), where(r), r['id'].split('/')[-1]) for r in near] if near else []
    return out + ['THIS STANDS IN THE RECORD ALREADY: %s, %s, %s%s: %s. "%sshow %s" says why.' % (k, str(r.get('when') or 'undated')[:10], r.get('word') or r['state'], where(r), cut(r.get('plain') or r['what'], 110), SAY, r['id'].split('/')[-1]) for k, r in stands[:3]]


def spent(a, kind, goal, most=8):
    """where the time of a card goes, part by part, the part furthest over its floor first, and what was tried on each"""
    parted = engine.where(a, kind)
    if not parted:
        return ['WHERE THE TIME GOES: no breakdown is on record. Read one step part by part first: it says which change is worth a day.', '   ' + SAY + 'record runs card=... job="A writing step" value=17 unit=ms parts=\'[{"what": "attention", "value": 3, "floor": 1}]\'']
    mine = [r for r in a.rows['runs'].values() if (a.rows['cards'].get(r.get('card')) or {}).get('kind') == kind and r.get('agents') and r['unit'] == 'tok/s' and not r.get('set_aside')]
    newest, out, told = max((r['when'] for r in mine), default=''), [], set()
    for r in parted:
        own = a.rows['cards'][r['card']]['kind']
        out.append('WHERE THE TIME GOES, %s%s, %s, all %s %s%s; %s' % (r['job'][:1].lower() + r['job'][1:], '' if own == kind else ' (read on %s, which takes the same kernels)' % a.kinds.get(own, own), r['when'], num(r['value']), r['unit'],
                   '. Its newest speeds are of %s: read it again' % newest if r['unit'] != '%' and newest > r['when'] else '', '; '.join(p['text'] for p in r.get('proof') or [])))
        parts = sorted(r['parts'], key=lambda p: -(engine.over(p) if engine.over(p) is not None else p['value'] / 1e6))
        for p in parts[:most]:
            out.append('   %s %s, %s%s' % (p['what'], num(p['value']), 'floor %s: %s over it' % (num(p['floor']), num(round(engine.over(p), 3))) if p.get('floor') is not None else 'floor not known', ', %d launches' % p['times'] if p.get('times') else ''))
            for x in engine.tried(a, kind, goal, p['what']) if r['unit'] != '%' else []:
                if x['id'] not in told:
                    told.add(x['id'])
                    out.append('      tried there, ' + ended(x))
        if len(parts) > most:
            out.append('   and %d smaller parts, %s together' % (len(parts) - most, num(sum(p['value'] for p in parts[most:]))))
    return out


def programs(a, kind):
    """the programs others made for this chip, one a line"""
    out = []
    for d in engine.engines(a, kind):
        t = d.get('theirs') or {}
        out.append('   %s: %s%s %s' % (d['what'], cut((d.get('note') or '').rstrip('.') + '. ', 260), ' Its makers write %s %s for %s on %s%s.' % (num(t['value']), t['unit'], NUMBERS.get(t.get('agents'), t.get('agents')), t.get('on') or a.kinds.get(t.get('card')),
                   ', we %s there' % num(d['ours']) if d['ours'] else '') if t.get('value') else '', d['url']))
    return ['PROGRAMS OF OTHERS FOR THIS CHIP:'] + out if out else []


def cameout(a, kind, goal):
    """how like tries were forecast and came out"""
    out = ['   said %s, came %s%s: %s%s' % (said(f), num(f['measured']), '' if engine.held(f) else ', outside', cut(f['what'], 110), '. ' + cut(f['missed'], 110) if f.get('missed') else '') for f in engine.outcomes(a, kind, goal)]
    return ['HOW FORECASTS OF CHANGES HERE CAME OUT, the newest first:'] + out if out else []


def worked(a, ideas, n):
    """what paid on another card and was never tried here: no advice, the last thing said"""
    out = []
    for r in ideas[:n]:
        f = a.rows['levers'][r['from']]
        out.append('   %s on %s: %s (%s)' % (gain(f), '/'.join(engine.cards_of(f)), cut(f.get('plain') or f['what'], 130), r['from'].split('/')[-1]))
    return ['WORKED ELSEWHERE, and no such change was tried on %s:' % '/'.join(ideas[0]['cards'])] + out if out else []


ASKED = '''Name three trials that would make this card faster, the best first. No trial that was done already. For each one: what you change, and where in the code or the settings; which part of the time it takes away; your forecast, a number with a low and a high end; how many minutes of the card it takes; and which result would make you drop it.'''
BRIEF = 1500   # words


def brief(a, kind, goal, today):
    """one text for an agent that is to propose: what the record knows of a card, and the question. The proposing is the reader's: a record of past tries holds no new one"""
    n = engine.advise(a, today, kind, goal)
    fits = lambda r: kind in engine.cards_of(r) and r.get('goal') == goal
    now = [s for b in engine.best(a) if b['card']['kind'] == kind for s in b['now']]
    done = [r for r in engine.newest(a.rows['levers'].values()) if r['state'] in engine.SETTLED and fits(r) and r.get('when')]
    done.sort(key=lambda r: r['when'], reverse=True)
    opened = ['   %s%s' % (cut(r.get('plain') or r['what'], 130), ', said ' + said(r['forecast']) if r.get('forecast') else '') for r in n['held'] + n['rows']]
    hand = ['   %s%s' % (cut(r.get('plain') or r['what'], 130), ', ' + r['gives'] if r.get('gives') else '') for r in n['hand']]
    head = ['What our record knows of the %s, for %s, on %s. A floor is the least a part can take on this card.' % (a.kinds.get(kind, kind), str(a.goals.get(goal, goal)).lower(), today)]
    blocks = lambda k: [head, distance(a, kind), ['RUNS NOW:'] + ['   ' + cut(s['what'], 200) for s in now[:3]] if now else [], spent(a, kind, goal, k), programs(a, kind),
                        ['TRIED HERE LAST, what was kept and what was dropped:'] + ['   ' + ended(r) for r in done[:k + 2]] if done else [], ['PLAYED BY SOMEBODY NOW:'] + hand[:k // 2] if hand else [],
                        ['WRITTEN DOWN AND NOT TRIED:'] + opened[:k] if opened else [], cameout(a, kind, goal), worked(a, [r for r in n['ideas'] if r.get('word') != 'carry'] or n['ideas'], 3), ['', ASKED]]
    for k in range(10, 1, -1):   # as much of each as the length allows
        text = '\n'.join('\n'.join(b) for b in blocks(k) if b)
        if len(text.split()) <= BRIEF:
            break
    return text


NUMBERS = {1: 'one', 2: 'two', 4: 'four', 8: 'eight'}


def trial(a, r, i):
    """one try, as a climber needs it: what to do, what it should give and how sure that is, how long it holds the card, and what was closed near it"""
    f, u = r['forecast'], r['trust']
    print('%d. %s' % (i, (r.get('do') or r.get('plain') or cut(r['what'], 160)).rstrip('.') + '.'))
    src = next((x for i, x in a.rows['levers'].items() if i.split('/')[-1] == str(r.get('from') or '').split('/')[-1]), None)
    if src:
        print('   carry from %s, %s: %s' % ('/'.join(engine.cards_of(src)), src['id'].split('/')[-1], cut(src.get('plain') or src['what'], 110)))
    if r.get('quiet'):
        print('   SAID TO BE RUNNING, no word for %d days' % r['quiet'])
    if r.get('do') and r.get('plain'):
        print('   so far: ' + r['plain'])
    if (r.get('do') or r.get('plain')) and r['what'] not in (r.get('do'), r.get('plain')):
        print('   what: ' + cut(r['what'], 170))
    ours = f and f['unit'] == 'tok/s' and engine.crowded(a, f) and by_misses(a, f['value'], str(f.get('job')).lower())
    print('   gives: %s' % ('%s, said %s%s' % (ours or said(f), f['when'][:10], ', of: ' + cut(f['what'], 70) if f.get('what') and f['what'] != r['what'] else '') if f else 'no forecast is written. ' + r['because']))
    if r['timed'] or r['cost']:
        print('   costs: ' + '; '.join(x for x in ('%g minutes of the card%s' % (r['minutes'], '' if r['timed'] == 'own' else ', as a rule') if r['timed'] else '', r['cost']) if x))
    print('   ' + u if not f else '   why: %s\n   %s' % (r['because'], u))
    if r.get('bar'):
        print('   kept when: ' + cut(r['bar'], 160))
    near = engine.ended(a, r)
    for x in near or [x for x in [engine.lately_ended(a, r)] if x]:
        print('   %s, %s: %s (%s)%s' % ('closed near it' if near else 'last one closed of its kind', str(x.get('when') or 'undated')[:10], cut(x.get('plain') or x['what'], 110), x['id'].split('/')[-1], '. ' + cut(x.get('why') or x.get('note'), 150) if x.get('why') or x.get('note') else ''))
    print('   %s, %s, open since %s, %s' % ('/'.join(engine.cards_of(r)) or 'any card', a.goals.get(r['goal'], r['goal']), str(r.get('when') or 'an unknown day')[:10], r['id'].split('/')[-1]))


HAND = 5   # so many of the tries that others hold are told


def carries(a, card, rows):
    """the open tries of this card that were taken over from another card or engine, all of them, the newest first: what each was worth there, and in its own words why it may differ here"""
    of = {i.split('/')[-1]: x for i, x in a.rows['levers'].items()}
    out = ['CARRIES to %s from other cards and engines:' % a.kinds.get(card, card)]
    for r in sorted(rows, key=lambda r: str(r.get('when') or ''), reverse=True):
        src = of.get(str(r['from']).split('/')[-1])
        there = ', from %s%s' % ('/'.join(a.kinds.get(k, k) for k in engine.cards_of(src)) or 'another try', ', there %s' % gain(src) if gain(src) else '') if src else ''
        out.append('   %s (%s%s)' % (cut(r.get('plain') or r['what'], 110), r['id'].split('/')[-1], there))
        out.append('      ' + cut(r['what'], 330))
    return out


def what_next(o, a):
    """one call of a climber: three tries for this card and goal, each with its forecast, its minutes and what is closed near it"""
    words = ' '.join(o.words)
    if o.brief:
        if not o.card:
            raise record.Refused('--brief is about one card: --card KIND')
        print(brief(a, o.card, o.goal or ('speed' if 'speed' in a.goals else next(iter(a.goals))), record.today()))
        return 0
    n = engine.advise(a, record.today(), o.card, o.goal, words)
    rows, ideas, silent = n['rows'], n['ideas'], n['silent']
    held = engine.measured(a, o.card, 1) if o.card and hard(a) else []
    on = set(engine.brakes({'what': held[0][2]})) if held else set()
    if on:   # what holds this card back was measured: the lines that work on it stand first
        rows, ideas = (sorted(x, key=lambda r: not on & set(engine.brakes(r))) for x in (rows, ideas))
    carry = [r for r in ideas if r.get('word') == 'carry']
    if o.json:
        print(json.dumps({**({'far': engine.room(a, o.card), 'behind': engine.behind(a), 'where': engine.where(a, o.card), 'programs': engine.engines(a, o.card)} if o.card else {}), 'rows': (n['held'] + rows)[:max(o.n, 10)], 'together': engine.together(rows), 'ideas': ideas[:max(o.n, 10)], 'silent': [r['id'] for r in silent], 'hand': [{k: v for k, v in r.items() if k[0] != '_'} for r in n['hand']], 'queue': {c['id']: said for c, said in queue(a)}}, ensure_ascii=False, indent=1, default=str))
        return 0
    if not (o.card or o.goal or words) and len(rows) > 12 and len({k for r in rows for k in engine.cards_of(r)}) > 1:
        print('Which card, and for what? For instance: %snext --card %s --goal %s' % (SAY, *max({(c, r['goal']) for r in rows for c in engine.cards_of(r) if r['goal']}, key=lambda k: sum(k[0] in engine.cards_of(r) and k[1] == r['goal'] for r in rows))))
        for k in sorted({k for r in rows for k in engine.cards_of(r)}, key=lambda k: -sum(k in engine.cards_of(r) for r in rows)):
            print('  --card %-8s %s' % (k, ', '.join('%s %d' % (g, m) for g in a.goals if (m := sum(k in engine.cards_of(r) and r['goal'] == g for r in rows)))))
        line = engine.behind(a)
        if len(line) > 1:
            print('Furthest from what its memory allows: ' + ', '.join('%s %.0f %%' % (a.kinds.get(k, k), 100 * s) for k, s, _ in line[:3]))
        queued(a)
        if unused(a):
            print('\n'.join(unused(a)))
        return 0
    if words:
        print('Your idea: ' + words)
        if n['unknown']:
            print('   no line of the record holds %s' % ' or '.join('"%s"' % w for w in n['unknown']))
        for r in n['ended'] + n['open']:
            print('   %s, %s: %s (%s)%s' % (r.get('word') or r['state'], str(r.get('when') or 'undated')[:10], cut(r.get('plain') or r['what'], 110), r['id'].split('/')[-1], '. ' + cut(r.get('why') or r.get('note'), 150) if r['state'] == 'closed' and (r.get('why') or r.get('note')) else ''))
        print('   Not written down yet? One line before it runs: ' + SAY + 'record changes what=%s plain="..." goal=%s means=%s%s' % (shlex.quote(words), o.goal or '|'.join(a.goals), '|'.join(a.means), ' cards=\'["%s"]\'' % o.card if o.card else ''))
    if o.card and o.goal in (None, 'speed'):
        print('\n'.join(distance(a, o.card) + spent(a, o.card, 'speed') + programs(a, o.card)))
    for r in n['hand'][:HAND] if o.card or o.goal or words else []:   # what others froze a forecast for: nobody has to write it into the record, and nobody plays it a second time
        print('IN HAND%s: %s%s%s\n   %s' % (' of ' + r['held'] if r.get('held') else '', cut(r.get('plain') or r['what'], 150), ', ' + r['gives'] if r.get('gives') else '',
              ', in the queue, %g minutes' % r['minutes'] if r.get('queued') else ', about %g minutes' % r['minutes'] if r.get('minutes') else '', 'forecast frozen %s: %s' % (r['at'][:16].replace('T', ' '), r['proof'][0]['text'])))
    if len(n['hand']) > HAND and (o.card or o.goal or words):
        print('%d more in hand: next --json lists them' % (len(n['hand']) - HAND))
    taken_over = [r for r in rows if r.get('from')] if o.card else []
    if taken_over:
        rows = [r for r in rows if not r.get('from')]
    if rows and o.card:
        print('WRITTEN DOWN AND STILL OPEN:')
    for i, r in enumerate(rows[:o.n], 1):
        trial(a, r, i)
    if len(rows) > o.n:
        print('%d more: -n %d' % (len(rows) - o.n, len(rows)))
    if hard(a) and (a.meta.get('reader') or carry or any(said for _, said in queue(a))):
        queued(a, o.card)
    for t in engine.together(rows)[:1]:
        print('TOGETHER FIRST, on %s: %s + %s\n    no result of the two in one run is recorded; take them apart afterwards\n    %s' % (a.kinds.get(t['cards'][0], t['cards'][0]), *t['do'], ', '.join(i.split('/')[-1] for i in t['ids'])))
    if o.card and hard(a) and o.goal in (None, 'speed'):
        for day, of, what, i in engine.measured(a, o.card):
            print('BRAKE, measured %s, %s: %s%s' % (str(day)[:10], of or 'no model named', cut(what, 130), ' (%s)' % i.split('/')[-1] if i else ''))
        if not engine.measured(a, o.card):
            print('BRAKE not measured on %s: the cheapest look is a trace of one step.' % a.kinds.get(o.card, o.card))
    for d, r in engine.others(a, o.card) if o.card else []:
        t = d['theirs']
        print('OTHERS: %s %s %s for %s with %s on %s (%s); ours: %s%s.' % (d['what'], num(t['value']), t.get('unit'), NUMBERS.get(t.get('agents') or 1, t.get('agents')), t['model'], a.kinds.get(o.card, o.card), d['url'],
                                                                     num(r['value']), ' of %s' % str(r['when'])[:10] if r.get('when') else ''))
    if carry and o.card:
        print('\n'.join(carried(a, carry, o.n)))
    if taken_over:
        print('\n'.join(carries(a, o.card, taken_over)))
    rest = [r for r in ideas if r.get('word') != 'carry']
    if rest:
        print('\n'.join(worked(a, rest, 3 if len(rows) < o.n else 1)))
    if o.card and o.goal in (None, 'speed'):
        print('A record holds no new idea. For an agent that has the code: %snext --card %s --brief' % (SAY, o.card))
    if not rows and not taken_over and not ideas and not silent and not n['held']:
        print('No change is written down%s.' % (' that fits this choice' if o.card or o.goal else ' yet') + ('\n' + then(a) if then(a) else ' Write down one change you could try: ' + TRY % ('Bigger batches', next(iter(a.goals)), next(iter(a.means)))))
    if o.card and unused(a, o.card):
        print('\n'.join(unused(a, o.card)))
    if silent:
        print('%d open changes have no word for over %d days: take one up or close it (next --json lists them)' % (len(silent), engine.QUIET_DAYS))
    if not rows:
        house(a, 'try')
    if agents.hint(SAY) and not a.meta.get('reader'):
        print(agents.hint(SAY))
    return 0


def ask(o, a):
    fits = lambda r: (not o.card or o.card in engine.cards_of(r) or not engine.cards_of(r) and not a.meta.get('reader')) and (not getattr(o, 'goal', None) or r.get('goal') == o.goal or r.get('for') == o.goal)
    if o.card:
        o.card = kind_of(a, o.card)
    if o.cmd == 'best':
        rows = [b for b in engine.best(a) if not o.card or b['card']['kind'] == o.card]
        if not rows and not o.json:
            print(then(a))
        if o.json:
            print(json.dumps(rows, ensure_ascii=False, indent=1, default=str))
            return 0
        for b in rows:
            h = b['heads'][0] if b['heads'] else None
            print('%s\n    best ever: %s' % (b['card']['name'], '%s. %s' % (speed(a, h), ', '.join(x for x in (h.get('model') or cut(h.get('recipe'), 60), h['when']) if x)) if h else 'no number with its job and its agents is recorded'))
            for k, r in b['beside'].items():
                print('    %s: %s, %s' % ({'writes': 'when it only writes', 'ceiling': 'ceiling, worked out'}[k], speed(a, r), r['when']))
            for s in b['now']:
                print('    runs now: %s, since %s%s' % (cut(s['what'], 160), s['since'], '; ' + speed(a, s['at']) if s['at'] else ''))
            if not b['now'] and not b['card'].get('thing'):
                print('    runs now: not written down')
            if h:
                print('    proof of the best: ' + '; '.join(p['text'] for p in h['proof']))
            for r in b['heads'][1:] if not o.card else []:
                print('    ' + speed(a, r) + ', ' + r['when'])
            if b['after']:
                print('    kept on this kind of card since: %d, of them without a number: %d' % (len(b['after']), len(b['bare'])))
            if not o.card:
                continue
            for r in b['runs']:
                print('    %s: %s  (%s)\n        proof: %s' % (r['when'], speed(a, r), cut(r.get('recipe') or r.get('what'), 90), '; '.join(p['text'] for p in r['proof'])))
        house(a, 'card')
        return 0
    if o.cmd == 'next':
        return what_next(o, a)
    if o.cmd == 'models':
        got = [(m, [r for r in rs if fits(r)]) for m, rs in engine.models(a) if not o.name or o.name.lower() in (m['id'].split('/')[-1].lower(), m['id'].split('/')[-1][2:].lower()) or o.name.lower() in m['name'].lower()]
        got = [(m, rs) for m, rs in got if rs or not o.card and not o.goal]
        if o.json:
            print(json.dumps([dict(m, recipes=[dict(r, far=far) for r, far in engine.descent(rs)] if o.name else len(rs), packs=engine.packs(a, m['id'])) for m, rs in got], ensure_ascii=False, indent=1, default=str))
            return 0
        for m, rs in got:
            files = engine.packs(a, m['id'])
            print('%s (%s): %d recipe%s, %d with something left to try; it comes in %d file%s' % (m['name'], m['id'].split('/')[-1], len(rs), 's'[:len(rs) != 1], sum(r['state'] in record.LEFT for r in rs), len(files), 's'[:len(files) != 1]))
            for r, far in engine.descent(rs) if o.name else []:
                print('%s%s: %s | %s' % ('  ' * (far + 1), record.STANDS[r['state']], cut(r['what'], 110), r['id'].split('/')[-1]))
            for p in files if o.name else []:
                print('  file: %s, %s. Quality: %s. Fastest: %s' % (p['name'], '%g GB' % p['gb'] if p.get('gb') else 'size not said', cut(p.get('quality') or 'not measured', 90), cut(p.get('speed') or 'not measured', 90)))
        if not got:
            print('no recipe fits' if a.rows['models'] else 'no model is named yet: %srecord models name="My model"' % SAY)
        return 0
    if o.cmd == 'forecasts':
        d = engine.forecasts(a)
        if o.json:
            print(json.dumps(d, ensure_ascii=False, indent=1, default=str))
            return 0
        for u in d['kinds']:
            print('%s\n    %s' % (a.means[u['means']], u['text']))
        if d['lately']:
            print('With a result%s, speeds by the maker of the card, the worst first:' % (' since %s' % d['lately']['since'] if d['lately']['since'] else ''))
            for g in d['lately']['by']:
                print('    %s: %d of %d inside' % (g['name'], g['inside'], g['n']))
                for f in g['missed']:
                    print('        %s, measured %s: %s\n            %s' % (said(f), num(f['measured']), cut(f['what'], 100), f.get('missed') or 'no cause is written down'))
        for i in d['waiting']:
            f = a.rows['forecasts'][i]
            print('waits: %s, said %s: %s\n    %s | %s' % (said(f), f['when'][:10], cut(f['what'], 120), i.split('/')[-1], f['lever'].split('/')[-1]))
        print('%d numbers said in all, %d of %d with a result inside their range' % (d['n'], d['inside'], d['scored']))
        house(a, 'forecasts')
        return 0
    rows = [r for r in (engine.last(a) if o.cmd == 'last' else engine.closed(a)) if fits(r)]
    if o.json:
        print(json.dumps(rows[:o.n], ensure_ascii=False, indent=1, default=str))
    else:
        for r in rows[:o.n]:
            print(line(r) + '\n    ' + cut(r.get('why') or r.get('note'), 260))
        print('%d of %d' % (min(o.n, len(rows)), len(rows)) if rows else 'No try has a number yet.' if o.cmd == 'last' else 'No try was closed without a gain; last lists those that were kept.')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except BrokenPipeError:
        os._exit(0)
