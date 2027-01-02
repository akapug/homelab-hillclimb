"""The first minute: a card, so much memory, and nothing measured yet. Three models to begin with, the file, about how fast, and the line that starts it.

models.json is a list of public models with their makers' facts. The speed is worked out: what the memories need for one word (fits.place), and the
time a card spends beside that, read off its public speed with one small model (cards.json, llama) and set for each model by how much more work one word of it
is there (work). How far off that is, is in models.json too (reach). A first run of one's own sets the next forecast right."""
import functools
import json
import math
import os
import platform
import re
import statistics

from . import engine, fits, record

NONE = {'kind': 'none', 'name': 'No card', 'gb': 0, 'gb_s': 0}
HUGE = 4.3     # GB; a word table larger than this llama.cpp leaves on the disk and reads row by row, unless told (LOADED); a smaller one it keeps in main memory (llama-model-loader.cpp, lazy_read::add, b13731)
LOADED = ' --lazy-mode off --load-mode none'   # both: without the second the table is only mapped, and read when it is first asked for
SYSTEM = 7     # GB of main memory left beside such a table: the 4 GiB llama.cpp itself leaves free before it fills memory (common_moe_cache_fit), and what a system at rest holds
ONE = '-np 1: one chat at a time, and all the room is for it. Unasked, llama-server keeps room for four; a model larger than the card wrote 5 tok/s so, and 10 with this word.'
HINTS = '--prompt-hints off: your question reaches the model as you wrote it, also from a program that uses tools. A llama.cpp older than 22 December 2026 does not know these words and stops at them: take a newer one, or leave them out.'
MOE = ('--moe-cache-fit is for a model larger than the room on the card: its busy parts are kept on the card and the rest is fetched from main memory. On one card it wrote 10 tok/s so and 6 without, and read a long question twice as fast. '
       'To see that it worked: early on it prints a line with "same as: -cmoe --moe-cache-mib ...". A llama.cpp from before December 2026 stops at the word: take the newest. If it prints "nothing is changed", no room was left for them: it runs as without the word, slower than said here, and there is nothing to do.')
TABLE = LOADED.strip() + ': the word table, which is only looked up, is loaded into main memory. Without these words llama.cpp leaves one this large on the disk and reads it from there while it writes.'
SLACK = .35    # GB of the card --moe-cache-fit leaves unused beside that, read off three starts
HELD, SPARE, LEFT = .45, .27, 1.07   # GB: what a card's driver keeps; what stays free of it with --fit-target 256, and what llama-server leaves free unasked
TOKENS = 16384 # tokens a chat has room for in the lines printed; chat in models.json is for these
STRAY = 2.5    # a run of a file nobody listed, so many times off what its size says, is not of a file read whole on this card
SAY = os.environ.get('HILLCLIMB_SAY') or ('python' if os.name == 'nt' else 'python3') + ' -m hillclimb '   # an installed command says its own name
LEAST = 15     # tok/s the low end of a forecast must reach, or the file is not named


def shelf(tokens=None, chats=None):
    """the list of models. For so many chats of so many tokens, what they take of the card grows as they do"""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models.json'), encoding='utf-8') as f:
        d = json.load(f)
    if tokens or chats:
        d.update(tokens=tokens or TOKENS, chats=chats or 1)
        for m in d['models']:
            m['chat'] = m.get('chat', 1) * d['tokens'] * d['chats'] / TOKENS
    return d


def aside(card, d):
    """seconds a card spends on one word of the small model, beside reading it; a card nobody measured gets the middle of its maker's. It is what is left when two numbers of
    one size are taken from each other, so it is never taken for less than a share (least) of the whole: the newest Radeons were left with a tenth, and three new models
    were said 2 to 3 times too fast for them (2026-12-26). And it is bent towards the middle of the cards: a card that spends four times as much beside reading with the small model spends three times as much with another one
(bend; 2026-12-29: an Arc card was said 16 tok/s with Gemma-4-E4B and wrote 59. With this and the vote of the usual, tools/first_minute.py, 83 of 99 speeds are inside 1.5 times, each said without that card's own; 80 before)"""
    law = d['law']
    if not card.get('gb'):
        return law['no card'] / 1e3
    return law['usual'] / 1e3 * (_aside(card['name'], card.get('maker'), law['read'] * law['probe gb'], tuple(law['makers']), law['least']) / law['usual'] * 1e3) ** law['bend']


@functools.lru_cache(1024)
def _aside(name, maker, read, makers, least):
    ms = lambda c: max(least * 1e3 / c['llama'], 1e3 / c['llama'] - 1e3 * read / c['gb_s'])
    known = [c for c in fits.catalogue() if c.get('llama')]
    same = [c for c in known if fits.word(c['name']) == fits.word(name)]
    return (ms(same[0]) if same else statistics.median(ms(c) for c in known if c['maker'] == maker or maker not in makers)) / 1e3


def place(f, card, memory, chat=0):
    """where a file lies here, None when it does not fit. A table that is only looked up is no load for the card, but all of it has to fit into main memory: nothing named here reads its weights from the disk while it writes"""
    shared = card.get('shared')
    held = max(card.get('used') or 0, 0 if shared else HELD)   # used: what other programs hold of it now
    keep = chat + (LEFT if card.get('used') else SPARE) + held   # beside other programs llama-server is left to keep its 1 GB free for them
    z, table = fits.place(f, [card] if card.get('gb') else [], memory['gb_s'], keep), f.get('table') or 0
    # the card is only filled when llama-server is told to: said where the file, or the part of it that the card has room for, needs that last GB
    z['close'] = bool(card.get('gb')) and not card.get('used') and card['gb'] * fits.GIB - chat - LEFT - held < f['always'] + f['picked']
    # a mixture of experts partly in main memory: llama.cpp for NVIDIA cards can keep the busy experts on the card (--moe-cache-fit), as large a part of them as
    # there is room for (kept). For other cards that is not in it yet
    z['kept'] = max(0, 1 - (z['off'] + SLACK) / f['picked']) if z['off'] and card.get('maker') == 'nvidia' and f['picked'] and (f.get('share') or 1) < 1 else 0
    room = lambda gb: gb * fits.GIB * fits.USABLE if table <= HUGE else min(gb * fits.GIB * fits.USABLE, gb * fits.GIB - SYSTEM)
    if shared:
        return None if z['off'] or f['always'] + f['picked'] + table > room(shared) else z
    return z if z['off'] + table <= room(memory['gb']) else None


def lay(m, f, card, memory, d):
    """where a file lies and whether its busy experts are kept on the card: only where that is worked out to be quicker. None when it does not fit"""
    z = place(f, card, memory, m.get('chat') or 0)
    if z:
        z['cache'] = bool(z['kept']) and seconds(m, f, dict(z, cache=True), card, memory, d) < seconds(m, f, dict(z, cache=False), card, memory, d)
        if z['cache']:   # what is asked for most is read by the card: no more than that can be promised, and no less
            z['t'] = (f['always'] + f['picked'] * f['share']) / card['gb_s']
    return z


def seconds(m, f, z, card, memory, d):
    """for one word. Each layer that lies in main memory is worked on by the processor, and card and processor wait for each other there: turn, ms shared out among its cores.
    With the busy experts kept on the card (cache) the processor's cores do not count; what is not there is fetched over the bus. An expert that is kept is asked for
    more often than another (hits times as often). 2026-12-26: 47 % kept wrote 50 tok/s, 11 % of a file of the same kind 6.6, where 22 had been said for it"""
    law, own = d['law'], aside(card, d) * (m.get('work') or d['law']['work'])
    if z.get('cache'):
        return law['read'] * (f['always'] + f['picked'] * f['share']) / card['gb_s'] + own + max(0, 1 - law['hits'] * z['kept']) * f['picked'] * f['share'] / law['bus']
    off = m['layers'] * min(1, z['off'] / (f['picked'] or f['always'])) if card.get('gb') else 0
    return law['read'] * z['t'] + own + off * (m.get('turn') or law['turn']) * thick(m, f) / 1e3 / cores(memory, d)


# how much a measured speed on another card or of another model pulls a forecast: the same model on this card, another model on this card, the same model on another card (half as much for one of
# another maker, and less the more the two differ in memory speed and in what they spend beside reading); doubt weighs against them all, and none pulls further than most (a logarithm, 1.28 times).
# Set 2026-12-27 by leaving each measured speed out once: of several hundred such weights the ones with which no card lost a speed that was inside 1.5 times
PULL = {'same': 2, 'card': .5, 'model': .5, 'doubt': .5, 'most': .25}


def same(card):
    """one name for one card, in whatever size it was sold"""
    return fits.word(card.get('of') or card['name'])


def pull(known, card, name, d):
    """how many times what was worked out a speed should be, by what measured ones near it were -> 1.0 where none is near. known: [{'card', 'model', 'times', 'aside', 'gb_s', 'maker'}]"""
    if not card.get('gb'):
        return 1
    me, own, votes = same(card), aside(card, d), [(PULL['doubt'], 0)]
    for k in known:
        far = abs(math.log(k['aside'] / own)) + abs(math.log(k['gb_s'] / card['gb_s']))
        w = PULL['same' if k['model'] == name else 'card'] if k['card'] == me else PULL['model'] * math.exp(-far) * (1 if k['maker'] == card.get('maker') else .5) if k['model'] == name else 0
        votes.append((w, max(-PULL['most'], min(PULL['most'], math.log(k['times'])))))
    return math.exp(sum(w * x for w, x in votes) / sum(w for w, _ in votes))


def played(d):
    """the measured speeds that go with the list (models.json, played), each with how many times what is worked out for it it was"""
    if '_played' not in d:
        cards, files_, d['_played'] = {fits.word(n): c for c in reversed(fits.catalogue()) for n in (c['name'], c['of'])}, on_list(d), []
        for name, gb_s, i, value, *said in d.get('played', []):
            (m, f), c = files_[i], dict(cards[fits.word(name)], gb_s=gb_s)
            t = seconds(m, f, {'t': (f['always'] + f['picked'] * f['share']) / gb_s, 'off': 0}, c, {}, d)
            d['_played'].append({'card': same(c), 'model': m['name'], 'times': value * t, 'aside': aside(c, d), 'gb_s': gb_s, 'maker': c['maker'], 'file': i, 'value': value, 'said': said[0] if said else '', 'gb': said[1] if said[1:] else None})
    return d['_played']


def seen(f, z, card, d):
    """the measured speed of this very file on this very card, whole on it and started by the line printed here; None where there is none. It goes before anything worked out"""
    return next((k for k in played(d) if k['said'] and k['file'] == f['id'] and k['card'] == same(card) and abs(k['gb_s'] / card['gb_s'] - 1) < .05 and k['gb'] in (None, card.get('shared') or card['gb'])), None) if card.get('gb') and not z['off'] else None


def reckoned(m, f, z, card, memory, d):
    """seconds for one word, worked out and then pulled by the measured speeds near it: those were of files whole on a card, so where the processor or the bus does a part they say nothing
    (tried 2026-12-27: it cost one card a speed that had been inside 1.5 times)"""
    if z['off'] or not card.get('gb'):
        return seconds(m, f, z, card, memory, d)
    known, k = d.setdefault('_pulled', {}), (card['name'], card['gb_s'], m.get('name'))
    if k not in known:
        known[k] = pull(played(d), card, m.get('name'), d)
    return seconds(m, f, z, card, memory, d) / known[k]


def thick(m, f):
    """how many times the part a processor may have to work through is that of the model's first file, for which its turn is written down. 2026-12-27: with half as much again each layer took 1.5 to 1.9 times as long"""
    of = lambda x: x['picked'] or x['always']
    return of(f) / of(m['files'][0]) if m.get('files') else 1


BUSY = 2   # idle cores of a processor that other programs keep busy: the low end of a range, where nobody says how many there are. 2026-12-26: a model that was said at 15 wrote 5 so


def slack(m, f, z, card, memory, d):
    """how much of its speed is left where the processor has little time for the part in main memory"""
    busy, all_ = memory.get('busy') or (0, 0)
    if z.get('cache') or not z['off'] or not card.get('gb') or memory.get('cores') and not busy:
        return 1
    rest = min(cores(memory, d), max(1, all_ - busy)) if memory.get('cores') else BUSY   # seen on this computer now, else unknown
    return seconds(m, f, z, card, memory, d) / seconds(m, f, z, card, dict(memory, cores=rest), d)


def cores(memory, d):
    """of the processor beside the card; where nobody says, the usual. No more than that are counted on: with eight the memory already begins to be what is waited for, and more was never measured"""
    return min(memory.get('cores') or math.inf, d['law']['cores'])


def on_list(d):
    return {f['id']: (m, f) for m in d['models'] for f in m['files']}


def counts(a, r, card, memory, d):
    """what one run says of the forecasts on its card: (model, how many times the forecast it was, '', ''), else (None, None, why it says nothing, the fields that make it count)"""
    no = lambda why, how='': (None, None, why, how)
    files, i, m = on_list(d), str(r.get('pack')).split('/')[-1], listed(a.rows['models'].get(r.get('model'), {}).get('name') or r['model']) if r.get('model') else None
    if (r.get('agents') or 1) > 1:
        return no('it is of %d chats at once, a forecast is of one alone' % r['agents'])
    if r.get('set_aside') or r.get('boxes', 1) > 1 or len(r.get('on') or []) > 1:
        return no('it was set aside, or made on more than this one card')
    if card.get('kind') != 'none' and not (card.get('gb') and card.get('gb_s')):
        return no('the size and the speed of the card are not written down')
    if r.get('drafts'):
        return no('it was written with drafts, and how much they gave is not known; a forecast is of plain writing')
    jobs = fits._solo(a)
    if jobs and r['job'] not in jobs:
        return no('the forecast leans on your runs of "%s", and this one is of "%s"' % (jobs[0], r['job']), '--job')
    if i in files:
        m, f = files[i]
    elif r.get('gb'):
        like = min(m['files'], key=lambda f: abs(math.log((f['always'] + f['picked']) / r['gb']))) if m else {'always': 1, 'picked': 0, 'share': 1}   # another file of a model of the list is read as its files are
        k = r['gb'] / (like['always'] + like['picked'])
        f = dict(like, always=like['always'] * k, picked=like['picked'] * k)
        if r.get('reads'):
            f = {'always': 0, 'picked': r['gb'], 'share': min(1, r['reads'] / r['gb'])}
    elif m:
        return no('which file of %s it ran is not written down. FILE is one of: %s; for another one say gb=ITS_SIZE instead' % (m['name'], ', '.join(f['id'] for f in m['files'])), 'pack=FILE')
    else:
        return no('its model is not in the list, and how large its file is, is not written down. A mixture of experts reads only a part of it for a word: then reads=THAT_MANY_GB too', 'gb=SIZE_OF_THE_FILE')
    card = dict(card, used=r.get('taken') or 0)   # as it was when the run was made
    z = lay(m or {'layers': 0}, f, card, memory, d)
    if not z:
        return no('a file of %.3g GB does not fit here. A word table in it does not count, it is only looked up' % (f['always'] + f['picked']), 'gb=SIZE_WITHOUT_THE_TABLE')
    if i not in files and z['off'] and card.get('gb'):
        return no('%.2g GB of its file lay in main memory, and how that goes is known only for the files of the list' % z['off'])
    if z['t'] and r['value'] * z['t'] > fits.MOST:
        return no('it is %.2g times what the memory of the %s can hand over for such a file. Most likely it ran on another card; else with drafts, or the file is not this one' % (r['value'] * z['t'], card['name'] if card.get('gb') else 'processor'), 'card="THE CARD IT RAN ON"')
    times = r['value'] * reckoned(m or {'layers': 0}, f, z, card, memory, d)
    if i not in files and not 1 / STRAY < times < STRAY:
        return no('it wrote %.2g times what a file of this size should here. %s' % (times, 'A mixture of experts reads only a part of its file for a word: say how much' if times > 1 else 'A part of it may have lain in main memory'), 'reads=GB_FOR_ONE_WORD' if times > 1 else '')
    return (m or {}).get('name') or 'a file of %g GB' % r['gb'], times, '', ''


def loose(a, card, memory, d):
    """the runs on this card of a file that is not in the list but whose size is written down, and that count: the best of each -> [(run, model, times)]"""
    got, files = {}, on_list(d)
    for r in a.rows['runs'].values() if a else ():
        c = a.rows['cards'].get(r.get('card'))
        if c and c['kind'] == card.get('kind') and r.get('gb') and r.get('value') and r['unit'] == 'tok/s' and str(r.get('pack')).split('/')[-1] not in files:
            name, times, _, _ = counts(a, r, card, memory, d)
            k = (r.get('model'), r['gb'])
            if name and (k not in got or r['value'] > got[k][0]['value']):
                got[k] = (r, name, times)
    return list(got.values())


def learned(a, card, memory, d):
    """what the runs of this atlas on this card say: {file id: run}, {model: how many times the forecast it was}"""
    runs, off, files = {}, {}, on_list(d)
    for r, name, times in loose(a, card, memory, d):
        off.setdefault(name if any(m['name'] == name for m in d['models']) else r.get('model') or name, []).append(times)
    for q in fits.points(a) if a else ():
        i = q['pack'].split('/')[-1]
        if i in files and q['kinds'] == ([card['kind']] if card.get('gb') else []) and q['boxes'] == 1:
            m, f = files[i]
            runs[i] = q['run']
            c = dict(card, used=q['run'].get('taken') or 0)
            z = lay(m, f, c, memory, d)
            if z and not q['run'].get('drafts'):
                off.setdefault(m['name'], []).append(q['run']['value'] * reckoned(m, f, z, c, memory, d))
    return runs, {k: statistics.geometric_mean(v) for k, v in off.items()}


def listed(text):
    """the model of the list a person means, None when it names none or several"""
    w = lambda s: re.sub(r'\W', '', str(s).lower())
    every = shelf()['models']
    got = [m for m in every if w(text) == w(m['name'])] or [m for m in every if w(text) and w(text) in w(m['name'])]
    return got[0] if len(got) == 1 else None


def files(a, m, card, memory, d=None, know=None):
    """every file of a model of the list that fits here, with its speed: measured in this atlas, else measured by somebody on the same card (seen), else worked out and leaning on this atlas's runs"""
    d = d or shelf()
    runs, times = know or learned(a, card, memory, d)
    lean, out = math.exp(sum(math.log(x) for x in times.values()) / (len(times) + 1)), []
    for f in m['files']:
        z = lay(m, f, card, memory, d)
        if z:
            most = 1 / z['t'] if z['t'] else math.inf   # never more than the memories can hand over
            v, run, far = min(most, times.get(m['name'], lean) / reckoned(m, f, z, card, memory, d)), runs.get(f['id']), far_off(d, kind(m, z), card)
            by = None if run or m['name'] in times else seen(f, z, card, d)   # a run of one's own on this card goes before what others had on theirs
            if by:
                v, far = by['value'], d['reach']['again']['most']
            out.append({'model': m, 'file': f, 'z': z, **({'tokens': d['tokens'], 'chats': d['chats']} if d.get('tokens') else {}), 'value': run['value'] if run else v, 'run': run, **({'seen': by['said']} if by else {}), **({} if run else {'low': v * slack(m, f, z, card, memory, d) / far, 'high': min(most, v * far)})})
    return out


def far_off(d, k, card):
    """how many times off a worked out speed may be: 8 of 10 of its kind were nearer, and 8 of 10 on the cards of this maker. Where our speeds for a maker
    held too seldom, the range reaches as far as they missed, until they hold again. A card known only by another engine or kind of file (stands_on) may be off by that too"""
    g, by = d['reach']['makers'].get(card.get('maker')) if card.get('gb') else None, stands_on(card.get('name'))
    most = max(d['reach'][k]['most'], *((g['most'], g.get('missed', 1) if seldom(g) else 1) if g else (1,)))
    return math.exp(math.hypot(math.log(most), math.log(d['reach']['files' if by == 'Q4_0' else 'engines']['most']))) if by else most


@functools.lru_cache(1024)
def stands_on(name):
    """with what the public speed of a card was measured, where that is not what the printed line runs: another engine, or a kind of file (Q4_0) nobody is offered; None where it is the line's own"""
    return next((c['other'] for c in fits.catalogue() if c.get('other') and fits.word(name or '') in (fits.word(c['name']), fits.word(c['of']))), None)


def seldom(g):
    return g['held'] < .7 * g['said']


def beside_said(d):
    """how our speeds held for models with a part in main memory, in one breath, and that it was seen beside few cards: a processor differs more than a card"""
    g = d['reach']['beside']
    return 'Where the processor helps, with a part in main memory, %s%d of the last %d held%s.' % ('only ' * seldom(g), g['held'], g['said'], ': other programs keep it busy too' if seldom(g) else ', all beside one card and its processor' if g.get('cards') == 1 else '') if g['said'] else ''


def between(d):
    """which range is said where nobody told how many cores are idle"""
    return 'The low end is for %d idle cores, the high end for %d.' % (BUSY, d['law']['cores'])


def held_said(d, maker):
    """how often our newest speeds held where a card of this maker did the work alone; '' where they held too seldom (maker_said) or none was said"""
    g, name = d['reach']['makers'].get(maker), engine.MAKERS.get(maker)
    return '%d of our last %d speeds held where an %s card did the work alone.' % (g['held'], g['said'], name) if g and name and g['said'] and not seldom(g) else ''


def maker_said(d, maker):
    """how our speeds held on the cards of one maker, in one breath; '' where they held as often as they say of themselves"""
    g, name = d['reach']['makers'].get(maker), engine.MAKERS.get(maker)
    if not g or not name or g['said'] and not seldom(g) and g['most'] <= d['reach']['whole']['most'] or not g['said'] and g['most'] <= d['reach']['whole']['most']:
        return ''
    a = 'an' if name[0] in 'AI' else 'a'
    return ('We have been wrong on %s cards %d times of the last %d' % (name, g['said'] - g['held'], g['said']) if g['said'] else 'We have not yet played a line on %s %s card' % (a, name)) + ', so the range here is wider: %.2g times to both sides.' % far_off(d, 'whole', {'gb': 1, 'maker': maker})


def by_size(gb, card, memory, d=None):
    """the speed of a file nobody listed, of which only the size is known and which is read whole for every word -> {'value', 'low', 'high', 'far'}; None when a
    part of it would lie beside the card: how that goes is known only for the files of the list"""
    d = d or shelf()
    file, far = {'always': gb, 'picked': 0, 'share': 1}, dict(d['reach']['guess'], most=far_off(d, 'guess', card))
    z = place(file, card, memory, .5)
    if not z or z['off'] and card.get('gb'):
        return None
    v = 1 / reckoned({'layers': 0}, file, z, card, memory, d)
    return {'value': v, 'low': v / far['most'], 'high': min(1 / z['t'], v * far['most']), 'far': far}


def pace(p, k='value'):
    """tokens a second as a person sees them, in a short answer of 250: one that always thinks first writes much that nobody reads. The quickest writer of the list came
    last with its answer, 26 s after 11, and stood first (2026-12-26)"""
    return p[k] * 250 / (250 + p['model'].get('thinks', 0))


def pick(a, card, memory, n=3, d=None):
    """the models to begin with on this card, the most fetched first, each in its largest file that is still quick enough, one that lies whole on the card before one that does
    not (its prompts are read many times quicker too); one you measured stands before every slower one, measured or worked out; then those
    that are not quick enough, by the forecast or by your own run, the quickest first ->
    [{'model', 'file', 'z', 'value', 'low', 'high', 'run'}]. The forecast leans on the runs of this atlas: wholly on those of the same model, and on
    those of other models more the more there are"""
    d, out, slow = d or shelf(), [], []
    know = learned(a, card, memory, d)
    for m in sorted(d['models'], key=lambda m: -m['fetched']):
        rows = files(a, m, card, memory, d, know)
        ok = [r for r in rows if pace(r, 'value' if r['run'] else 'low') >= LEAST]
        if ok:
            out.append(max(ok, key=lambda r: (bool(r['run']), not r['z']['off'], r['file']['always'] + r['file']['picked'])))
        elif rows:
            slow.append(max(rows, key=lambda r: (bool(r['run']), r['value'])))
    ran_ = sorted((r for r in out if r['run']), key=lambda r: -pace(r))
    out = [ran_[sum(bool(x['run']) for x in out[:i])] if r['run'] else r for i, r in enumerate(out)]   # those you measured, the quickest first
    for p in ran_:   # how much a model is fetched orders guesses: a measured one goes before every slower one, and never back behind a guess
        i = next(i for i, r in enumerate(out) if r is p)
        out.insert(next((j for j in range(i) if pace(out[j]) < pace(p)), i), out.pop(i))
    out += sorted(slow, key=lambda r: -pace(r))
    return out[:n] + [r for r in out[n:] if r['run']]   # what you measured is always in the answer


def line(p, memory):
    """the line that fetches the file and starts it. The rest llama-server does by itself: what does not fit on the card goes to main memory (--fit), a
    word table is never put on the card, a huge one would stay on the disk, so it is told to load it (LOADED). Two more things must be said: the part that sees pictures would take room
    on the card unasked, and a file that just fits is cut in two to leave 1 GB of the card free. Played 2026-12-25 with 12.4 GB free: the first line wrote
    19 tok/s without --fit-target 256 and 55 with it. And llama-server starts a thread for each core of the computer, also where it may use fewer: 2026-12-26 it wrote
    20 tok/s so and 47 with -t 8 on the 8 it had. It also keeps room for four chats: 2026-12-26 that left 191 MB of a card for the busy experts and 5 tok/s, -np 1 453 MB and 10. --prompt-hints off: since 2026-12-22 (llama.cpp #33394) it otherwise writes a sentence of its own into the last question when a
    program sends tools and forbids or names them"""
    many = p.get('chats') or 1   # -c is shared out among the chats
    return 'llama-server -hf %s:%s -c %d --prompt-hints off%s%s%s' % (p['model']['repo'], p['file']['name'], (p.get('tokens') or TOKENS) * many, ' -np %d' % many, ' --no-mmproj' if p['model'].get('pictures') else '', (LOADED if (p['file'].get('table') or 0) > HUGE else '') + (' --fit-target 256' if p['z'].get('close') else '')) + (' --moe-cache-fit' if p['z'].get('cache') else '') + (' -t %d' % memory['threads'] if memory.get('threads') and p['z']['off'] else '')


def words(rows, memory):
    """what the lines of these answers say, once"""
    return [x for x in ('"measured by you" holds for the line you ran; the one printed here is ours, and another one may give another speed.' if any(p['run'] for p in rows) else '',
                        '"Measured on such a card" is what somebody\'s computer wrote with this file and this line. The range beside it is as wide as one line differed from itself at another time.' if any(p.get('seen') for p in rows) else '',
                        TABLE if any((p['file'].get('table') or 0) > HUGE for p in rows) else '',
                        '--no-mmproj leaves the part out that sees pictures; it would take room on the card.' if any(p['model'].get('pictures') for p in rows) else '',
                        '--fit-target 256 lets a file that just fits fill the card: without it a part went to main memory and one card wrote 19 tok/s, not 55. Other programs that use the card can do the same.' if any(p['z'].get('close') for p in rows) else '',
                        MOE if any(p['z'].get('cache') for p in rows) else '',
                        ONE if any((p.get('chats') or 1) == 1 for p in rows) else '',
                        HINTS if rows else '',
                        *thinkers(p['model'] for p in rows),
                        '-t %d: this program may use %d of the cores of this computer, and llama-server would start one thread for each core there is.' % (memory['threads'], memory['threads']) if memory.get('threads') and any(p['z']['off'] for p in rows) else '',
                        "If it stops with \"failed to load model ''\", Hugging Face turned the look-up away (too many from one address): wait five minutes, or fetch the file from its page and start with -m FILE in place of -hf.") if x]


def thinkers(models):
    return ['%s thinks before each answer, also when it is told not to, about %d words that nobody reads: at 50 tok/s the answer itself begins %d seconds later. Its place on the list counts that.' % (m['name'], round(m['thinks'] * .75, -2), round(m['thinks'] / 50)) for m in models if m.get('thinks')]


def lies(p, card):
    """how large a file is and where it lies, in words"""
    f, off, table = p['file'], p['z']['off'], p['file'].get('table')
    where = [x for x in ('%.2g GB of it in main memory' % off if off and card.get('gb') else '', '%.2g GB of it a word table that sits in main memory' % table if table else '') if x]
    return '%.3g GB to fetch%s%s' % (f['always'] + f['picked'] + (table or 0), ''.join(', ' + x for x in where), '; a close fit' if p['z'].get('close') and not off else '') + ('; thinks before it answers' if p['model'].get('thinks') else '')


def about(card, memory, whose=''):
    size = '' if card['name'].endswith('GB') else ', %g GB' % (card.get('shared') or card['gb']) if card.get('gb') else ''
    return '%s%s%s' % (card['name'], size, ', %g GB of it for a model' % card['gb'] if card.get('shared') else ', beside %g GB of main memory%s' % (memory['gb'], whose))


def kind(m, z):
    """what a worked out speed leans on: a model nobody has run (guess) is further off than one that was, and a part in main memory most of all"""
    return 'cached' if z.get('cache') else 'beside' if z['off'] else 'guess' if m.get('guess') else 'whole'


def sure(d, rows, memory, card=None):
    """how far off a worked out speed is, said plainly"""
    r, parts = d['reach'], []
    for k, words in (('whole', 'on the card alone'), ('guess', 'for a model no measured speed is known of'), ('beside', 'with a part in main memory (a processor of %d cores)' % cores(memory, d)), ('cached', 'with --moe-cache-fit')):
        if any(not p['run'] and not p.get('seen') and kind(p['model'], p['z']) == k for p in rows):
            parts.append('%s off by %.2g times at the middle, %s inside %.2g times (%d checked%s)' % (words, r[k]['middle'], '8 of 10' if r[k]['n'] > 4 else 'all', r[k]['most'], r[k]['n'], ', on one card' if k == 'cached' else ''))
    old = next((c['old'] for c in fits.catalogue() if card and c.get('old') and fits.word(c['name']) == fits.word(card['name'])), None)
    by = stands_on(card['name']) if card and card.get('gb') else None
    other = ' The public speed of the %s was measured with %s, not with what this line runs; the two were up to %.2g times apart on other cards, so the range is wider.' % (card['name'], 'Q4_0 files' if by == 'Q4_0' else 'another engine, ' + by, d['reach']['files' if by == 'Q4_0' else 'engines']['most']) if by else ''
    whose = maker_said(d, card.get('maker')) if card and card.get('gb') and parts else ''
    return 'Worked out speeds, held against measured ones: ' + '; '.join(parts) + '.' + (' The public speed of the %s they start from is of %s: programs have become quicker since, on one card 1.2 times in five months.' % (card['name'], old) if old else '') + other + (' ' + whose if whose else '') + (''.join(' ' + x for x in (beside_said(d), '' if memory.get('cores') else between(d)) if x) if card and card.get('gb') and any(not p['run'] and kind(p['model'], p['z']) == 'beside' for p in rows) else '') if parts else ''


def leaned(a, card, memory, d):
    """how your own runs compared with what was worked out, and that every other line leans on it"""
    times = learned(a, card, memory, d)[1]
    return 'Your runs on this card wrote %s what was worked out without them. Every other line leans on that, half the way after one model and more with each; another packing of a model may differ from it.' % ', '.join(
        '%.2g times (%s)' % (v, k.split('/')[-1]) for k, v in times.items()) if times else ''


def small(a, p, card, memory, d=None):
    """why the first is not its model's largest file, when it is not; a file of 2 bits before others looks like a fault"""
    size = lambda f: f['always'] + f['picked']
    larger = sorted((f for f in p['model']['files'] if size(f) > size(p['file'])), key=size)
    if not larger or p['run']:
        return ''
    up = next((q for q in files(a, p['model'], card, memory, d) if q['file'] is larger[0] or q['file']['id'] == larger[0]['id']), None)
    return 'Why not a larger file of %s: the next one, %s, %s.' % (p['model']['name'], larger[0]['name'], 'fits no more' if not up else 'would %swrite about %s tok/s here, maybe only %s' % ('lie partly in main memory and ' if up['z']['off'] and card.get('gb') else '', round2(up['value']), round2(up['low'])))


def also(d, card):
    """files for this card that another engine runs, so run cannot start them: named with what was measured, and on what"""
    return [line_ for x in d.get('other') or [] if card.get('maker') == x['maker'] and not card.get('shared') and x['gb'][0] <= (card.get('gb') or 0) <= x['gb'][1] for line_ in x['lines']]


def chosen(d):
    return 'Named are the most fetched of the %d models in the list (Hugging Face, 30 days, read %s), each in its largest file that should still write %d tok/s here, one that lies whole on the card first; where fewer than three do, the quickest of the others. A result of yours moves the numbers, not the places. How good their answers are is not in this order.' % (len(d['models']), d['day'], LEAST)


def round2(x):
    return '%d' % float('%.2g' % x) if x >= 10 else '%.2g' % x


def ran(r):
    """a run in words: one chat or many, and whether it had drafts"""
    n = r.get('agents') or 1
    return '%.3g tok/s for %s%s' % (r['value'], 'one chat' if n == 1 else '%d chats together, %.3g each' % (n, r['value'] / n), ', with drafts' if r.get('drafts') else '')


def speed(p):
    return '%.3g tok/s, measured by you%s' % (p['value'], ', with drafts' if p['run'].get('drafts') else '') if p['run'] else '%.3g tok/s, measured on such a card by %s; here likely %s to %s' % (p['value'], p['seen'], round2(p['low']), round2(p['high'])) if p.get('seen') else 'about %s tok/s, worked out, likely %s to %s' % tuple(round2(p[k]) for k in ('value', 'low', 'high'))


def answer(a, card, memory, n=3, d=None):
    """what a person is shown -> (the answers, the one to start with, what the runs moved). In a young record the models named first keep their places when a result
    comes in, and only their numbers move: a stranger found three other lines where he had been working (2026-12-26). One that is new since then stands below them"""
    d = d or shelf()
    rows = pick(a, card, memory, n, d)
    if not rows or not a or a.meta.get('reader') or not begun(a) or not any(a.ours(r) and (a.rows['cards'].get(r['card']) or {}).get('kind') == card.get('kind') for r in a.rows['runs'].values()):
        return rows, rows and rows[0], []
    now, held = {p['model']['name']: p for p in pick(a, card, memory, 99, d)}, dict(card, used=card['taken']) if card.get('taken') else card
    names = [p['model']['name'] for p in pick(None, held, memory, n, d)]
    new = [p for p in rows if p['model']['name'] not in names]
    out = [now[x] for x in names if x in now] + [p for p in new if p['run'] or p is next((q for q in new if not q['run']), None)]
    return out, rows[0], [(p['model']['name'], round2(was), '%.3g' % p['value'] if p['run'] else round2(p['value'])) for p in out for was in [bare_speed(p, card, memory, d)] if not .95 < p['value'] / was < 1.05 and (p['run'] or round2(was) != round2(p['value']))]


def bare_speed(p, card, memory, d):
    """what is said of the same file where nothing was measured"""
    z = lay(p['model'], p['file'], card, memory, d)
    by = seen(p['file'], z, card, d)
    v = by['value'] if by else 1 / reckoned(p['model'], p['file'], z, card, memory, d)
    return min(v, 1 / z['t']) if z['t'] else v


def moved(shifts, one=False):
    """in one line: what a person's results did to the numbers on the list"""
    return 'Your result%s moved %s.' % ('' if one else 's', ', '.join('%s from %s to %s' % x for x in shifts)) if shifts else ''


def told(a, card, memory, say, whose='', n=3, d=None, why=False):
    """the answer in lines; why: also the lines of llama.cpp for doing it by hand, what each word of them does, why these models and how sure it is"""
    d = d or shelf()
    rows, lead, shifts = answer(a, card, memory, n, d)
    out = [about(card, memory, whose) + ('. Room for %d chat%s of %d tokens; the speed is that of one alone.' % (d['chats'], 's'[:d['chats'] != 1], d['tokens']) if d.get('tokens') else '.') + (' %g GB of the card are in use by other programs%s; the answer is for the rest.' % (card['used'], held_by(card)) if card.get('used') else '')]
    now = right_now(card, say, memory, rows)
    if not rows:
        return out + now + ['No model of the list fits here. With more memory: %spick --memory 64' % say]
    quick = max(rows, key=pace)
    out += used(a, card, memory, d, say) + [x for x in [moved(shifts, a and sum(a.ours(r) for r in a.rows['runs'].values()) == 1)] if x] + ['For one chat, start with %s%s' % (
        lead['model']['name'], '' if pace(quick) < 1.2 * pace(lead) else ', %s. If speed is what you want, take %s' % ('which you measured' if lead['run'] else 'which most people fetch', quick['model']['name'])) + '. How good the answers are is not judged here.']
    least = min(rows, key=whole)   # a wide guess before 17 GB made a stranger leave; the small one that somebody measured stood last (2026-12-29)
    if whole(least) < whole(lead) / 2:
        out.append('Least to fetch: number %d, %s, %.2g GB%s.' % (rows.index(least) + 1, least['model']['name'], whole(least), '; its speed was measured on such a card' if least.get('seen') and not least['run'] else ''))
        out.append('   %srun %s' % (say, least['file']['id']))
    many = crowds(a, card)
    for i, p in enumerate(rows):
        out += ['', '%d. %s, %s: %s%s' % (i + 1, p['model']['name'], p['file']['name'], speed(p), '; ' + ran(many[p['file']['id']]) if p['file']['id'] in many else ''), '   %s; licence: %s; https://huggingface.co/%s' % (lies(p, card), p['model']['licence'], p['model']['repo']),
                '   %srun %s' % (say, p['file']['id'])] + ['   by hand: ' + line(p, memory)] * why
    if also(d, card):
        out += [''] + also(d, card)
    if arc(card):
        out += ['', "These speeds are of llama.cpp's Vulkan build. run takes its SYCL build where Intel's run-time is, or says the line that brings it: %s. --vulkan leaves it out." % sycl_said(d)]
    p = next((p for p in rows if not p['run']), rows[0])
    keep = '%sadd NUMBER tok/s --job "one chat" --file %s --proof "what llama-server printed"' % (say, p['file']['id'])
    if not why:
        return out + ['', 'With --stay at its end a line leaves the model open for a chat in your browser.', 'run does all of it: fetches llama.cpp once and the model, starts it, asks it two questions, says how fast it wrote, gives the line that keeps the number, and stops it. ' + waits(lead) + (' All %d of them are %.0f GB to fetch.' % (len(rows), sum(whole(p) for p in rows)) if len(rows) > 1 else ''),
                      'Stopped half way, the same line goes on where it was.', 'Did you run the model without this program? Then add the speed it printed yourself:', '   ' + keep] + guessed(a, rows, card, memory, say) + now + ['By hand, why these models and how sure this is: %spick --why' % say]
    return out + [''] + guessed(a, rows, card, memory, say) + now + ['By hand. 1. Once: fetch llama.cpp, whose llama-server runs the model. This takes the files for this computer into a folder llama.cpp and lets this terminal find them; it ends with a version:', '   ' + fetch(card),
                  '   Or: %s, %s Another terminal needs the PATH part again.' % (d['engine'], engine_file(card)),
                  '2. Give a line from above. When it prints "listening on" and an address, open that in your browser: there is the chat. Some models think first, and the answer comes after that. Ctrl+C stops it; do so when you are done, for it has no password and any web page open in your browser could ask it too. The models stay in .cache/huggingface in your home folder; delete them there.',
                  '3. Ask it for a page of text, then say what you got: llama-server prints it as "eval time" (not "prompt eval time"), in tokens per second. The next forecast is set right by it:', '   ' + keep, ''] + words(rows, memory) + [chosen(d)] + [x for x in (small(a, lead, card, memory, d), sure(d, rows, memory, card), leaned(a, card, memory, d)) if x]


def whole(p):
    """GB to fetch for one answer"""
    return p['file']['always'] + p['file']['picked'] + (p['file'].get('table') or 0)


def waits(p):
    """what somebody sees before the first answer. Loading: 6 to 142 s in 14 starts on two computers, 2026-12-25 and -26, the long ones cold and beside other work"""
    gb = whole(p)
    return 'The first time it fetches the model: %.2g GB for %s, about %s at 100 Mbit/s. Then, at every start, it loads, a few seconds to 3 minutes.' % (gb, p['model']['name'], minutes(gb))


def minutes(gb):
    n = max(1, round(gb * 8000 / 100 / 60))
    return '%d minute%s' % (n, 's'[:n != 1])


def held_by(card):
    """the programs that hold memory of the card, each with its GB; '' where the system names none"""
    by = card.get('by') or []
    return ' (%s)' % ', '.join(['%s %.2g GB' % x for x in by if x[0]] + ['%s GB by programs whose names cannot be read from here' % ' and '.join('%.2g' % gb for name, gb in by if not name)] * any(not x[0] for x in by)) if by else ''


def right_now(card, say, memory, rows):
    """what of this computer's card is not to be had at this minute"""
    used, cap = card.get('used'), card.get('cap')
    return (['Other programs keep about %d of the %d cores busy now%s: what is worked out for the processor holds when they rest, and is less until then.' % (*memory['busy'], ', and you may use only %d of them' % memory['threads'] if memory.get('threads') else '')] if memory.get('busy') and any(p['z']['off'] for p in rows) else []) + (['Other programs hold %g GB of the card now%s, and 1 GB more is kept free for them. To use that too, though they may then run out of room: --with "--fit-target 256". For the whole card: %spick --card "%s"' % (used, held_by(card), say, card['name'])] if used else []) + (
        ['The card is held to %g of its %g watts (a power limit somebody set): it will write slower than said here, more so the lower the limit.' % (cap, card['stock'])] if cap else [])


def engine_file(card, system=None, machine=None):
    """which of llama.cpp's many files is for this system and this card, by the end of its name"""
    system, arm, nvidia = system or platform.system(), re.match(r'(?i)arm|aarch', machine or platform.machine()), card.get('maker') == 'nvidia'
    if system == 'Darwin' or card.get('maker') == 'apple':
        return 'the one that ends in bin-macos-arm64.tar.gz.'
    kind = 'cuda-12' if nvidia else 'vulkan' if card.get('gb') else ''
    there = 'win-' + (kind or 'cpu') if system == 'Windows' else 'ubuntu' + ('-' + kind if kind else '')
    return 'the one with bin-%s in its name%s, for %s%s.' % (there, '' if kind else ' and no other word before', 'arm64' if arm else 'x64', '; and the one that begins with cudart beside it, its files in the same folder. Not cuda-13: it leaves older cards out' if nvidia else '')


LIST = 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=9'   # nine: the files of the newest are often not made yet


def arc(card, system=None, machine=None):
    """whether llama.cpp's SYCL build is for this card and system: an Arc card in a PC"""
    return card.get('maker') == 'intel' and bool(card.get('gb')) and (system or platform.system()) in ('Linux', 'Windows') and not re.match(r'(?i)arm|aarch', machine or platform.machine())


def sycl_said(d):
    g = d['law']['sycl']
    return 'on an Arc card of 32 GB SYCL wrote %.3g to %.3g times as much, %d models, %d of them read off two answers only' % (g['least'], g['most'], g['n'], g['thin'])


def quicker(p, d, card):
    """the same answer where SYCL runs it: every speed of the list is of Vulkan on an Arc, and a file that was measured on this card with both has its own number. One's own run stays what it was"""
    wrote = p.get('seen') and d['law']['sycl']['wrote'].get(same(card), {}).get(p['file']['id'])
    if wrote:
        far = d['reach']['again']['most']
        return dict(p, value=wrote[0], low=wrote[0] / far, high=wrote[0] * far, seen=wrote[1])
    g = d['law']['sycl']
    x = {'low': g['least'], 'high': g['most']} if p.get('seen') else {}   # measured with Vulkan: how much SYCL adds is all that is not known
    return p if p['run'] else dict({k: v for k, v in p.items() if k != 'seen'}, **{k: p[k] * x.get(k, g['middle']) for k in ('value', 'low', 'high')})


def asset(card, system=None, machine=None, sycl=False):
    """the files of llama.cpp for this system and card -> (what their names end in, how many there are)"""
    system, arm = system or platform.system(), 'arm64' if re.match(r'(?i)arm|aarch', machine or platform.machine()) else 'x64'
    nvidia, apple = card.get('maker') == 'nvidia' and arm == 'x64', system == 'Darwin' or card.get('maker') == 'apple'
    kind, two = 'cuda-12' if nvidia else 'vulkan' if card.get('gb') else '', 2 if nvidia else 1   # two: the files of CUDA come beside it
    if sycl:
        return 'bin-win-sycl-x64.zip$' if system == 'Windows' else 'bin-ubuntu-sycl-fp16-x64.tar.gz', 1
    if system == 'Windows' and not apple:
        return 'bin-win-%s.*%s.zip$' % (kind or 'cpu', arm), two
    return 'bin-%s.tar.gz' % ('macos-arm64' if apple else 'ubuntu-%s%s' % (kind + '[^"]*' if nvidia else kind + '-' if kind else '', arm)), two


def fetch(card, system=None, machine=None):
    """by hand: the one command that brings llama.cpp for this system and card into a folder llama.cpp, lets this terminal find it and ends with its version"""
    ends, two = asset(card, system, machine)
    if ends.endswith('$'):
        return "(irm '%s').assets.browser_download_url | ? { $_ -match '%s' } | select -First %d | %% { curl.exe -Lo llama.zip $_; Expand-Archive llama.zip llama.cpp -Force }; $env:PATH = \"$PWD\\llama.cpp;$env:PATH\"; llama-server --version" % (LIST, ends, two)
    return "mkdir -p llama.cpp; curl -s '%s' | grep -o 'https://[^\"]*%s' | head -%d | while read u; do curl -L $u | tar xz --strip-components=1 -C llama.cpp; done; export PATH=\"$PWD/llama.cpp:$PATH\"; llama-server --version" % (LIST, ends, two)


def crowds(a, card):
    """{file: the best run of several chats at once on this card}"""
    out = {}
    for r in a.rows['runs'].values() if a and not a.meta.get('reader') else ():
        i = str(r.get('pack')).split('/')[-1]
        if (r.get('agents') or 1) > 1 and r.get('value') and r['unit'] == 'tok/s' and (a.rows['cards'].get(r['card']) or {}).get('kind') == card.get('kind') and (i not in out or r['value'] > out[i]['value']):
            out[i] = r
    return out


def guessed(a, rows, card, memory, say):
    """the speed of main memory, where nobody gave it and the answer hangs on it"""
    if card.get('shared') or not any(p['z']['off'] for p in rows):
        return []
    if memory.get('how') == 'measured':
        return ['Main memory was read at %g GB/s here, measured just before the first answer; with other programs at work that comes out too low.' % memory['gb_s']]
    if memory['gb_s'] != fits.SLOW:
        return []
    box = next((b['id'] for b in a.rows['boxes'].values() if a.ours(b) and b['name'] == memory.get('of')), None) if a else None
    return ['Main memory is taken to be read at %g GB/s: a guess, for two sticks of DDR4. Two of DDR5 are read at about 70, one stick at half of that; with yours the answer is better: %s' % (
        fits.SLOW, say + ('record boxes id=%s gb_s=GB_A_SECOND' % box if box else 'pick --memory-speed GB_A_SECOND'))]


def used(a, card, memory, d, say):
    """what the runs of this atlas have to do with this answer, where that is not plain from its lines"""
    every = [r for r in a.rows['runs'].values() if a.ours(r) and r.get('value') and r['unit'] == 'tok/s' and r['card'] in a.rows['cards']] if a and not a.meta.get('reader') else []
    here = [r for r in every if a.rows['cards'][r['card']]['kind'] == card.get('kind')]
    if every and not here:
        return ['No run of yours is of this card, and each corrects only the forecast for its own (%s).' % ', '.join(dict.fromkeys(a.rows['cards'][r['card']]['name'] for r in every))]
    lean = loose(a, card, memory, d)
    if lean:
        return ['The speeds lean on your run%s of %s.' % ('s'[:len(lean) != 1], ', '.join('%s: %.3g tok/s for one chat, %.2g times what was worked out' % (a.rows['models'].get(r.get('model'), {}).get('name') or r.get('model') or name, r['value'], x) for r, name, x in lean))]
    if not here or any(counts(a, r, card, memory, d)[0] or str(r.get('pack')).split('/')[-1] in on_list(d) for r in here):
        return []
    best = max(here, key=lambda r: r['value'])
    return ['Measured by you on this card: %s%s, %s.' % (best['model'] + ', ' if best.get('model') else '', ran(best), best['job'])] + effect(a, best, card, memory, say, d)


def effect(a, r, card, memory, say, d=None):
    """what a run does to the forecasts, in lines: which it corrects, or why none and what makes it count"""
    d = d or shelf()
    name, times, why, how = counts(a, r, card, memory, d)
    if r.get('drafts') and str(r.get('pack')).split('/')[-1] in on_list(d) and (r.get('agents') or 1) == 1:
        return ['Kept: it is the answer for this file now, with drafts. A forecast is of plain writing, so it corrects that of no other file.']
    if not name:
        redo = '  %sadd NUMBER tok/s --job "%s" --file FILE --proof "what llama-server printed"' % (say, fits._solo(a)[0]) if how == '--job' else '  %srecord runs id=%s %s' % (say, r['id'], how)
        return ['Kept, but it corrects no forecast: %s.%s' % (why, ' To make it count:' if how else '')] + [redo] * bool(how)
    i = str(r.get('pack')).split('/')[-1]
    best = learned(a, card, memory, d)[0].get(i) if i in on_list(d) else next((x for x, _, _ in loose(a, card, memory, d) if (x.get('model'), x['gb']) == (r.get('model'), r['gb'])), r)
    if best and best['id'] != r['id']:
        return ['Kept. The forecast leans on the best run of this file, %.3g tok/s.' % best['value']]
    return ['It wrote %.2g times what was worked out for it%s. That corrects the forecast for the %s: %s. Whole:' % (times, ', which is of Vulkan' if 'SYCL' in str(r.get('what')) else ' (with drafts? Then say so: drafts=1)' if times > 1.4 else '', card['name'] if card.get('gb') else 'processor', '; '.join('%s %s' % (x, to) for x, to in corrected(a, card, memory, d))),
            '  %spick%s' % (say, '' if mine(a)['kind'] == card['kind'] else ' --card "%s"' % card['name'])]


def corrected(a, card, memory, d):
    """the list after a run: what is measured now, and from where to where each other forecast went"""
    rows, _, shifts = answer(a, card, memory, 3, d)
    was = {x: v for x, v, _ in shifts}
    return [(x, ('%.3g tok/s, measured by you' % p['value'] + (' (%s was said)' % was[x] if x in was else '')) if p['run'] else '%s%s tok/s%s' % ('' if p.get('seen') else 'about ', '%.3g' % p['value'] if p.get('seen') else round2(p['value']), ' (%s before your runs)' % was[x] if x in was else '')) for p in rows for x in [p['model']['name']]]


def table(a, m, card, memory, whose='', d=None):
    """one model of the list on one card: every file that fits, in lines"""
    rows = files(a, m, card, memory, d)
    over = [f['name'] for f in m['files'] if f['id'] not in [p['file']['id'] for p in rows]]
    out = ['%s on %s.' % (m['name'], about(card, memory, whose))]
    for p in rows:
        out += ['%s: %s' % (p['file']['name'], speed(p)), '   ' + lies(p, card), '   %srun %s' % (SAY, p['file']['id']), '   by hand: ' + line(p, memory)]
    if not rows and m['files']:   # nothing of it fits: say what would, and where what does fit is found
        small = min(f['always'] + f['picked'] + (f.get('table') or 0) for f in m['files'])
        need = next((g for g in range(int(memory['gb']) + 1, 1025) if any(lay(m, f, card, dict(memory, gb=g), d or shelf()) for f in m['files'])), None)   # asked of the rule that refused it: a word table wants memory of its own, whatever the card holds
        out.append('Its smallest file is %.3g GB: %s. What does run here: %spick --card "%s" --memory %g' % (small, 'that wants about %d GB of main memory beside this card, %g is said' % (need, memory['gb']) if need else 'no main memory makes it fit this card', 'python3 -m hillclimb ', card['name'], memory['gb']))
        over = []
    return out + [x for x in ('Does not fit: %s.' % ', '.join(over) if over else '', sure(shelf(), rows, memory, card) if rows else '') if x]


def bring(a, pack):
    """a file of the list becomes a line of this atlas the first time it was run"""
    if not pack or pack in a.rows['packs'] or '%s/%s' % (a.name, pack) in a.rows['packs']:
        return
    m, f = next(((m, f) for m in shelf()['models'] for f in m['files'] if f['id'] == pack), (None, None))
    if not f:
        return
    model = next((x['id'] for x in a.rows['models'].values() if x['name'] == m['name']), None)
    if not model:
        model = '%s/m-%s' % (a.name, re.sub(r'[^a-z0-9]+', '-', m['name'].lower()).strip('-')[:38])
        a.append('models', {'id': model, 'name': m['name'], 'when': record.today()})
    a.append('packs', dict({k: f[k] for k in ('always', 'picked', 'share', 'table') if f.get(k)}, id='%s/%s' % (a.name, pack), model=model, name='%s %s' % (m['name'], f['name']), gb=round(f['always'] + f['picked'] + (f.get('table') or 0), 2), when=record.today()))


def begun(a):
    """is this atlas still at its beginning: its own files are all of the list, and nothing is planned"""
    ids = {f['id'] for m in shelf()['models'] for f in m['files']}
    return not a.rows['plans'] and not a.rows['recipes'] and all(p['id'].split('/')[-1] in ids for p in a.rows['packs'].values() if a.ours(p)) and len(a.rows['runs']) < 30


def mine(a):
    """the card of an atlas a file can be laid on: that of the last run, else the first with a size and a speed, or that there is none; None when nothing is said"""
    ran = next((a.rows['cards'][r['card']]['kind'] for r in reversed(list(a.rows['runs'].values())) if a.ours(r) and r['card'] in a.rows['cards'] and a.ours(a.rows['cards'][r['card']])), None)
    got = next((c for c in fits.cards(a) if c.get('ours') and c.get('gb_s') and c['kind'] == ran), None)
    if got:
        return got
    return next((c for c in fits.cards(a) if c.get('ours') and c.get('gb_s')), None) or next((dict(NONE, box=c.get('box')) for c in a.rows['cards'].values() if a.ours(c) and c['kind'] == 'none'), None)


def lying(rows):
    """where the first of these answers lies: whole on the card, partly beside it, or with its busy parts kept there"""
    z = rows[0]['z'] if rows else {'off': 1}
    return 'cached' if z.get('cache') else 'beside' if z['off'] else 'whole'


def changes(a, where=None, free=None):
    """what somebody can try next who has written down no change yet; how often its kind was kept is said by this record. where: what lying says"""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'changes.json'), encoding='utf-8') as f:
        rows = json.load(f)['changes']
    out = []
    for c in rows:
        if (where is None or c['when'] in ('any', where)) and (free is None or c.get('free', 0) <= free):   # free: GB of the card; nobody is told what he has no room for
            goal, means = c['goal'] if c['goal'] in a.goals else next(iter(a.goals)), next((x for x in c['means'] if x in a.means), next(iter(a.means)))
            like = engine.alike(a, {'goal': goal, 'means': means, 'what': c['do']})
            if goal != c['goal'] or means not in c['means']:   # this record knows no such kind: the count of another is not its count
                like = {'n': 0, 'kept': 0, 'gains': 0, 'middle': None}
            out.append(dict(c, goal=goal, means=means, like={k: like[k] for k in ('n', 'kept', 'gains', 'middle')}))
    return out


GB = (16, 32, 64, 128)   # of main memory, as computers have it
TAKEN = (0, 2, 4, 7)   # GB of the card that other programs hold. On a card with 7 of 11 GB taken the answer for the whole card was 14 to 28 times too high (2026-12-26)


CORES = (8, 4, 2)   # of the processor that nothing else uses. With two, five of the last ten lines that lean on it wrote a third of what the page had said (2026-12-26)


def every(a):
    """what any computer can run, asked on the page before anything is measured: for each card, what other programs hold of it, and amount of main memory the same three lines pick gives.
    Where the processor works on a part of one, four answers stand there: for an unknown number of idle cores, then for each of CORES"""
    if all(c.get('thing') for c in a.rows['cards'].values()):   # a kitchen or a sales page asks for no card
        return None
    d, ours = shelf(), [c for c in fits.cards(a) if c.get('ours') and c.get('gb_s')]
    known = {fits.word(x) for c in ours for x in [c['name']] + [q['name'] for q in fits.called(None, c['name'])]}
    index, rows, out = {f['id']: i for i, (_, f) in enumerate(on_list(d).values())}, [], []
    told = lambda ps: [[index[p['file']['id']], float(('%.3g' if p['run'] or p.get('seen') else '%.2g') % p['value']), *([0, 0] if p['run'] else [float('%.2g' % p['low']), float('%.2g' % p['high'])]), round(p['z']['off'], 1), int(bool(p['z'].get('close'))), int(bool(p['run'])), int(bool(p['z'].get('cache')))] + [p['seen'] for _ in (1,) if 'seen' in p] for p in ps]
    def at(x):
        if x not in rows:
            rows.append(x)
        return rows.index(x)
    for c, mine_ in [(c, a) for c in ours] + [(NONE, None)] + [(c, None) for c in fits.catalogue() if fits.word(c['name']) not in known]:
        every_ = []
        for used in [u for u in TAKEN if not u or c['gb'] - u > 3 and not c.get('shared')]:
            got, held = [], dict(c, used=used) if used else c
            for gb in (GB[1],) if c.get('shared') else GB:
                rows_ = pick(mine_, held, {'gb': gb, 'gb_s': fits.SLOW}, 3, d)[:3]
                got.append([at(told(rows_))] if not any(p['z']['off'] and not p['z'].get('cache') and not p['run'] for p in rows_) or not c['gb'] or c.get('shared') else
                           [at(told(rows_))] + [at(told(pick(mine_, held, {'gb': gb, 'gb_s': fits.SLOW, 'cores': n}, 3, d)[:3])) for n in CORES])
            every_.append(got if any(x != got[0] for x in got) else got[:1])
        out.append([c['kind'], c['name'], c.get('shared') or c['gb'], c.get('maker') or '', every_, int(mine_ is not None)])
    return {'memory': GB, 'taken': TAKEN, 'cores': CORES, 'between': between(d), 'cards': out, 'rows': rows, 'tokens': TOKENS, 'engine': d['engine'], 'fetch': {m: [fetch({'maker': m, 'gb': 1}, 'Linux', 'x64'), fetch({'maker': m, 'gb': 1}, 'Windows', 'x64')] if m != 'apple' else [fetch({'maker': m}, 'Darwin')] for m in ('nvidia', 'amd', 'intel', 'apple')},
            'thinks': {m['name']: x for m in d['models'] for x in thinkers([m])}, 'checked': d['reach']['cached']['n'], 'none': [fetch(NONE, s, 'x64') for s in ('Linux', 'Windows')], 'sure': {m: [far_off(d, k, {'gb': 1, 'maker': m}) for k in ('whole', 'beside', 'cached')] for m in ('', *engine.MAKERS)}, 'wrong': {m: maker_said(d, m) for m in engine.MAKERS if maker_said(d, m)}, 'right': {m: held_said(d, m) for m in engine.MAKERS if held_said(d, m)}, 'beside': beside_said(d), 'sycl': "These speeds are of llama.cpp's Vulkan build. With its SYCL build it is quicker (%s): the run of the program takes it by itself." % sycl_said(d), 'reads': fits.SLOW, 'hints': HINTS, 'table': TABLE, 'loaded': HUGE, 'one': ONE, 'moe': MOE, 'changes': changes(a),
            'files': [[m['name'], m['repo'], f['name'], f['id'], round(f['always'] + f['picked'], 1), int(bool(m.get('pictures'))), m['licence'], round(f.get('table') or 0, 1), line({'model': m, 'file': f, 'z': {'off': 0}}, {}), int(bool(m.get('thinks')))] for m, f in on_list(d).values()]}


def shown(a):
    """the same answer for the page, for the card of the last run of an atlas that is at its beginning; None later"""
    card = mine(a) if begun(a) else None
    if not card:
        return None
    memory = fits.own(a, card) or fits.memories(a)[0]   # with no card recorded that is the one computer's
    d = shelf()
    rows, lead, shifts = answer(a, card, memory, 3, d)
    guessed = [p for p in rows if not p['run']][max(0, 3 - sum(bool(p['run']) for p in rows)):]   # three lines on a phone: what you measured, and guesses up to that; pick names them all
    rows = [p for p in rows if p is lead or not any(p is g for g in guessed)]
    shifts = [x for x in shifts if x[0] in {p['model']['name'] for p in rows if not p['run']}]
    return {'kind': card['kind'], 'here': about(card, memory), 'moved': moved(shifts, sum(a.ours(r) for r in a.rows['runs'].values()) == 1), 'engine': d['engine'], 'changes': changes(a, lying([lead] if lead else []), (card.get('gb') or 0) - (card.get('used') or card.get('taken') or 0))[:3], 'words': words(rows, memory) + [x for x in (chosen(d), lead and small(a, lead, card, memory), sure(d, rows, memory, card)) if x] + also(d, card), 'rows': [
        {k: v for k, v in {'name': p['model']['name'], 'file': p['file']['name'], 'id': p['file']['id'], 'size': lies(p, card), 'licence': p['model']['licence'], 'url': 'https://huggingface.co/' + p['model']['repo'], 'value': float(('%.3g' if p['run'] or p.get('seen') else '%.2g') % p['value']), 'seen': p.get('seen'),
                           'run': p['run'] and 1, 'drafts': p['run'] and p['run'].get('drafts'), 'low': p.get('low') and float('%.2g' % p['low']), 'high': p.get('high') and float('%.2g' % p['high']), 'lead': int(p is lead or p['file']['id'] == lead['file']['id']), 'line': SAY + 'run ' + p['file']['id'], 'hand': line(p, memory)}.items() if v} for p in rows]}
