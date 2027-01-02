"""Before a file is fetched or a card is bought: this card, this much memory, this model. Which file, how fast, for how many, how sure.

A speed that was measured there is taken from the record. Else it is worked out: the time the memories need to hand over what one word
reads (place), set right by the nearest run of the record, whose card did so many times what its own memories allow. How far off that
usually is, is asked of the record too: every measured run is worked out from the others and compared (usual). With no run at all only
the maker's numbers are left, and the answer says so."""
import difflib
import functools
import json
import math
import os
import re
import statistics

from . import engine, record

NOT_CARDS = ('none', 'cpu')   # kinds whose memory is the computer's own
MOST = 3         # times what a memory can hand over without drafts; with drafts 2.1 was read, more means the card or the file is not the one it ran on
KEEP = 1.2       # GB of a card the chats and the work space take, at least; a file that leaves less does not lie whole on it
GIB = 1.074     # a card or a memory of 24 GB holds 25.8 GB of a file
USABLE = .85     # share of a computer's memory a model may take
TIGHT = .08      # less than this share of the card left over: said to be a close fit
SLOW = 40        # GB/s, two channels of DDR4; taken where nobody says how fast the memory is
ENOUGH = 5       # fewer runs to compare with than this: nobody can say how far off
WHY = {'measured': 'measured', 'place': 'the same file, measured in another place', 'file': 'another file of this model, measured here', 'both': 'another file of this model, measured in another place',
       'spill': 'runs that differ in the one thing that costs most: whether the file lies whole on the card', 'model': 'other models, measured here', 'maker': "the maker's numbers only"}
PLAIN = (None, 'quant', 'requant', 'reference')   # kinds of file that hold the model itself, not a cut or a changed one
WAYS = ((1, 1), (2, 1), (2, 2))   # cards of this kind, in so many computers


@functools.lru_cache(4096)
def word(text):
    """a card's name as shops, drivers and people write it, in one form: 'NVIDIA GeForce RTX 3060' and 'rtx3060' are one, 'RTX 3060 Ti' is another"""
    s = re.sub(r'\((r|tm)\)|\b(nvidia|amd|intel|geforce|radeon|generation|gpu|graphics|edition|pcie|sxm2)\b', ' ', str(text).lower())
    return re.sub(r'\W', '', s.replace('mobile', 'laptop'))


@functools.lru_cache(1)
def catalogue():
    """cards by their makers' numbers: size in GB, memory speed in GB/s, one line for each size a card was sold in. of: its name without the size;
    src: the page or pages its numbers were read on; shared: all the memory of a computer whose card and processor share it, gb is then what a model can take of it"""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cards.json'), encoding='utf-8') as f:
        rows = json.load(f)
    out = []
    for c in rows:
        for gb, gb_s in c['sizes']:
            one, first = len(c['sizes']) == 1, c.get('page', c['sizes'][0][0]) == gb
            x = {'name': c['name'] if one else '%s %d GB' % (c['name'], gb), 'of': c['name'], 'gb': gb, 'gb_s': gb_s, 'maker': c['maker'], 'kind': re.sub(r'\W+', '-', (c['name'] if first else '%s %d gb' % (c['name'], gb)).lower())}
            if c.get('shared'):
                x.update(shared=gb, gb=round(gb * (.75 if gb > 32 else 2 / 3), 1))   # what macOS lets a card take: llama.cpp prints it as recommendedMaxWorkingSetSize, 5.3 GB of 8, 10.7 of 16, 21.3 of 32, 27 of 36, 48 of 64
            speed = c.get('llama')
            speed = speed.get(str(gb)) if isinstance(speed, dict) else speed
            out.append(dict(x, **({'llama': speed} if speed else {}), **{k: c[k] for k in ('old', 'other', 'also', 'pci', 'src') if c.get(k)}, **({'page': 1} if c.get('page') == gb else {})))
    return out


def cards(a):
    """every card the page can be asked about: the atlas's own kinds first, then no card, then the best known of the catalogue"""
    if getattr(a, '_cards', None) is not None:
        return a._cards
    out = []
    for c in a.rows['cards'].values():
        if a.ours(c) and not c.get('gb') and c['kind'] not in NOT_CARDS:   # written down by its name alone: size and speed are its maker's
            c = dict(sized(c['name']) or {}, **c)
        if c.get('gb') and c.get('gb_s') and c['kind'] not in [x['kind'] for x in out]:   # a card nobody timed places no file: no speed is worked out on it
            out.append(dict({k: c.get(k) for k in ('kind', 'gb', 'gb_s', 'maker', 'box', 'usd', 'shared', 'taken', 'free_gb', 'free_note', 'quiet') if k not in ('usd', 'shared', 'taken', 'free_gb', 'free_note', 'quiet') or c.get(k)}, name=a.kinds.get(c['kind'], c['name']), ours=a.ours(c)))
    names = {word(x['name']) for x in out}
    dear = lambda c: dict(c, **{k: v for k, v in a.prices.get(c['kind'], {}).items()})   # usd: what one costs, and where that was read
    a._cards = [dear(c) for c in out + [{'kind': 'none', 'name': 'No card', 'gb': 0, 'gb_s': 0}] + [c for c in catalogue() if c.get('page') and word(c['name']) not in names and word(c['of']) not in names]]
    return a._cards


def sized(name):
    """what its maker says of a card called so: size, speed, maker; None when nobody knows it or it was sold in several sizes"""
    got = called(None, name)
    return {k: got[0][k] for k in ('gb', 'gb_s', 'maker', 'shared', 'src') if got[0].get(k)} if len(got) == 1 and got[0].get('maker') else None


def called(a, text):
    """the cards a person may mean by a name: a card of the atlas, else every size of the catalogue's card that is called exactly so. Never a neighbour:
    'RTX 4070' is not the RTX 4070 Ti. A size and a speed, 24x1008, is a card too"""
    size = re.match(r'^([\d.]+)x([\d.]+)$', str(text).strip())
    if size:
        return [{'kind': str(text), 'name': '%s GB read at %s GB/s' % size.groups(), 'gb': float(size.group(1)), 'gb_s': float(size.group(2))}]
    w, all_ = word(text), cards(a) if a else []   # None: no atlas is made yet
    bare = lambda s: re.sub(r'^(gtx|rtx|rx|arc|apple|tesla|instinct|quadro)+', '', word(s))   # 4070, P40, M4 Max
    more = [c for c in catalogue() if c['kind'] not in [x['kind'] for x in all_]]
    got = ([c for c in all_ if not c.get('of') and w in (word(c['kind']), word(c['name']))]
           or [c for c in all_ + more if w in [word(x) for x in (c['name'], c.get('of') or c['name'], *(c.get('also') or []))]]
           or [c for c in all_ + more if w in (bare(c['name']), bare(c.get('of') or c['name']))])
    said = re.match(r'(?i)(.*\S)[ ,]+\(?(\d+) ?GB\)?$', str(text).strip())   # "RTX 4070 12GB": the size said beside a name only chooses among those called so
    return got or [c for c in (called(a, said.group(1)) if said else []) if abs((c.get('shared') or c.get('gb') or 0) - int(said.group(2))) < 1]


def close(a, text):
    """names that hold this one or are held by it: to ask with, never to take"""
    w, every = word(text), [c for c in (cards(a) if a else []) + catalogue() if c.get('gb')]
    got = [c for c in every if len(w) > 2 and (w in word(c['name']) or word(c.get('of') or c['name']) in w)]
    if not got and re.search(r'mac|apple', str(text).lower()):   # "Mac 64 GB": the chip has the name, not the computer
        gb = re.search(r'\d+', re.sub(r'(?i)\bm\d+', '', str(text)))
        got = [c for c in every if c.get('maker') == 'apple' and (not gb or c.get('shared') == int(gb.group(0)))][::-1]
    return list(dict.fromkeys(c['name'] for c in got))[:8] or difflib.get_close_matches(str(text), [c['name'] for c in every], 5, .6)


def memories(a):
    """the amounts of memory that can be asked about, each read as fast as in the slowest computer of the atlas that has it"""
    out = {}
    for b in a.rows['boxes'].values():
        if b.get('gb') and b.get('gb_s') and (b['gb'] not in out or b['gb_s'] < out[b['gb']]['gb_s']):
            out[b['gb']] = {'gb': b['gb'], 'gb_s': b['gb_s'], 'of': b['name']}
    return [out[k] for k in sorted(out)] or [{'gb': g, 'gb_s': SLOW, 'of': None} for g in (32, 64, 128)]


def own(a, card):
    """the memory a card of ours stands beside"""
    b = next((b for b in a.rows['boxes'].values() if b['name'] == card.get('box')), None)
    return {**{k: b[k] for k in ('gb', 'gb_s', 'cores', 'how') if b.get(k)}, 'of': b['name']} if b and b.get('gb') and b.get('gb_s') else None


def parts(p):
    """GB of a file: read for every word (always), read in part (picked, the share of it), looked up and hardly read (table).
    A file of which only the size is known is read whole. None: not even the size is known"""
    if p.get('always') is not None:
        return {'always': p['always'], 'picked': p.get('picked') or 0, 'share': p.get('share') or 1, 'table': p.get('table') or 0}
    return {'always': p['gb'] - (p.get('table') or 0), 'picked': 0, 'share': 1, 'table': p.get('table') or 0} if p.get('gb') else None


def place(x, on, gb_s, keep=KEEP):
    """parts laid on these cards in order, the rest in the computer's memory -> GB on the cards, GB beside them, and the seconds the memories need for one word"""
    left, t, laid = [max(0, c['gb'] * GIB - keep) for c in on], 0, 0
    for size, share in ((x['always'], 1), (x['picked'], x['share'])):   # the cards in the order they are given
        for i, c in enumerate(on):
            put = min(size, left[i])
            if put > 0:
                left[i], size, laid, t = left[i] - put, size - put, laid + put, t + put * share / c['gb_s']
        t += size * share / gb_s
    off = x['always'] + x['picked'] - laid
    return {'on': laid, 'off': off if off > .05 else 0, 't': t, 'tight': bool(on) and off <= .05 and sum(left) < TIGHT * sum(c['gb'] * GIB for c in on)}


def _solo(a):
    """the jobs that all count the same: one chat, writing. Named by the atlas, else the job most single runs of a file have"""
    if a.writes:
        return a.writes
    jobs = [r['job'] for r in a.rows['runs'].values() if (r.get('pack') or r.get('gb')) and (r.get('agents') or 1) == 1]
    return [max(sorted(set(jobs)), key=jobs.count)] if jobs else []


def points(a):
    """the measured speeds of one chat that something can be worked out from: the best of each file in each place"""
    if getattr(a, '_points', None) is None:
        jobs, spec, best = _solo(a), {c['kind']: c for c in cards(a)}, {}
        boxes = {b['name']: b.get('gb_s') for b in a.rows['boxes'].values()}
        for r in a.rows['runs'].values():
            p, c = a.rows['packs'].get(r.get('pack')), a.rows['cards'].get(r.get('card'))
            if not p or not c or not r.get('value') or r['job'] not in jobs or (r.get('agents') or 1) != 1 or r.get('set_aside'):
                continue
            kinds = [k if k in spec else 'none' for k in r.get('on') or [c['kind']]]
            if a.ours(c) and not r.get('on') and c['kind'] not in NOT_CARDS and c['kind'] not in spec:   # a card of unknown size is not no card
                continue
            on, x, gb_s = [spec[k] for k in kinds if spec[k]['gb']], parts(p), boxes.get(r.get('box') or c.get('box')) or SLOW
            y = place(x, on, gb_s) if x else {'on': None, 'off': None, 't': None}
            q = {'run': r, 'pack': p['id'], 'model': p['model'], 'kinds': sorted(k for k in kinds if spec[k]['gb']), 'boxes': r.get('boxes') or 1, 'gb_s': gb_s, 'maker': on[0].get('maker') if on else None, **y}
            if q['t'] and r['value'] * q['t'] > MOST:   # nothing is worked out from a number the memories cannot hand over
                continue
            k = (q['pack'], *q['kinds'], q['boxes'], q['gb_s'] if q['off'] or not on else 0)
            held = lambda r: not engine.burst(r)
            if k not in best or (held(r), r['value']) > (held(best[k]['run']), best[k]['run']['value']):
                best[k] = q
        a._points = list(best.values())
    return a._points


def here(q, z):
    """was run q made in place z: the same cards, and where part of the file lies beside them, a memory as fast"""
    return q['kinds'] == z['kinds'] and q['boxes'] == z['boxes'] and (not (q['off'] or z['off']) and bool(z['kinds']) or abs(math.log(q['gb_s'] / z['gb_s'])) < .23)


def near(rows, z):
    """the run to work z out from, and what differs: first one difference, then as many cards, then a card of the same maker, then the time a word needs"""
    rows = [q for q in rows if q['model'] == z['model'] and q['boxes'] == z['boxes'] and q['t']]
    if not rows:
        return None, None
    at = lambda q: here(q, z) and bool(q['off']) == bool(z['off'])   # a file that lies whole on the card says little about one that does not
    q = min(rows, key=lambda q: ((q['pack'] != z['pack']) + (not at(q)), not at(q), bool(q['off']) != bool(z['off']), len(q['kinds']) != len(z['kinds']), q['maker'] != z['maker'], abs(math.log(q['t'] / z['t'])), q['run']['id']))
    return q, 'place' if q['pack'] == z['pack'] else 'file' if at(q) else 'both'


def reach(rows, z, least=3):
    """how many times what the memories allow other models did in this place, at the middle of at least so many"""
    got = {}
    for q in rows:
        if q['model'] != z['model'] and q['t'] and here(q, z) and bool(q['off']) == bool(z['off']):
            got[q['model']] = max(got.get(q['model'], 0), q['run']['value'] * q['t'])
    return statistics.median(got.values()) if len(got) >= least else None


def work_out(rows, z):
    """a speed for z from the runs -> (value, how, the nearest run); (None, None, None) when no run says anything"""
    q, how = near(rows, z)
    if q and bool(q['off']) != bool(z['off']):   # only one of the two lies whole on its cards: what another model lost here that way says more, when one was measured
        r = reach(rows, z, 1)
        return (r / z['t'], 'spill', None) if r else (q['run']['value'] * q['t'] / z['t'], 'spill', q)
    if q:
        return q['run']['value'] * q['t'] / z['t'], how, q
    r = reach(rows, z) if z['boxes'] == 1 else None
    return (r / z['t'], 'model', None) if r else (None, None, None)


def usual(a):
    """how far off a worked out speed is, for each way of doing it: every measured run worked out without itself -> n, the middle, and what 8 of 10 stay inside, in times"""
    if getattr(a, '_usual', None) is None:
        rows, off = [q for q in points(a) if q['t']], {'place': [], 'file': [], 'both': [], 'spill': [], 'model': []}
        for q in rows:
            rest = [x for x in rows if not (x['pack'] == q['pack'] and here(x, q))]
            v, how, _ = work_out(rest, q)
            r = reach(rest, q)
            for how, v in {how: v, 'model': r and r / q['t']}.items():
                if v:
                    off[how].append(math.exp(abs(math.log(v / q['run']['value']))))
        a._usual = {k: {'n': len(v), 'middle': round(statistics.median(v), 2) if v else None, 'most': round(sorted(v)[max(0, math.ceil(.8 * len(v)) - 1)], 2) if v else None} for k, v in off.items()}
    return a._usual


def trust(a, how):
    """usual() in a sentence"""
    if how == 'measured':
        return 'Measured.'
    if how == 'maker':
        return "Nothing like it is measured. What the makers' numbers allow without drafts: the program that runs it reaches a part of that."
    u = usual(a)[how]
    if u['n'] < ENOUGH:
        return 'Worked out from %s. Only %d measured run%s can be checked this way: too few to say how far off that is.' % (WHY[how], u['n'], 's'[:u['n'] != 1])
    return 'Worked out from %s. Done for %d runs we did measure, that was off by %.2g times at the middle, and 8 of 10 lay inside %.2g times. It takes a program that runs this file as well as that run did.' % (WHY[how], u['n'], u['middle'], u['most'])


def _runs(a, pack, z, several):
    """the runs of this file in this place, with one chat or with several, of the kinds of work the atlas ranks"""
    if getattr(a, '_crowds', None) is None:
        a._crowds = {}
        for r in a.rows['runs'].values():
            if r.get('pack'):
                a._crowds.setdefault(r['pack'], []).append(r)
    spec, gb_s, rows = {c['kind']: c for c in cards(a)}, {b['name']: b.get('gb_s') for b in a.rows['boxes'].values()}, []
    for r in a._crowds.get(pack, ()):
        c = a.rows['cards'].get(r.get('card'))
        if not c or not r.get('value') or r['unit'] != 'tok/s' or ((r.get('agents') or 1) > 1) != several or r.get('set_aside') or r['job'] not in (a.jobs or [r['job']]):
            continue
        kinds = sorted(k for k in r.get('on') or [c['kind']] if (spec.get(k) or {}).get('gb'))
        if here({'kinds': kinds, 'boxes': r.get('boxes') or 1, 'off': z['off'], 'gb_s': gb_s.get(r.get('box') or c.get('box')) or SLOW}, z):
            rows.append(r)
    return rows


def alone(a, pack, z):
    """the best run of one chat at real work, where the atlas has a harder kind than the one speeds are worked out from"""
    rows = [r for r in _runs(a, pack, z, False) if r['job'] not in _solo(a) and engine.but(a, r)[0] < 2]
    return engine.heads(a, rows)[0] if rows else None


def crowd(a, pack, z):
    """(the best run of this file in this place for as many chats as it can carry, or the one that shows it carries none) of the first kind of work measured
    with several. An easier kind is never put in the place of one that left each chat under the floor"""
    rows = _runs(a, pack, z, True)
    top = engine.heads(a, rows)[0] if rows else None
    return (None, top) if top and engine.but(a, top)[0] >= 2 else (top, None)


def by_job(a, pack, z):
    """{kind of work: {chats: the best run}} of this file in this place"""
    got = {}
    for r in _runs(a, pack, z, True) + _runs(a, pack, z, False):
        at, n = got.setdefault(r['job'], {}), r.get('agents') or 1
        if n not in at or r['value'] > at[n]['value']:
            at[n] = r
    return got


def together(a, pack, z):
    """how many tokens a second all chats get together, for each number of them that was measured with this file in this place: (job, {chats: run}).
    One kind of work, never two mixed: the first one with three numbers of chats, else with two. (None, {}) when there is none"""
    got = by_job(a, pack, z)
    job = min((j for j in got if len(got[j]) > 1), key=lambda j: (len(got[j]) < 3, engine.in_order(a, j)), default=None)
    return job, dict(sorted(got.get(job, {}).items()))


def shared(at, n):
    """tokens a second for n chats, from {chats: tokens a second} with fewer and with more. One word for each of n chats takes a fixed time and a
    time for each chat; the two are read off the measured numbers. None outside of them: there it was often off by 1.9 times"""
    if len(at) < 2 or not min(at) < n < max(at):
        return None
    rows = [(k, k / v) for k, v in at.items()]
    w = [1 / t ** 2 for _, t in rows]
    x, y = (sum(q * r[i] for q, r in zip(w, rows)) / sum(w) for i in (0, 1))
    each = max(0, sum(q * (k - x) * (t - y) for q, (k, t) in zip(w, rows)) / sum(q * (k - x) ** 2 for q, (k, _) in zip(w, rows)))
    fixed = y - each * x
    if fixed < 0:
        fixed, each = 0, sum(q * k * t for q, (k, t) in zip(w, rows)) / sum(q * k * k for q, (k, _) in zip(w, rows))
    return n / (fixed + each * n)


def shared_off(a):
    """how far off shared() is: every measured number between two others, worked out without itself -> n, the middle, what 8 of 10 stay inside, in times"""
    if getattr(a, '_shared', None) is None:
        off, seen = [], set()
        for q in points(a):
            k = (q['pack'], *q['kinds'], q['boxes'], bool(q['off']))
            if k in seen:
                continue
            seen.add(k)
            for at in by_job(a, q['pack'], dict(q, off=q['off'] or 0)).values():
                at = {n: r['value'] for n, r in at.items()}
                for n in at:
                    v = shared({m: x for m, x in at.items() if m != n}, n)
                    if v:
                        off.append(math.exp(abs(math.log(v / at[n]))))
        a._shared = {'n': len(off), 'middle': round(statistics.median(off), 2), 'most': round(sorted(off)[math.ceil(.8 * len(off)) - 1], 2)} if off else {'n': 0, 'middle': None, 'most': None}
    return a._shared


def fitting(a, model, card, memory, n=1, boxes=1, keep=KEEP, plus=()):
    """every file of a model that runs here, with its speed: (those that fit, those that want more memory). keep: GB of a card its chats take;
    plus: other cards beside it, of any kind"""
    rows, fit, over = points(a), [], []
    for p in engine.packs(a, model):
        x = parts(p)
        if p.get('whatif') or p.get('kind') not in PLAIN or p.get('needs') or p.get('only') and card.get('maker') not in p['only']:   # the model itself, in a file that runs
            continue
        got = None
        for k in range(1, n + 1):   # whole on one card: the second one runs a copy
            on = [card] * k + list(plus) if card['gb'] else []
            z = dict(place(x, on, memory['gb_s'], keep) if x else {'on': None, 'off': None, 't': None, 'tight': False}, kinds=sorted(c['kind'] for c in on), boxes=boxes if k > 1 else 1, gb_s=memory['gb_s'], model=model, pack=p['id'], maker=card.get('maker'))
            apart = keep > KEEP and x and bool(z['off']) != bool(place(x, on, memory['gb_s'])['off'])   # longer chats push a part of it off the card: what was measured here lay otherwise
            q = None if apart else next((q for q in rows if q['pack'] == p['id'] and here(dict(q, off=q['off'] or 0), dict(z, off=z['off'] or 0))), None)
            if x and z['off'] == 0 and card['gb'] or not x and q or k == n:
                got = (k, z, q, apart)
                break
        k, z, q, apart = got
        if not x and not q:
            continue
        if x and z['off'] + x['table'] > memory['gb'] * GIB * USABLE and not q:   # the table too: a file is not said to fit when a part of it would be read from the disk
            over.append((x['always'] + x['picked'], p, (z['off'] + x['table']) / USABLE / GIB - memory['gb']))
            continue
        at = dict(z, off=z['off'] or 0)
        many, thin = (None, None) if apart else crowd(a, p['id'], at)
        out = {'pack': p, 'z': z, 'copies': n // k, 'alone': None if apart else alone(a, p['id'], at), 'crowd': many, 'thin': thin, 'many': (None, {}) if apart else together(a, p['id'], at), 'size': x['always'] + x['picked'] if x else None}
        if q:
            out.update(how='measured', value=q['run']['value'], near=q['run'])
        else:
            v, how, y = work_out(rows, z)
            if not v:
                if boxes > 1 and k > 1:
                    continue   # what lies between two computers is not in the makers' numbers
                v, how = 1 / z['t'], 'maker'
            u = usual(a).get(how)
            far = u['most'] if u and u['n'] >= ENOUGH else max([w['most'] for w in usual(a).values() if w['n'] >= ENOUGH], default=None)
            out.update(how=how, value=v, near=y and y['run'], **({'low': v / far, 'high': v * far} if far and how != 'maker' else {}))
        fit.append(out)
    return fit, over


SHEET = .8        # share of a card's memory speed a pass over experts gets


def picks(a, model):
    """how often each expert of each layer is picked, as an engine writes it out: {"counts": [[...]], "k": picks a layer}. Beside them what the engine holds and reads,
    where known: first_gib (on the first card: what every step reads, the K/V of eight chats, its workspace), read_gib (read a step), hop_bytes (a word, a layer), and two sentences said with the sum: measured (what a play gave), note. None: nobody wrote them"""
    said = a.rows['models'][model].get('picks')
    if not said:
        return None
    path = record.inside(a.root, said)
    if not path:
        raise record.Refused('%s: %s' % (model, record.OUTSIDE))
    if not os.path.isfile(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def pool(a, model):
    """the cards of the house as one, for a model no one of them holds: the fastest holds what every step reads and the busiest experts, each lesser one only experts, the rarest on the slowest.
    None: there is one card, or one holds it all, or nobody wrote down what the file is made of"""
    every = sorted((c for c in cards(a) if c.get('ours') and c.get('gb') and c.get('gb_s') and c['kind'] not in NOT_CARDS and not c.get('quiet')), key=lambda c: -c['gb_s'])
    have = [p for p in engine.packs(a, model) if p.get('picked') and not p.get('needs')]
    if len(every) < 2 or not have:
        return None
    p = max(have, key=lambda p: (p['picked'], p['always']))
    holds = lambda c: c.get('free_gb') or c['gb'] * GIB - KEEP
    groups = [[c for c in every if c.get('maker') == maker] for maker in dict.fromkeys(c.get('maker') for c in every)]
    on = max(groups, key=lambda g: sum(map(holds, g)))   # no engine of ours splits across makers: those that hold most together
    room = [holds(c) for c in on]
    if p['picked'] + p['always'] <= max(room) or len(on) < 2:
        return None
    m = picks(a, model)
    held = m['first_gib'] * GIB if m and m.get('first_gib') else p['always']
    out = {'pack': p, 'cards': on, 'room': room, 'held': held, 'other': [c for c in every if c not in on], 'map': bool(m), 'note': (m or {}).get('note'), 'measured': (m or {}).get('measured'), 'over': held + p['picked'] - sum(room)}
    if not m:
        return out
    probs = [[min(1.0, m['k'] * x / sum(layer)) for x in layer] for layer in m['counts']]
    order = sorted(((x, i) for i, layer in enumerate(probs) for x in layer), reverse=True)
    size, total, at, parts = p['picked'] / len(order), sum(x for x, _ in order), 0, []   # GB an expert
    for i, c in enumerate(on):
        s = max(0, int((room[i] - (0 if i else held)) / size))
        parts.append(order[at:at + s])
        at += s
    rest = order[at:]
    out.update(share=[sum(x for x, _ in part) / total for part in parts], rest={'experts': len(rest), 'gb': len(rest) * size, 'share': sum(x for x, _ in rest) / total})
    read, ram = m['read_gib'] * GIB if m.get('read_gib') else p['always'], (own(a, on[0]) or {}).get('gb_s') or SLOW
    wires = [None] + [next((w for w in a.meta.get('wires') or () if set(w['ends']) >= {on[0].get('box'), c.get('box')}), None) if c.get('box') != on[0].get('box') else {'rtt_ms': 0} for c in on[1:]]
    out['wires'] = wires

    def speed(agents, hop):
        ms = 0
        for layer in range(len(probs)):
            each = []
            for j, part in enumerate(parts):
                here = [x for x, i in part if i == layer]
                asked = sum(1 - (1 - x) ** agents for x in here) * size
                none = 1
                for x in here:
                    none *= (1 - x) ** agents
                wire = wires[j] or {}
                rtt = wire['rtt_ms'] if wire.get('rtt_ms') is not None else hop or 0   # the guess only where nobody measured; no share there: nothing is asked of it
                far = 0 if not j else (1 - none) * (rtt + (agents * m.get('hop_bytes', 0) * 8e-6 / wire['gbps'] if wire.get('gbps') and not wire.get('with_bytes') else 0))
                each.append(far + 1e3 * asked / (on[j]['gb_s'] * SHEET))
            missing = sum(1 - (1 - x) ** agents for x, i in rest if i == layer) * size
            ms += 1e3 * read / len(probs) / (on[0]['gb_s'] * SHEET) + max(each) + 1e3 * missing / ram
        return agents * 1e3 / ms

    unmeasured = any(not (w or {}).get('rtt_ms') and (w or {}).get('rtt_ms') != 0 for w, s in zip(wires[1:], out['share'][1:]) if s)
    out['speed'] = [(hop, speed(1, hop), speed(8, hop)) for hop in ((.15, .6) if unmeasured else (None,))]
    return out


def answers(a, model, card, memory, n=1, boxes=1, keep=KEEP, plus=()):
    """at most three files for this question, each with the roles it is named for, and what else would fit with more memory"""
    floor = (a.floor or {}).get('value') or 0
    fit, over = fitting(a, model, card, memory, n, boxes, keep, plus)
    seen, picks = [f for f in fit if f['how'] == 'measured'], []
    top = max(seen or fit, key=lambda f: f['value'], default=None)
    same = [f for f in fit if f['size'] and f['value'] >= floor]
    large = max([f['size'] for f in same], default=0)   # files of nearly one size are equal here: then the measured one, then the faster
    near1 = max((f for f in same if f['size'] > .9 * large), key=lambda f: (f['how'] == 'measured', f['value']), default=None)
    new = max((f for f in fit if f['how'] in ('place', 'file') and seen and f['value'] > top['value']), key=lambda f: f['value'], default=None)
    many = [f for f in fit if f['crowd']]   # for several at once: only of the first kind of work anybody measured here
    many = [f for f in many if engine.in_order(a, f['crowd']['job']) == min(engine.in_order(a, x['crowd']['job']) for x in many)]
    wide = max(many, key=lambda f: f['crowd']['value'], default=None)
    for f, role in ((top, 'fastest' if seen else "the makers' numbers only" if top and top['how'] == 'maker' else 'fastest, worked out'), (wide, 'best for several at once'), (near1 if len(fit) > 1 else None, 'closest to the full model'), (new, 'may be faster, not tried here')):
        if f and f in picks:
            f['roles'].append(role)
        elif f and len(picks) < 3:
            f['roles'] = [role]
            picks.append(f)
    biggest = max([f['size'] for f in fit if f['size']], default=0)
    more = min((o for o in over if o[0] > biggest), key=lambda o: o[2], default=None)
    return {'answers': picks, 'fit': len(fit), 'more': {'pack': more[1], 'gb': math.ceil(more[2])} if more else None}


def short(p, model):
    """a file's name in a few words: without the model's, up to the first bracket or colon"""
    s = re.split(r' \(|: |; ', re.sub(re.escape(model['name']) + r'\s*', '', str(p['name'])))[0].strip()
    return s or str(p['name'])


def exam(a):
    """the exam most files took: only one and the same exam can stand on one scale"""
    n = {}
    for p in a.rows['packs'].values():
        for e in p.get('exams') or []:
            n[e['set']] = n.get(e['set'], 0) + 1
    return max(sorted(n), key=n.get) if n else None


def picture(a, card):
    """quality against speed on one card with the memory it stands beside: every file with that exam, its speed measured or worked out from a run of
    the same file or in the same place, and which of the measured no other beats in both; then the measured files without that exam. One kind of work: one chat, writing"""
    q, memory = exam(a), own(a, card) or memories(a)[0]
    dots, bare = [], []
    bad = lambda m: next(('%s: %.3g times that of %s' % (r['job'], r['value'], r['against']) for r in [engine.worse(a, m)] if r), None)
    for model in sorted({p['model'] for p in a.rows['packs'].values() if p.get('model') in a.rows['models']}) if q else ():
        for f in fitting(a, model, card, memory)[0]:
            p = f['pack']
            e = next((e for e in p.get('exams') or [] if e['set'] == q), None)
            more = next(({'right': e['right'], 'own': e.get('own'), 'how': e['set'][len(q) + 1:]} for e in p.get('exams') or [] if e['set'].startswith(q + ' with ')), None)   # the same problems, asked in a way that lets it do better
            if f['how'] == 'measured' or e and f['how'] in ('place', 'file'):
                (dots if e else bare).append({k: v for k, v in {'name': short(p, a.rows['models'][model]), 'model': a.rows['models'][model]['name'], 'how': f['how'], 'value': float('%.3g' % f['value']), 'low': f.get('low') and float('%.2g' % f['low']),
                                                                'high': f.get('high') and float('%.2g' % f['high']), 'right': e and e['right'], 'own': e and e.get('own'), 'more': e and more, 'when': f['near'].get('when') if f['how'] == 'measured' else None, 'pack': p['id'], 'worse': bad(a.rows['models'][model]['name'])}.items() if v})
    beats = lambda x, d: sum(x['right']) >= sum(d['right']) and x['value'] >= d['value'] and (sum(x['right']), x['value']) != (sum(d['right']), d['value'])
    known = [d for d in dots if d['how'] == 'measured']
    first = [d for d in known if not any(beats(x, d) for x in known)]
    for d in first + [d for d in dots if d not in known and not any(beats(x, d) for x in dots) and (not first or any(beats(d, x) for x in first))]:
        d['leads'] = 1   # a worked out one is named only where it would take the lead from a measured one
    if [d for d in bare if not d.get('worse')]:
        max([d for d in bare if not d.get('worse')], key=lambda d: (d['value'], d.get('when') or ''))['leads'] = 1
    return {'exam': q, 'of': next(e['of'] for p in a.rows['packs'].values() for e in p.get('exams') or [] if e['set'] == q), 'dots': sorted(dots, key=lambda d: d['value']), 'bare': sorted(bare, key=lambda d: d['value']), 'new': leads(a, card)} if dots else None


def quickest(a, model, card, memory=None):
    """our file of this model that writes fastest for one chat on this card, of the measured ones; None: none was"""
    return max((f for f in fitting(a, model, card, memory or own(a, card) or memories(a)[0])[0] if f['how'] == 'measured' and f['near'].get('agents', 1) == 1), key=lambda f: f['value'], default=None)


def shown(got):
    """the one answer a card is shown with beside other cards: its fastest measured file; with none measured the fastest worked out"""
    return max(got, key=lambda f: ((f['how'] == 'measured') * 2 + (f['how'] != 'maker'), f['value']))


def across(a, model, memory):
    """which card for this model: its fastest file for one chat on each card, beside so much memory, and what the card costs where that is known ->
    [{'card', 'f': the answer, 'usd', 'each': dollars for one token a second}], the fastest first"""
    out = []
    for c in cards(a):
        got = answers(a, model, c, memory)['answers']
        if got:
            f = shown(got)
            out.append({'card': c, 'f': f, 'usd': c.get('usd'), 'each': c['usd'] / f['value'] if c.get('usd') and f['how'] != 'maker' else None})
    return sorted(out, key=lambda x: (x['f']['how'] == 'maker', -x['f']['value']))


def leads(a, card):
    """the models of others that nobody packed yet, for one card: of the same shape as a model of ours (like), so our file of that one, made of the lead,
    would run as fast as ours was measured here -> [{'name', 'url', 'pack', 'value', 'run', 'stops'}]"""
    out, memory = [], own(a, card) or memories(a)[0]
    for d in a.rows['leads'].values():
        if d.get('like') not in a.rows['models'] or d.get('state') == 'closed' or any(engine.same_model(d['what'], m['name']) and any(p['model'] == i for p in a.rows['packs'].values()) for i, m in a.rows['models'].items()):
            continue
        f = quickest(a, d['like'], card, memory)
        if f:
            out.append({'name': d['what'], 'url': d['url'], 'pack': short(f['pack'], a.rows['models'][d['like']]), 'as': a.rows['models'][d['like']]['name'], 'value': float('%.3g' % f['value']), 'run': f['near']['id'],
                        'stops': engine.stops(a, d['what'], [c['id'] for c in a.rows['cards'].values() if c['kind'] == card['kind'] and a.ours(c)])})
    return sorted(out, key=lambda x: (-x['value'], x['name']))


def grid(a, model):
    """what the page may be asked of one model; worked out once"""
    if getattr(a, '_grids', None) is None:
        a._grids = {}
    if model not in a._grids:
        a._grids[model] = _grid(a, model)
    return a._grids[model]


def _grid(a, model):
    """every question the page can ask of one model, answered here once: g[card][memory][way] -> which of the answers"""
    out, seen, g = {'answers': [], 'files': {}, 'runs': {}, 'more': []}, {}, []

    def index(rows, x):
        k = json.dumps(x, sort_keys=True)
        if k not in seen:
            seen[k] = len(rows)
            rows.append(x)
        return seen[k]
    mem = memories(a)
    m = a.rows['models'][model]
    for c in cards(a):
        g.append([])
        for x in mem:
            g[-1].append([])
            for n, boxes in WAYS if c['gb'] else WAYS[:1]:
                got, cell = answers(a, model, c, x, n, boxes), []
                for f in got['answers']:
                    p = f['pack']
                    out['files'][p['id']] = dict({k: p[k] for k in ('gb', 'table', 'exams', 'same', 'format') if p.get(k)}, name=short(p, m), size=f['size'] and round(f['size'], 1), proof=p.get('proof') or [])
                    for r in (f['near'], f['alone'], f['crowd'], f['thin']):
                        if r:
                            out['runs'][r['id']] = r
                    cell.append(index(out['answers'], {k: v for k, v in {'file': p['id'], 'roles': f['roles'], 'how': f['how'], 'value': float('%.3g' % f['value']), 'low': f.get('low') and float('%.2g' % f['low']), 'high': f.get('high') and float('%.2g' % f['high']),
                                                                    'near': f['near'] and f['near']['id'], 'alone': f['alone'] and f['alone']['id'], 'crowd': f['crowd'] and f['crowd']['id'], 'thin': f['thin'] and f['thin']['id'], 'many': f['many'][0] and [f['many'][0], [[n, r['value']] for n, r in f['many'][1].items()]], 'copies': f['copies'] if f['copies'] > 1 else None, 'off': f['z']['off'] and round(f['z']['off'], 1), 'tight': f['z']['tight'] or None}.items() if v}))
                g[-1][-1].append([cell, index(out['more'], [short(got['more']['pack'], m), got['more']['gb']]) if got['more'] else -1] + ([cell[got['answers'].index(shown(got['answers']))]] if cell and n == 1 else []))
    return dict(out, g=g)
