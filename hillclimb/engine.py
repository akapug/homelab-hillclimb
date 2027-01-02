"""The questions. The command line and the page both ask these, so they cannot differ. No number is made here that the record does
not hold, except counts of records and the middle of recorded gains; both are labelled as such."""
import collections
import itertools
import datetime
import math
import re
import statistics

from .record import lower_is_better, short_id

ENOUGH = 5             # forecasts of one kind with a result; under it nobody can say how far off we usually are
QUIET_DAYS = 14        # an open lever older than this is not offered as work: it is named as silent
HOLD = 10              # minutes under load; a run that says it was shorter shows a burst, not what the card holds
HALF_DAYS = 3          # an open change is half as likely to be the next one after so many days: of 26 that were run from 2026-12-20 to 28, 24 had been written down in the 3 days before, of 40 older lines 2 were ever taken up
MINUTES = 60           # of the card a try takes, where nobody said how many
RUNNING_DAYS = 2       # a step said to be running, with no word for longer, is not offered as running
SETTLED = ('kept', 'closed')


def _days(a, b):
    try:
        return (datetime.date.fromisoformat(b[:10]) - datetime.date.fromisoformat(a[:10])).days
    except ValueError:
        return None


def newest(rows):
    """newest first; rows of one day in the order of the file, the last written first"""
    return [r for _, r in sorted(enumerate(rows), key=lambda t: (str(t[1].get('when') or '')[:10], t[0]), reverse=True)]


def told(x):
    """a field as words: a recipe tells its plain line in parts ({"what": .., "gave": ..}), and a list may stand where one word is usual"""
    parts = [x.get(k) for k in ('what', 'gave')] if isinstance(x, dict) and x.get('what') else x.values() if isinstance(x, dict) else x if isinstance(x, (list, tuple)) else [x]
    return (': ' if isinstance(x, dict) else ' ').join(str(p) for p in parts if p not in (None, ''))


def cards_of(row):
    c = row.get('cards') or row.get('card') or []
    return [c] if isinstance(c, str) else list(c)


def last(a):
    """what was measured last: levers with a measured result, or closed with the runs that say it"""
    ran = {r['lever'] for r in a.rows['runs'].values() if r.get('lever') and r.get('value') is not None}
    return newest([r for r in a.rows['levers'].values() if a.ours(r) and (r.get('measured') or r['state'] in SETTLED and r['id'] in ran)])


def closed(a):
    """what is closed and why: levers and plans"""
    plans = [dict(p, what=p['goal'], when=p.get('closed_when') or '', _plan=True) for p in a.rows['plans'].values() if p['state'] == 'closed' and a.ours(p)]
    return newest(plans + [r for r in a.rows['levers'].values() if r['state'] == 'closed' and a.ours(r)])


def in_order(a, job):
    return (a.jobs.index(job) if job in a.jobs else len(a.jobs), job)


def numbers(a, lever):
    """the runs that say what a lever gave: before and after, the job, how many agents"""
    return [r for r in a.rows['runs'].values() if r.get('lever') == lever]


def ahead(x, y):
    """is run x better than run y, of one job and unit"""
    return x['value'] < y['value'] if lower_is_better(x['unit'], x.get('better')) else x['value'] > y['value']


def burst(r):
    """why a run's speed is not what the card holds, in words; [] when nothing says so"""
    span = lambda m: '%d s' % round(m * 60) if m < 2 else '%.3g minutes' % m
    m, out = r.get('held_minutes'), [r['limit']] if r.get('limit') else []
    if r.get('ended') == 'heat':
        out.append('stopped by heat' + (' after ' + span(m) if m else ''))
    if r.get('paused'):
        out.append('paused %.0f %% of the time to cool' % (100 * r['paused']))
    if not out and r.get('watts') and m is not None and m < HOLD:
        out.append('a load of %s, not what the card holds' % span(m))
    return out


def but(a, r):
    """(0: it may lead; 1 and 2: only when nothing better placed is there, what a reader must know beside its number). 1: it cannot be held
    or was no real work (limit). 2: its slowest chat got less than the atlas's floor: a sum over many chats is no use at a speed nobody can work at.
    What the slowest chat got is said by the run (slowest), or is the number itself for one agent. Not said: a share of the sum that is
    under the floor already settles it, for the slowest got no more than its share; anything else is told as not known, never guessed.
    3: heat ended it, so the card did not hold that speed: any run that lasted goes before it"""
    n, floor, words = r.get('agents'), a.floor, burst(r)
    if r.get('ended') == 'heat':
        return 3, '. '.join(words)
    if not floor or r['unit'] != floor['unit'] or not n:
        return len(words), '. '.join(words)
    got = r['value'] if n == 1 else r.get('slowest')
    if got is None and r['value'] / n < floor['value']:
        words.append('%d chats share it, %.3g %s each: under the %g a chat needs' % (n, r['value'] / n, floor['unit'], floor['value']))
    elif got is None:
        return min(1, len(words)), '. '.join(words + ['what the slowest of the %d chats got is not in the record' % n])
    elif got < floor['value']:
        words.append(('the slowest chat got %g %s' if n > 1 else 'one chat got %g %s') % (got, floor['unit']) + ', under the %g a chat needs' % floor['value'])
    else:
        return len(words), '. '.join(words)
    return 2, '. '.join(words)


def leading(a, runs):
    """of these runs the ones that may lead: the best placed by but()"""
    first = min(but(a, r)[0] for r in runs) if runs else 0
    return [r for r in runs if but(a, r)[0] == first]


NUMBER = 'no one two three four five six seven eight nine ten eleven twelve'.split()


def passed(a, runs, top):
    """the higher number of the same job the best was preferred to, because its chats got less than the floor: '145 with six at once, 14 each'"""
    if but(a, top)[0] == 2:
        return ''
    said = lambda r: '%g with %s at once, %.0f each' % (r['value'], NUMBER[r['agents']] if r['agents'] < len(NUMBER) else r['agents'], r.get('slowest') or r['value'] / r['agents'])
    crowds = [r for r in runs if r['unit'] == top['unit'] and (r.get('agents') or 1) > 1 and r.get('ended') != 'heat']
    out, other = [said(max(rows, key=lambda r: r['value'])) for rows in [[r for r in crowds if r['job'] == top['job'] and ahead(r, top) and but(a, r)[0] == 2]] if rows], {}
    for r in crowds:   # a kind of work the atlas does not rank says what the card did there too: it may be the harder one
        if a.jobs and r['job'] not in a.jobs and r['value'] > other.get(r['job'], {'value': 0})['value']:
            other[r['job']] = r
    return '. '.join(out + [j + ': ' + said(r) for j, r in sorted(other.items())])


def heads(a, runs):
    """the best run of each job, the job asked first in front. A run that may not lead (but) does so only when its job has no other"""
    jobs = {}
    for r in runs:
        jobs.setdefault(r['job'], []).append(r)
    order = lambda j: (a.jobs.index(j) if j in a.jobs else len(a.jobs), lower_is_better(jobs[j][0]['unit'], jobs[j][0].get('better')), -len(jobs[j]))
    out = []
    for j in sorted((j for j in jobs if j in a.jobs or not a.jobs), key=order) or sorted(jobs, key=order):
        rows = leading(a, jobs[j])
        top = rows[0]
        for r in rows[1:]:
            top = r if r['unit'] == top['unit'] and ahead(r, top) else top
        out.append(top)
    return out


def best(a):
    """per card: 'heads', the best run of each job; every best run by job and number of agents; which speed changes were kept on
    this kind of card after the first head was measured, and which of that carries no number; and 'now', what the card serves today with
    the numbers read on it, which is another question than its best. The runs are asked, never written down as best."""
    out = []
    for c in a.rows['cards'].values():
        runs = [r for r in a.rows['runs'].values() if r.get('card') == c['id'] and r.get('value') is not None and not r.get('set_aside') and not r.get('quiet')]
        if c.get('quiet') and not runs:
            continue
        top = {}
        for r in runs:
            k = (r['job'], r.get('agents'), r['unit'])
            if k not in top or (-but(a, r)[0], ahead(r, top[k])) > (-but(a, top[k])[0], False):
                top[k] = r
        read = lambda s: [a.rows['runs'][i] for i in s.get('runs') or [] if i in a.rows['runs']]
        now = [dict(s, heads=heads(a, read(s)), read=read(s)) for s in a.rows['recipes'].values() if s.get('card') == c['id'] and s.get('since') and not s.get('until')]
        head = heads(a, runs)
        for s in now:   # the number to set beside the best ever: of the same job and number of agents when there is one
            s['at'] = next((r for ks in (('job', 'agents', 'unit'), ('agents', 'unit')) for r in s['read'] if head and all(r.get(k) == head[0].get(k) for k in ks)), (s['heads'] or [None])[0])
        after = [r['id'] for r in newest(a.rows['levers'].values()) if r['state'] == 'kept' and a.ours(r) and cards_of(r) == [c['kind']]
                 and (r['goal'] == 'speed' or 'speed' not in a.goals) and str(r.get('when') or '')[:10] > (head[0]['when'][:10] if head else '')]
        out.append({'card': c, 'heads': head, 'after': after, 'bare': [i for i in after if not numbers(a, i)], 'now': now, 'beside': beside(a, c, head) if head else {}, 'passed': passed(a, runs, head[0]) if head else '', 'runs': [top[k] for k in sorted(top, key=lambda k: (in_order(a, k[0]), k[1] or 0))]})
    return sorted(out, key=lambda x: (not a.ours(x['card']), not x['runs'], not x['now']))


def table(a, goal=None):
    """what was tried where: {kind of change: {kind of card: [kept, settled, all, ids]}}; every card kind of ours with a try is asked, so a pair nobody tried is a hole"""
    out = {m: {} for m in a.means}
    for r in newest(a.rows['levers'].values()):
        if goal and r['goal'] != goal:
            continue
        for k in cards_of(r):
            c = out.setdefault(r['means'], {}).setdefault(k, [0, 0, 0, []])
            c[0], c[1], c[2] = c[0] + (r['state'] == 'kept'), c[1] + (r['state'] in SETTLED), c[2] + 1
            c[3].append(r['id'])
    return {m: row for m, row in out.items() if row}


def holes(a, goal=None):
    """the pairs of a kind of change and a card of ours nobody tried, where it paid on another card: most often kept first, of kinds settled at least three times"""
    t, kinds = table(a, goal), list(dict.fromkeys(c['kind'] for c in a.rows['cards'].values() if a.ours(c)))
    out = []
    for m, row in t.items():
        ids = {i for c in row.values() for i in c[3]}   # a try on two cards counts once
        kept, settled = sum(a.rows['levers'][i]['state'] == 'kept' for i in ids), sum(a.rows['levers'][i]['state'] in SETTLED for i in ids)
        gains = sorted({i: came(a, a.rows['levers'][i]) for i in ids if a.rows['levers'][i]['state'] == 'kept' and came(a, a.rows['levers'][i])}.items(), key=lambda x: -x[1])
        out += [{'means': m, 'card': k, 'kept': kept, 'settled': settled, 'gain': round(statistics.median(x for _, x in gains), 2) if len(gains) > 2 else None, 'best': [i for i, _ in gains[:3]]}
                for k in kinds if k not in row and kept and settled > 2]
    return sorted(out, key=lambda h: (-(h['kept'] + 1) / (h['settled'] + 2), -(h['gain'] or 0), h['means'], h['card']))


def beside(a, card, head):
    """what stands beside a card's best at real work -> {'writes': its best run of a kind that only writes, 'ceiling': the newest limit somebody worked out for the
    same kind of work (a forecast with ceiling, card and job; never measured)}. The way from the best to them is what is left to climb"""
    top, out = head[0], {}
    if top['job'] not in a.writes:
        w = next((r for r in head[1:] if r['job'] in a.writes and r['unit'] == top['unit'] and but(a, r)[0] == 0 and ahead(r, top)), None)
        out.update({'writes': w} if w else {})
    c = max((f for f in a.rows['forecasts'].values() if f.get('ceiling') and f.get('card') == card['id'] and f.get('job') == top['job'] and f['unit'] == top['unit']), key=lambda f: (f['when'], f['id']), default=None)
    return dict(out, ceiling=c) if c else out


def power(a, card):
    """every speed read on this card at a known power limit, the lowest limit first; [] when it was only ever read at one"""
    rows = [r for r in a.rows['runs'].values() if r.get('card') == card['id'] and r.get('watts') and r.get('value') is not None and not r.get('set_aside')]
    unit = collections.Counter(r['unit'] for r in rows if not lower_is_better(r['unit'], r.get('better'))).most_common(1)
    rows = [r for r in rows if unit and r['unit'] == unit[0][0]]
    return sorted(rows, key=lambda r: (r['watts'], r['value'], r['id'])) if len({r['watts'] for r in rows}) > 1 else []


def holds(a, card):
    """how many watts the cooling of this card carries -> the run with the most watts that lasted HOLD minutes below every limit at which heat ended or
    paused one; None when no run says so, and also when heat never ended one: then the cooling is not what binds"""
    rows = [r for r in a.rows['runs'].values() if r.get('card') == card and r.get('watts') and not r.get('set_aside')]
    hot = min((r['watts'] for r in rows if r.get('ended') == 'heat' or r.get('paused')), default=None)
    return max((r for r in rows if hot and r['watts'] < hot and r.get('ended') == 'time' and (r.get('held_minutes') or 0) >= HOLD), key=lambda r: (r['watts'], r['held_minutes'], r['id']), default=None)


SIZE, FORMAT = re.compile(r'-\d+b(-?a\d+b)?(?=-|$)'), re.compile(r'(-(gguf|fp8|bf16|nvfp4|awq|gptq|gsq|rco|qat|ud|imatrix|autoround|exl[23]|mlx|int[48]|[48]bit|i?q[1-8](-\w+)?|w[48]a?\d*))+$')


def same_model(x, y):
    """do two names mean one model: a maker in front, the file format behind and a size only one of them says do not count"""
    x, y = (FORMAT.sub('', re.sub(r'[\s_]+', '-', re.sub(r'\s*\(.*?\)', '', str(n)).split('/')[-1].lower())) for n in (x, y))
    flat = lambda n: re.sub(r'[^a-z0-9]', '', n)
    return flat(x) == flat(y) or bool(SIZE.search(x)) != bool(SIZE.search(y)) and flat(SIZE.sub('', x)) == flat(SIZE.sub('', y))


def worse(a, model):
    """the newest run that set this model against another one we have (against), when it came out worse; a ratio (unit x) over or under 1"""
    r = next(iter(newest([r for r in a.rows['runs'].values() if r.get('against') and r['unit'] == 'x' and same_model(model, r.get('model'))])), None)
    return r if r and (r['value'] > 1 if lower_is_better(r['unit'], r.get('better')) else r['value'] < 1) else None


def pairs(a):
    """what was set side by side: runs that say against what, their value how many times (unit x), the newest first"""
    return newest([r for r in a.rows['runs'].values() if r.get('against') and r['unit'] == 'x' and r.get('value') and not r.get('set_aside')])


def wanted(a):
    """the models of others that may be worth a try, in the order to look at them: first those nothing stops, then those something stops (its words stand
    in stops), last those measured as worse. Inside each by their score, then the speed worked out for them"""
    slow = lambda r: [{'word': STOPS['slow'], 'why': '%g %s, under the %g a chat needs' % (r['value'], r['unit'], a.floor['value'])}] if a.floor and r.get('unit') == a.floor['unit'] and r['value'] < a.floor['value'] else []
    rows = [dict(r, stops=[{'word': STOPS.get(s['word'], s['word']), 'why': s['why']} for s in r.get('stops') or []] + slow(r)) for r in a.rows['leads'].values() if r.get('state') != 'closed' and r.get('value')]
    order = lambda r: 2 if any(s['word'] == STOPS['worse'] for s in r['stops']) else 1 if r['stops'] else 0
    return sorted(rows, key=lambda r: (order(r), -(r.get('score') or 0), -r['value'], r['id']))


STOPS = {'worse': 'measured worse', 'busy': 'card in use', 'heat': 'too hot', 'gone': 'card moved', 'slow': 'too slow'}


def stops(a, model, cards, watts=None):
    """why a recipe of this model on these cards is not GO, one line each: {'word': of STOPS, 'why'}. It fits is for others to say. watts: what
    its speed was read at, by the kind of card; not said is no reason"""
    out, r = [], worse(a, model)
    if r:
        out.append({'word': 'worse', 'why': '%s: %.3g times that of %s (%s)' % (r['job'], r['value'], r['against'], r['when'])})
    for c in dict.fromkeys(cards):
        now = [s for s in a.rows['recipes'].values() if s.get('card') == c and s.get('since') and not s.get('until') and not s.get('idle')]
        if now:
            out.append({'word': 'busy', 'why': 'the card serves %s' % now[0]['what']})
        h, w = holds(a, c), (watts or {}).get((a.rows['cards'].get(c) or {}).get('kind'))
        if h and w and w > h['watts']:
            out.append({'word': 'heat', 'why': 'its speed was read at %g W, the cooling holds %g W' % (w, h['watts'])})
    return out


def climb(a, b, today):
    """one card's climb for a picture: every measured speed of one kind of work with one model (the kind and model of its best ever),
    the best so far as steps, the speed changes kept on this kind of card that brought no number, and what runs now when it is a number of the same
    kind. Only numbers of the record: also the one a change was measured against, read the same day (was). A run that may not lead (but) is drawn
    but steps only when nothing else is there"""
    top = b['heads'][0] if b['heads'] else None
    if not top:
        return None
    same = lambda r: all(r.get(k) == top.get(k) for k in ('job', 'unit', 'model'))
    dots = sorted((r for r in a.rows['runs'].values() if r.get('card') == b['card']['id'] and r.get('value') is not None and not r.get('set_aside') and not r.get('quiet') and same(r)), key=lambda r: (r['when'], r['id']))
    dots = sorted([dict(r, id=r['id'] + '.before', value=r['before'], before=None, slowest=None, was=True) for r in dots if r.get('before')] + dots, key=lambda r: (r['when'], not r.get('was')))
    steps = []
    for r in leading(a, dots):
        if not steps or ahead(r, steps[-1]):
            steps = [s for s in steps if s['when'][:10] != r['when'][:10] or s.get('was') and not r.get('was')] + [r]
    ticks = [r['id'] for r in a.rows['levers'].values() if r['state'] == 'kept' and a.ours(r) and cards_of(r) == [b['card']['kind']] and (r['goal'] == 'speed' or 'speed' not in a.goals)
             and str(r.get('when') or '')[:10] <= today and not numbers(a, r['id'])]
    now = next((s['at'] for s in b['now'] if s['at']), None)
    return {'dots': dots, 'steps': [r['id'] for r in steps], 'ticks': ticks, 'now': now['id'] if now and same(now) else None}


def came(a, r):
    """how many times as good a settled or measured try came out, from its own numbers or from the result of its forecast; None: no number.
    A number that is no comparison (points, a bare speed) is not one"""
    if (r.get('gain') or {}).get('x'):
        return r['gain']['x']
    for f in a.rows['forecasts'].values() if r.get('id') else ():
        if f.get('lever') == r['id'] and f.get('measured') is not None and f['unit'] in ('x', '% change'):
            x = factor(f, f['measured'])
            return x and float('%.4g' % (1 / x if f.get('better') == 'less' else x))
    return None


def _tokens(s):
    return {w for w in re.findall(r'[a-z][a-z0-9-]{2,}|\d+\.\d+', str(s or '').lower())}


def _words(a):
    """the words of each lever's name, and how rare each is; kept with the atlas, whose record does not change while a page is made"""
    n = len(a.rows['levers'])
    if getattr(a, '_named', (None,))[0] != n:
        tokens = {i: _tokens(r.get('what')) for i, r in a.rows['levers'].items()}
        df = collections.Counter(w for t in tokens.values() for w in t)
        a._named = (n, tokens, {w: 1 / c for w, c in df.items()})
    return a._named[1:]


def alike(a, row):
    """tries of the same kind (same goal, same place of change) that were settled: how many were kept, what the kept ones gained,
    and the three nearest: most rare words of its name in common, a word more for the same kind of card, then the newest"""
    same = [r for r in a.rows['levers'].values() if r['state'] in SETTLED and r['id'] != row.get('id')
            and r['goal'] == row.get('goal') and r['means'] == row.get('means')]
    gains = sorted(r['gain']['x'] for r in same if r['state'] == 'kept' and (r.get('gain') or {}).get('x'))
    mine = set(cards_of(row))
    tokens, rare = _words(a)
    words = tokens.get(row.get('id')) or _tokens(row.get('what'))
    near = sorted(newest(same), key=lambda r: -sum(rare[w] for w in words & tokens[r['id']]) - (.3 if mine & set(cards_of(r)) else 0))
    told = {'n': len(same), 'kept': sum(r['state'] == 'kept' for r in same), 'gains': len(gains), 'middle': round(statistics.median(gains), 3) if gains else None}
    if a.meta.get('counted'):   # a record that tells a part of its tries says how often each kind helped over all of them
        told = a.meta['counted']['settled'].get('%s/%s' % (row.get('goal'), row.get('means'))) or dict(told, n=0, kept=0, gains=0, middle=None)
    return dict(told, near=[r['id'] for r in near[:3]])


def why(a, r, like):
    """why this try, and what it costs, each in one sentence for a person"""
    kind = 'This kind (%s, for %s)' % (str(a.means.get(r['means'], r['means'])).split(' (')[0].lower(), str(a.goals.get(r['goal'], r['goal'])).lower())
    mine = set(cards_of(r))
    here = [x for x in a.rows['levers'].values() if x['id'] != r.get('id') and x['goal'] == r['goal'] and x['means'] == r['means'] and mine & set(cards_of(x))]
    if like['n']:
        out = '%s was kept %d of %s%s' % (kind, like['kept'], '%d times' % like['n'] if like['n'] > 1 else 'one time', ' and gained %.2g times at the middle' % like['middle'] if like['gains'] > 2 else '')
    else:
        out = '%s was never settled before' % kind
    if mine:
        done = [x for x in here if x['state'] in SETTLED]
        other = [x for x in a.rows['levers'].values() if x['id'] != r.get('id') and x['means'] == r['means'] and mine & set(cards_of(x))]
        out += '; %s.' % (('tried on this card %s, for another goal' % ('%d times' % len(other) if len(other) > 1 else 'once') if other else 'never tried on this card') if not here else ('on this card kept %d of %d' % (sum(x['state'] == 'kept' for x in done), len(done)) if done else 'on this card nothing settled yet')
                          + (', %d not settled' % (len(here) - len(done)) if len(here) > len(done) else ''))
    else:
        out += '.'
    return out, r.get('cost') or a.costs.get(r['means']) or ''


def factor(f, v):
    """a number of a forecast as times; None when its unit cannot say (points can start at nothing)"""
    v = 1 + v / 100 if f['unit'] == '% change' else v
    return None if 'points' in f['unit'] or v <= 0 else v


def misses(f):
    """(how far the result lies from the number said, in percent of it, or None; was the result worse than said)"""
    said, got = factor(f, f['value']), factor(f, f['measured'])
    return abs(got / said - 1) * 100 if said and got else None, f['measured'] > f['value'] if lower_is_better(f['unit'], f.get('better')) else f['measured'] < f['value']


def usual(a, means):
    """how far off our forecasts of this kind of change were: every one that has a result, one number a change"""
    rows = [f for f in a.rows['forecasts'].values() if a.ours(f) and isinstance(f.get('measured'), (int, float))
            and (f.get('means') or (a.rows['levers'].get(f.get('lever')) or {}).get('means')) == means]
    off = [misses(f) for f in rows]
    far = [x for x, _ in off if x is not None]
    return {'n': len(rows), 'inside': sum(f['low'] <= f['measured'] <= f['high'] for f in rows), 'much': sum(w for _, w in off), 'off': statistics.median(far) if far else None}


def trust(u):
    """usual() in one sentence for a person"""
    if not u['n']:
        return 'No forecast for this kind has a result yet, so nobody can say how far off we are.'
    if u['n'] < ENOUGH:
        return 'Only %s for this kind %s a result, %d inside the range: too few to say how far off we usually are.' % ('one forecast' if u['n'] == 1 else '%d forecasts' % u['n'], 'has' if u['n'] == 1 else 'have', u['inside'])
    return 'Our forecasts for this kind: %d of %d inside the range%s; %d promised too much.' % (u['inside'], u['n'], ', usually %s off' % (('%.0f %%' if u['off'] >= 10 else '%.1f %%') % u['off']) if u['off'] is not None else '', u['much'])


def worth(r):
    """the order of next: gain times chance for each hour of the card, and less for a line that has lain. Gain: what the frozen forecast says, or else what the kept ones of its kind gained, less when
    few of them carry a number. Chance: the share kept on this kind of card, leaning on the share on every card while few were settled here. For ordering only; never shown"""
    f, like, here = r.get('forecast'), r['like'], r['here']
    x = factor(f, f['value']) if f and f['unit'] in ('x', '% change') else r.get('x')
    gain = math.log(max(1 / x if f and f.get('better') == 'less' else x, 1.001)) if x else math.log(max(r['means'] != 'other' and like['middle'] or 1, 1.02)) * (like['gains'] + 1) / (like['gains'] + 4)   # "other" is no kind: what one of them gained says nothing of the next
    return (here['kept'] + 2 * (like['kept'] + 1) / (like['n'] + 2)) / (here['n'] + 2) * gain / (r['minutes'] / 60) * .5 ** (max(r['age'] or 0, 0) / HALF_DAYS)


def kin(a, kind):
    """the kinds of card that take the same kernels: of one family, as the cards say themselves; at least the kind itself"""
    of = {c['kind']: c.get('family') for c in a.rows['cards'].values()}
    return {kind} | {k for k, f in of.items() if f and f == of.get(kind)}


near = lambda n: (round(abs(math.log(n / 4)), 6), -n)   # how far a number of agents is from four, the many of a small team
READS_IN = 'tokens read a second'   # the unit of a run that says how fast prompts are read, so no table mixes it with writing


def room(a, kind):
    """how far a kind of card is from what it could do -> [{'part', 'run', 'top', 'share'}]: writing for one, for four or the next number read, and for the most, against what its memory can carry
    of the bytes those words read (no words guessed ahead); reading prompts against its arithmetic. [] when no run names a file whose bytes are known and that lies whole on the card"""
    cards = {i: c for i, c in a.rows['cards'].items() if c['kind'] == kind and a.ours(c)}
    out, writes = [], {}
    for r in a.rows['runs'].values():
        c, p = cards.get(r.get('card')), a.rows['packs'].get(r.get('pack')) or {}
        if not c or not r.get('value') or r.get('set_aside') or r.get('ended') == 'heat' or r.get('on') or r.get('drafts'):   # drafts: words were guessed, so more came out than were read for
            continue
        n = r.get('agents')
        top = r.get('top')   # its source worked it out
        if not top and n and c.get('gb_s') and p.get('always') and p.get('picked') and p.get('share') and p.get('gb', 1e9) <= c.get('gb', 0):
            top = c['gb_s'] * n / (p['always'] + p['picked'] * (1 - (1 - p['share']) ** n))
        elif not top and n == 1 and c.get('gb_s') and r.get('gb') and r['gb'] <= c.get('gb', 0):
            top = c['gb_s'] / (r.get('reads') or r['gb'])
        if top and n and r['unit'] == 'tok/s' and (r['job'] in getattr(a, 'writes', ()) or r.get('gb')):
            if n not in writes or r['value'] / top > writes[n]['share']:
                writes[n] = {'part': 'writing for %s' % (NUMBER[n] if n < len(NUMBER) else n), 'agents': n, 'run': r, 'top': top, 'share': r['value'] / top}
    for n in sorted({n for n in (1, min((n for n in writes if n > 1), key=near, default=None), max(writes, default=None)) if n in writes}):
        out.append(writes[n])
    reads = [(r, cards[r['card']]['products'] * 1000 / a.rows['packs'][r['pack']]['products']) for r in a.rows['runs'].values() if r.get('unit') == READS_IN and r.get('card') in cards and not r.get('set_aside')
             and cards[r['card']].get('products') and (a.rows['packs'].get(r.get('pack')) or {}).get('products')]
    if reads:
        r, top = max(reads, key=lambda x: x[0]['value'])
        out.append({'part': 'reading prompts', 'agents': None, 'run': r, 'top': top, 'share': r['value'] / top})
    return out


def behind(a):
    """our cards by their distance from what their memory allows, the furthest first: [(kind, share, agents)], each at four agents or the number read nearest to it"""
    out = []
    for kind in dict.fromkeys(c['kind'] for c in a.rows['cards'].values() if a.ours(c)):
        got = [x for x in room(a, kind) if x['agents']]
        if got:
            x = min(got, key=lambda x: near(x['agents']))
            out.append((kind, x['share'], x['agents']))
    return sorted(out, key=lambda x: x[1])


def coded(a):
    """the place of change that means code for the card, by the words of this atlas"""
    return next((m for m in ('kernel', 'engine') if m in a.means), next(iter(a.means), 'other'))


def main_models(a, kind):
    """the models the best numbers of a kind of card were written with"""
    return {b['heads'][0].get('model') for b in best(a) if b['card']['kind'] == kind and b['heads']} - {None}


def where(a, kind):
    """the newest breakdown of each kind of work on this card with the model it writes best, or on one that takes the same kernels -> runs with parts: [{what, value, floor, times, means}], in the unit of the run"""
    out, main = {}, main_models(a, kind)
    for r in [*a.rows['runs'].values(), *a.profiles()]:
        k = (a.rows['cards'].get(r.get('card')) or {}).get('kind')
        if r.get('parts') and not r.get('set_aside') and k in kin(a, kind) and (k == kind or r['unit'] != '%'):   # the hours of another card are its own
            order = r.get('model') in main or not main, k == kind, r.get('at') or r['when'], r['id']
            if r['job'] not in out or order > out[r['job']][0]:
                out[r['job']] = order, r
    return [r for _, r in out.values()]


def over(p):
    """what a part takes over its floor; None where nobody worked its floor out: that is no floor of 0"""
    return max(p['value'] - p['floor'], 0) if p.get('floor') is not None else None


def tried(a, kind, goal, words, n=2):
    """what was tried and ended on this card, or on one that takes its kernels, and names the same thing, for this goal or in code: words that few tries hold count most, a word that every eighth holds says nothing"""
    _near(a, set(), [])   # counts the words once
    much, told, df = a._told
    mine = {w for w in _tokens(words) - VAGUE if 0 < df.get(w, 0) <= max(NAMED * much, 2)}
    rows = [(sum(math.log((much + 1) / df[w]) for w in mine & told[x['id']]), x) for x in newest(a.rows['levers'].values()) if x['state'] in SETTLED and x['id'] in told and (x['goal'] == goal or x['means'] == coded(a)) and set(cards_of(x)) & kin(a, kind)]
    return [x for s, x in sorted((t for t in rows if t[0]), key=lambda t: -t[0])[:n]]


KNOB = re.compile(r'(?<![\w/.-])(?:--)?([A-Za-z][\w-]{2,}?)=([\w.]*\w)|(?<![\w-])--([a-z][\w-]+) (\d[\w.]*\w|\d)')


def knobs(text):
    """the settings a text names with their value: {'stride=1024'}; one that is set to nothing is what a change is held against"""
    got = {((k or f).lower(), (v or n).lower()) for k, v, f, n in KNOB.findall(str(text or ''))}
    return {'%s=%s' % x for x in got if x[1] not in ('0', 'off', 'none', 'false')}


def before(a, kind, words, n=10, rows=None):
    """what to read before a trial: (stands, near). near: the tries that ended on this card, or on one that takes its kernels, the most alike first. stands: [(setting, try)], the same setting at the same value, tried and ended:
    a likeness of words alone is no such sign (one of eighteen was the same change, 2026-12-30)"""
    rows = [r for r in newest(a.rows['levers'].values()) if r['state'] in SETTLED and set(cards_of(r)) & kin(a, kind)] if rows is None else rows
    mine, stands = knobs(words), {}
    for r in rows if mine else ():
        for k in mine & knobs('%s %s' % (r['what'], r.get('note') or '')):
            stands.setdefault(k, r)
    near = sorted((x for x in _near(a, _tokens(words), rows) if x[0]), key=lambda x: -x[0])
    return sorted(stands.items(), key=lambda x: (x[1]['state'] == 'kept', x[0])), [r for _, _, r in near[:n]]


def outcomes(a, kind, goal, n=6):
    """the newest forecasts of a change on this card, or on one that takes its kernels, that have their result"""
    of = lambda f: a.rows['levers'].get(f.get('lever')) or {}
    rows = [f for f in a.rows['forecasts'].values() if a.ours(f) and of(f).get('goal') == goal and isinstance(f.get('measured'), (int, float)) and set(cards_of(f) or cards_of(of(f))) & kin(a, kind)]
    return sorted(rows, key=lambda f: str(f.get('scored') or f['when']), reverse=True)[:n]


def engines(a, kind):
    """programs of others made for this chip, tried by us or not: leads of kind engine, those for the very chip first; theirs: the speed their makers name, ours: what we wrote on that card"""
    out, kins = [], kin(a, kind)
    for d in a.rows['leads'].values():
        if d.get('kind') == 'engine' and d.get('state') != 'closed' and set(d.get('cards') or ()) & kins:
            t = d.get('theirs') or {}
            ours = max((r['value'] for r in a.rows['runs'].values() if t.get('value') and (a.rows['cards'].get(r.get('card')) or {}).get('kind') == t.get('card') and r.get('agents') == t.get('agents') and r.get('unit') == t.get('unit')
                        and r.get('value') and r['job'] in getattr(a, 'writes', ()) and r.get('ended') != 'heat' and not r.get('set_aside')), default=None)
            out.append(dict(d, ours=ours))
    out.sort(key=lambda d: (kind not in d['cards'], -((d.get('theirs') or {}).get('value') or 0)))
    return out


# what holds a change back, the part of the machine it works on. First read from its own words (a guess); a line that says brake=[...] is believed
BRAKES = {name: re.compile(words, re.I) for name, words in {
    'bus': r'pci-?e|\bbus\b|expert[- ]cache|moe-cache|cpu-share|n-cpu-moe|mixed[- ]bits|hot set|cpu[- ]lane|prefetch|\b(host|cold|remote|pinned)[- ]experts?\b|experts?\b[^.;]{0,90}\b(host|main memory|in ram|from ram|over|infiniband|do not fit|fetch|copy|copies)|two boxes',
    'card-reads': r'bandwidth|memory clock|read once|gb/s of the card|merged read',
    'compute': r'kernel|matrix unit|tensor core|\bgemm\b|\bxmx\b|compute',
    'kv-room': r'\bk/?v\b|kv[- ](cache|pool|room)|\bcontext\b|parked|snapshot',
    'processor': r'\bcpu\b|processor|host code|\bcores?\b|threads?\b',
    'disk': r'\bdisk\b|nvme|\bssd\b|page[- ]cache|o_direct|\bfile system\b',
    'network': r'infiniband|rdma|network|two boxes|another box|other box',
}.items()}


def brakes(row):
    said = row.get('brake')
    if said:
        return [said] if isinstance(said, str) else list(said)
    text = ' '.join(str(row.get(k) or '') for k in ('what', 'plain', 'note', 'why'))
    return [name for name, words in BRAKES.items() if words.search(text)]


def idle(a, kind=None):
    """what was proven and no program runs: a kept change that says idle={"why": ..., "pays": when it would}. The largest gain first; with a kind of card, that card's"""
    rows = [r for r in newest(a.rows['levers'].values()) if r.get('idle') and r['state'] == 'kept' and a.ours(r) and (not kind or kind in cards_of(r))]
    return sorted(rows, key=lambda r: -((r.get('gain') or {}).get('x') or 0))


def measured(a, kind, most=4):
    """what was measured to hold a card back, newest first, one for each model: a change that says braked={"what": ..., "when": the day it was measured}; then the part
    furthest over its floor in a breakdown of a step. -> [(day, model or job, what, the line's id or None)]"""
    out, seen = [], set()
    rows = [r for r in newest(a.rows['levers'].values()) if r.get('braked') and kind in cards_of(r) and a.ours(r)]
    for r in sorted(rows, key=lambda r: r['braked']['when'], reverse=True):
        if r.get('model') not in seen and len(seen) < most:
            seen.add(r.get('model'))
            out.append((r['braked']['when'], r.get('model'), r['braked']['what'], r['id']))
    for r in where(a, kind):
        part = max((p for p in r['parts'] if over(p)), key=over, default=None) if r['unit'] != '%' else None   # the hours of a day say when a card waits, not what holds a step
        if part:
            out.append((r['when'], r['job'], 'most over its floor: %s, %.3g of %.3g %s' % (part['what'], over(part), part['value'], r['unit']), None))
    return sorted(out, key=lambda x: str(x[0]), reverse=True)[:most + 1]


def braked(a, brake):
    """-> (living, dead): every change and recipe on that brake, whatever its card and model. Living: what it was worth, most first. Dead: the newest first"""
    rows = [r for n in ('levers', 'recipes') for r in newest(a.rows[n].values()) if a.ours(r) and brake in brakes(r)]
    dead = [r for r in rows if r.get('state') in ('closed', 'dead', 'blocked', 'parked')]
    living = sorted((r for r in rows if r not in dead), key=lambda r: (-((r.get('gain') or {}).get('x') or 0), r.get('state') != 'open', str(r.get('when') or '')))
    return living, sorted(dead, key=lambda r: str(r.get('when') or ''), reverse=True)


CARRIES = ('speed', 'room', 'cost')   # the goals of a change to what a card runs


FAR_OFF = 1.5   # so many times what we measured, a number others name is said first


def others(a, kind):
    """-> [(lead, our best run)] where others name a speed for a model on this kind of card that is more than FAR_OFF times the best we wrote with it, the same number of chats"""
    out = []
    for d in a.rows['leads'].values():
        t = d.get('theirs') or {}
        if d.get('state') == 'closed' or not (t.get('card') == kind and t.get('model') and t.get('value')):
            continue
        mine = [r for r in a.rows['runs'].values() if (a.rows['cards'].get(r.get('card')) or {}).get('kind') == kind and str(t['model']).lower() in str(r.get('model') or '').lower()
                and r.get('unit') == t.get('unit') and r.get('agents') == t.get('agents') and r.get('value') and not r.get('set_aside')]
        best_ = max(mine, key=lambda r: r['value'], default=None)
        if best_ and t['value'] > FAR_OFF * best_['value']:
            out.append((d, best_))
    return out


def elsewhere(a):
    """what paid on one kind of card and is asked of the others we have. A change to what the card runs, kept since a.meta 'carry_since' (not said: ever), is carried:
    a line of its own on every other card (word carry) until a line of that card says from= it, whatever its state: a try, kept, or closed with why not.
    Older ones, and the rest, are ideas: one for a kind of change nothing of which was ever tried on that card, for any goal (a try filed under another goal is a try)"""
    levers = list(a.rows['levers'].values())
    tried = {(k, g, r['means']) for r in levers for k in cards_of(r) for g in a.goals}
    answered = {(k, str(r['from']).split('/')[-1]) for r in levers if r.get('from') for k in cards_of(r)}
    since, around = str(a.meta.get('carry_since') or ''), a.around
    kept = [r for r in newest(levers) if r['state'] == 'kept' and len(cards_of(r)) == 1 and r['means'] != 'other']   # theirs too: what helped on their cards is an idea for ours, never carried
    fresh = [r for r in kept if a.ours(r) and r['goal'] in CARRIES and str(r.get('when') or '') >= since and r['means'] not in around.get(r['goal'], ())]
    paid = sorted((r for r in kept if (r.get('gain') or {}).get('x') and r not in fresh), key=lambda r: -r['gain']['x'])
    fresh.sort(key=lambda r: (str(r.get('when') or ''), (r.get('gain') or {}).get('x') or 0), reverse=True)
    out = []
    for kind in dict.fromkeys(c['kind'] for c in a.rows['cards'].values() if a.ours(c) and c['kind'] not in ('cpu', 'none') and not c.get('quiet') and not c.get('thing')):
        seen = set()
        for r in fresh + paid:
            carried = r in fresh
            k = (kind, r['goal'], r['means'])
            if kind in cards_of(r) or (kind, r['id'].split('/')[-1]) in answered or not carried and (k in tried or k in seen):
                continue
            seen.add(k)
            src = cards_of(r)[0]
            out.append({'kind': 'idea', 'id': 'idea-%s-%s' % (kind, r['id'].split('/')[-1]), 'cards': [kind], 'goal': r['goal'], 'means': r['means'],
                        'do': ('carry from %s: %s' % (a.kinds.get(src, src), r.get('plain') or r['what'])) if carried else 'Try it on the %s too: %s' % (a.kinds.get(kind, kind), r.get('plain') or r['what']),
                        'what': '%s for %s: no try on this card is recorded' % (a.means.get(r['means'], r['means']), str(a.goals.get(r['goal'], r['goal'])).lower()), 'from': r['id'], 'when': r.get('when'),
                        **({'word': 'carry'} if carried else {})})
    return out


def taken(r, today):
    """somebody holds it and says to be done within a week: who, by. A day that has passed holds nothing"""
    left = _days(today, str(r.get('by') or '')) if r.get('who') else None
    return left is not None and 0 <= left <= 7


def told_(a, r, today, known=None):
    """a try with what the record says of its kind written on it: how often kept, here and everywhere, its minutes, its age, its forecast"""
    r['like'] = alike(a, r)
    r['because'], r['cost'] = why(a, r, r['like'])
    done = [x for x in a.rows['levers'].values() if x['state'] in SETTLED and x['id'] != r['id'] and x['goal'] == r['goal'] and x['means'] == r['means'] and set(cards_of(x)) & set(cards_of(r))]
    r['here'] = {'n': len(done), 'kept': sum(x['state'] == 'kept' for x in done)}
    r['timed'] = 'own' if r.get('minutes') else 'rule' if r['means'] in a.minutes else None
    r['minutes'], r['age'] = r.get('minutes') or a.minutes.get(r['means'], MINUTES), _days(str(r.get('when') or ''), today)
    known = {} if known is None else known
    u = known[r['means']] = known.get(r['means']) or usual(a, r['means'])
    r['trust'], r['off'] = trust(u), u['off'] if u['n'] >= ENOUGH else None
    r['forecast'] = next((f for f in reversed(a.rows['forecasts'].values()) if f.get('lever') == r['id'] and f.get('measured') is None), None)
    r['running'], r['taken'] = r.get('running') or False, taken(r, today)
    return r


def next_(a, today):
    """-> {'rows': what was written down and not tried yet, in order, 'silent': open levers nobody touched for QUIET_DAYS, 'ideas': worked elsewhere}"""
    rows, silent = [], []
    for p in a.rows['plans'].values():
        if p['state'] == 'closed' or not a.ours(p):
            continue
        done = {x for q in a.rows['plans'].values() for s in q['steps'] if s['state'] == 'passed'
                for x in ([s['id']] if q is p else []) + [q['id'] + ':' + s['id']]}
        for s in p['steps']:
            quiet = _days(str(s.get('when') or ''), today) if s['state'] == 'running' else 0
            if s['state'] == 'running' or s['state'] == 'todo' and set(s.get('needs') or []) <= done:
                rows.append({'kind': 'step', 'id': p['id'] + ':' + s['id'], 'plan': p['id'], 'cards': cards_of(p), 'goal': p.get('for'),
                             'means': s.get('means') or p.get('means') or 'other', 'what': s['do'], 'do': s.get('act'), 'bar': s.get('bar'), 'stop': s.get('stop'), 'note': s.get('note'), 'proof': s.get('proof'),
                             'when': s.get('when'), 'cost': s.get('cost'), 'who': s.get('who'), 'by': s.get('by'), 'minutes': s.get('minutes'), 'running': s['state'] == 'running' and quiet is not None and quiet <= RUNNING_DAYS,
                             'quiet': quiet if quiet is None or quiet > RUNNING_DAYS else None})
    for r in newest(a.rows['levers'].values()):
        if r['state'] != 'open' or not a.ours(r):
            continue
        age = _days(str(r.get('when') or ''), today)
        (silent if age is None or age > QUIET_DAYS else rows).append(dict(r, kind='lever', running=False) if age is not None and age <= QUIET_DAYS else r)
    ideas = elsewhere(a)
    known = {}
    for r in rows + ideas:
        told_(a, r, today, known)
    # work that runs already, then what somebody holds for this week, then the order of worth(). Until 2026-12-28 what had a measurement of its own went first: the oldest lines, whose number was often "no gain"
    rows.sort(key=lambda r: (not r['running'], not r['taken'], str(r['by']) if r['taken'] else '', bool(r.get('quiet')), -worth(r)))
    # what is carried first, the newest first; then an idea by its own gain, shrunk by how often its kind was kept
    ideas.sort(key=lambda r: (0, 0) if r.get('word') == 'carry' else (1, -((r['like']['kept'] + 1) / (r['like']['n'] + 2) * math.log(a.rows['levers'][r['from']]['gain']['x']))))
    # the best idea for each kind of change first, then the second card of each, so one win does not fill the list
    seen = collections.Counter()
    for r in ideas:
        r['_turn'] = seen[r['from']]
        seen[r['from']] += 1
    ideas.sort(key=lambda r: r['_turn'])
    return {'rows': rows, 'silent': silent, 'ideas': ideas}


def advise(a, today, card=None, goal=None, words=''):
    """one call of a climber: next_, for one card and goal and without what runs or is held; 'held': those; 'said': the words of the climber's own idea, 'ended' and 'open' what the record holds like it"""
    n = next_(a, today)
    fits = lambda r: (not card or card in cards_of(r) or not cards_of(r) and not a.meta.get('reader')) and (not goal or r.get('goal') == goal)
    rows = [r for r in n['rows'] if fits(r)]
    free = [r for r in rows if not (r['running'] or r['taken'])]
    hand = sorted((r for r in a.frozen() if not card or card in cards_of(r)), key=lambda r: r['at'])   # somebody froze it and plays it: no try for another, whatever its goal is called
    hand = [r for r in hand if r.get('queued')] + [r for r in hand if not r.get('queued')][::-1]
    if card and goal in a.around:   # what the card itself writes: three changes of the engine, the pack or the settings, then two of the programs around the model, then the rest
        main = main_models(a, card)
        far = [r for r in free if r['means'] in a.around[goal]]
        away = [r for r in free if r not in far and main and r.get('model') and r['model'] not in main]
        near = [r for r in free if r not in far and r not in away]
        free = near[:3] + far[:2] + near[3:] + far[2:] + away
    near = sorted(((s, r) for s, k, r in _near(a, _tokens(words), newest(a.rows['levers'].values()) + a.frozen()) if k > 1 or s >= .2), key=lambda t: -t[0]) if words else []
    got = [r for s, r in near if s >= .13]
    return {'rows': free, 'hand': hand, 'held': [r for r in rows if r['running'] or r['taken']], 'ideas': [r for r in n['ideas'] if fits(r)], 'silent': [r for r in n['silent'] if fits(r)], 'said': words,
            'open': [r for r in got if r['state'] == 'open'][:2], 'ended': [r for r in got if r['state'] != 'open'][:3], 'unknown': unknown(a, words) if words else []}


VAGUE = set('small smaller other rest operations products prepares what them that text card words word written writing reading read before launches turn hours without work'.split())   # they stand in the name of a part and name nothing
NAMED = .125   # the same for the name of one part of the work, which is a word or two
COMMON = .04   # a word that more than so many of the changes hold (the, with, chats) says nothing of a likeness


def _near(a, words, rows):
    """how alike a change is to each of rows: the share of their telling words that both hold, rare ones counting more -> [(share, how many, row)]"""
    if getattr(a, '_told', (None,))[0] != len(a.rows['levers']):
        told = {i: _tokens(r.get('what')) | _tokens(r.get('plain')) for i, r in a.rows['levers'].items()}
        a._told = (len(told), told, collections.Counter(w for t in told.values() for w in t))
    n, told, df = a._told
    heavy = lambda t: sum(math.log((n + 1) / df.get(w, 1)) for w in t)
    mine = {w for w in words if df.get(w, 0) <= max(COMMON * n, 2)}
    out = []
    for x in rows:
        its = {w for w in (told[x['id']] if x['id'] in told else _tokens(x.get('what')) | _tokens(x.get('plain'))) if df.get(w, 0) <= max(COMMON * n, 2)}
        both = mine & its
        out.append((heavy(both) / math.sqrt(heavy(mine) * heavy(its)) if both else 0, len(both), x))
    return out


def ended(a, r, n=2):
    """what was closed near a change: telling words in common, nearer when it is the same place of change or the same kind of card. Nothing, rather than a line that only shares a common word"""
    mine = set(cards_of(r))
    near = _near(a, _tokens(r.get('what')) | _tokens(r.get('plain')), [x for x in newest(a.rows['levers'].values()) if x['state'] == 'closed' and x['id'] != r.get('id')])
    scored = [(s + .06 * (x['means'] == r['means']) + .03 * bool(mine & set(cards_of(x))), x) for s, k, x in near if k > 1 or s >= .2]
    return [x for s, x in sorted(scored, key=lambda t: -t[0])[:n] if s >= .13]


def lately_ended(a, r):
    """the newest of its own kind that was closed, for a try nothing closed is like"""
    return next((x for x in newest(a.rows['levers'].values()) if x['state'] == 'closed' and x['id'] != r.get('id') and x.get('when') and (x['goal'], x['means']) == (r['goal'], r['means']) and set(cards_of(x)) & set(cards_of(r))), None)


def together(rows):
    """of the open changes in next_'s order the best two for each card and goal: one model, two places of change that were settled before. Both are open, so nobody has a result of the two in
    one run. Put together first; take one out again only when it is worth knowing which did it"""
    free = [r for r in rows if r['kind'] == 'lever' and not r['taken'] and len(cards_of(r)) == 1 and (r.get('do') or r.get('plain')) and r['like']['n'] >= ENOUGH and r['means'] != 'other']
    best = {}
    for x, y in itertools.combinations(free, 2):
        k = (cards_of(x)[0], x['goal'])
        if k == (cards_of(y)[0], y['goal']) and x['means'] != y['means'] and x.get('model') == y.get('model'):
            w = worth(x) + worth(y)
            if w > best.get(k, (0,))[0]:
                best[k] = w, x, y
    return [{'cards': [k[0]], 'goal': k[1], 'ids': [x['id'], y['id']], 'do': [(r.get('do') or r['plain']).rstrip('.') for r in (x, y)]} for k, (_, x, y) in sorted(best.items(), key=lambda e: -e[1][0])]


def tools(a, at):
    """the calculators and gates of this house that belong here; at: try, fits, card or forecasts"""
    return [t for t in a.tools if t.get('at') == at and t.get('line')]


def _docs(a):
    every = lambda v: ' '.join(map(str, v.values())) if isinstance(v, dict) else str(v or '')
    text = lambda r: ' '.join(every(r.get(k)) for k in ('what', 'plain', 'goal', 'means', 'note', 'why', 'model', 'engine', 'job', 'cards', 'card')).lower() + ' ' + str(r['id']).split('/')[-1]
    return [(n, r, text(r)) for n in ('levers', 'plans', 'runs', 'recipes', 'leads') for r in [*a.rows[n].values(), *(a.frozen() if n == 'levers' else ())]]


def _asked(words):
    return [w for w in re.findall(r'[\w.-]*\w', words.lower()) if len(w) > 1]


def _holds(text, w):
    """a name with a digit in it (f61, q4) stands there whole: a part of a checksum is no answer; another word may be the beginning of one"""
    return w in text and bool(re.search(r'(?<![\w])' + re.escape(w) + (r'(?!\w)' if re.search(r'\d', w) else ''), text))


def unknown(a, words):
    """those of the words that no line of the record holds"""
    docs = _docs(a)
    return [w for w in _asked(words) if not any(_holds(t, w) for _, _, t in docs)]


def like_words(a, words, limit=12, card=None):
    """records whose text holds the words, rare words first; with a kind of card those alone that name it"""
    docs, q = _docs(a), _asked(words)
    has = {w: [_holds(t, w) for _, _, t in docs] for w in q}
    df = {w: sum(has[w]) for w in q}
    scored = [(sum(1 / (1 + df[w]) for w in q if has[w][i]), sum(has[w][i] for w in q), n, r) for i, (n, r, _) in enumerate(docs)]
    hits = sorted((s for s in scored if s[1]), key=lambda s: (-s[1], -s[0], s[3].get('when') or ''))
    kind = lambda c: (a.rows['cards'].get(c) or {}).get('kind', c)
    return [(n, r) for _, _, n, r in hits if not card or card in map(kind, cards_of(r))][:limit]


def models(a):
    """[(model, its recipes)], the model with the newest recipe first; a recipe names its model by id"""
    of = collections.defaultdict(list)
    for r in a.rows['recipes'].values():
        if r.get('state') and r.get('model') in a.rows['models']:
            of[r['model']].append(r)
    return sorted(((m, of[i]) for i, m in a.rows['models'].items() if of[i] or packs(a, i)), key=lambda t: max((str(r.get('when') or '') for r in t[1]), default=''), reverse=True)


def packs(a, model):
    """the files a model comes in, the largest first"""
    return sorted((p for p in a.rows['packs'].values() if p['model'] == model), key=lambda p: -(p.get('gb') or 0))


def descent(rows):
    """[(recipe, how far in)]: every recipe under the one it came from. The branch with the most after it goes on in the same column, below the
    others, which stand further in; one that came from several stands under the one with the longest history"""
    by, deep, kids, out, seen = {r['id']: r for r in rows}, {}, collections.defaultdict(list), [], set()
    parents = lambda r: [p for p in r.get('parents') or [] if p in by]

    def depth(i, way=()):
        if i not in deep:
            deep[i] = 1 + max([depth(p, way + (i,)) for p in parents(by[i]) if p not in way and p != i], default=-1)
        return deep[i]
    roots = []
    for r in rows:
        up = parents(r)
        kids[max(up, key=depth)].append(r['id']) if up else roots.append(r['id'])
    size = {}

    def count(i, way=()):
        if i not in size:
            size[i] = 1 + sum(count(k, way + (i,)) for k in kids[i] if k not in way)
        return size[i]
    todo = [(i, 0) for i in reversed(roots)]
    while todo:
        i, far = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        out.append((by[i], far))
        main = max(kids[i], key=count, default=None)
        todo += [(k, far + (k != main)) for k in [main] * (main is not None) + [k for k in reversed(kids[i]) if k != main]]
    return out + [(r, 0) for r in rows if r['id'] not in seen]   # a ring of parents has no first one


MAKERS = {'nvidia': 'NVIDIA', 'amd': 'AMD', 'intel': 'Intel', 'apple': 'Apple'}
CHANGES = 'What a change brings'
BESIDE = 'Processor helps'
CROWD = 4   # so many agents and more on a model larger than its card: there our sums came out high (misses)
LAST = 10   # so many of the newest say how well it goes now


def held(f):
    """did what was measured lie inside the range said before"""
    return f['low'] <= f['measured'] <= f['high']


def family(a, f):
    """whose hardware a forecast was about: the maker of its card. A line may name the maker itself, for a card that is in no computer of the atlas
    (a rented one). What a change will bring is another art than how fast a card is, and stands by itself: on 2026-12-26 four misses of tries on one
    Intel card read as if every speed said for an Intel card were wrong. A model that lies partly in main memory (beside) is worked on there by the processor,
    which other programs keep busy too: 8 of its last 10 speeds were missed on a card whose own last 10 all held"""
    if f.get('lever'):
        return CHANGES
    if f.get('beside'):
        return BESIDE
    card = a.rows['cards'].get(f.get('card'))
    maker = f.get('maker') or (card or {}).get('maker')
    return MAKERS.get(maker, maker) or ('No card' if not card else 'Processor' if card['kind'] in ('cpu', 'none') else card['name'])


def width(a, unit):
    """how wide a range in this unit had to be for 8 of 10 of our results: (how many have a result, that distance). In points and the like it is a
    distance from the number said, in all others the share of it"""
    rows = [f for f in a.rows['forecasts'].values() if a.ours(f) and not f.get('_raw') and f['unit'] == unit and isinstance(f.get('measured'), (int, float)) and ('points' in unit or f['value'])]
    off = sorted(abs(f['measured'] - f['value']) / (1 if 'points' in unit else abs(f['value'])) for f in rows)
    return len(off), off[max(0, math.ceil(.8 * len(off)) - 1)] if off else None


def crowded(a, f):
    """a forecast for 4 agents or more on a model no file of which lies whole on the card it was for"""
    r = a.rows['levers'].get(f.get('lever')) or {}
    if (f.get('agents') or 1) < CROWD or not r.get('model'):
        return False
    models = [i for i, m in a.rows['models'].items() if same_model(r['model'], m['name'])]
    files = [p['gb'] for i in models for p in packs(a, i) if p.get('gb')]
    cards = [c['gb'] for c in a.rows['cards'].values() if c.get('gb') and c['kind'] in cards_of(r)]
    return bool(files and cards) and min(files) > max(cards)


def sum_share(a, job):
    """our sums for that case came out too high: what came as a share of what was said, at the middle (geometric) of every scored one for this work ('writing only', or 'agent work':
    reading counted) -> (share, how many forecasts), None where none is scored. It moves with each result; a forecast is written down as the sum, not as this corrects it"""
    got = [f['measured'] / f['value'] for f in a.rows['forecasts'].values() if a.ours(f) and str(f.get('job')).lower() == str(job).lower() and f.get('unit') == 'tok/s'
           and f.get('value') and isinstance(f.get('measured'), (int, float)) and f['measured'] > 0 and crowded(a, f)]
    return (statistics.geometric_mean(got), len(got)) if got else None


def forecasts(a):
    """how good the forecasts were: scored ones inside their own range, and the day of the newest. lately: those with a result since the day the
    atlas names (forecasts_since), else all of them; by whose hardware it was, the worst first, each miss with its cause where one is written down"""
    if a.meta.get('counted'):
        return a.meta['counted']['forecasts']
    rows = [f for f in a.rows['forecasts'].values() if a.ours(f)]
    scored = [f for f in rows if isinstance(f.get('measured'), (int, float))]
    kinds, since = {k: usual(a, k) for k in a.means}, a.meta.get('forecasts_since') or ''
    late, by = [f for f in scored if not f.get('_raw') and str(f.get('scored') or f['when'])[:10] >= since], {}
    for f in late:
        by.setdefault(family(a, f), []).append(f)
    lately = {'since': since, 'n': len(late), 'inside': sum(map(held, late)), 'by': [
        {'name': k, 'n': len(fs), 'inside': sum(map(held, fs)), **({'ten': sum(map(held, fs[-LAST:]))} if len(fs) >= LAST and k != CHANGES else {}), 'last': [dict({k: f[k] for k in ('value', 'low', 'high', 'measured')}, on='/'.join(cards_of(f))) for f in fs[-LAST:]], 'missed': [{k: f.get(k) for k in ('what', 'value', 'low', 'high', 'unit', 'measured', 'missed') if f.get(k) is not None} for f in fs if not held(f)]}
        for k, fs in sorted(by.items(), key=lambda t: (sum(map(held, t[1])) / len(t[1]), -len(t[1]), t[0]))]} if late else None
    return {'lately': lately, 'n': len(rows), 'scored': len(scored), 'inside': sum(map(held, scored)),
            'kinds': [dict(u, means=k, text=trust(u)) for k, u in sorted(kinds.items(), key=lambda t: -t[1]['n']) if u['n']], 'waiting': [f['id'] for f in rows if f.get('lever') and f.get('measured') is None],
            'newest': max((str(f['when'])[:10] for f in rows), default='')}


def counts(a):
    if a.meta.get('counted'):
        return a.meta['counted']['counts']
    c = collections.Counter(r['state'] for r in a.rows['levers'].values() if a.ours(r))
    return {'levers': sum(c.values()), **{s: c[s] for s in ('open', 'kept', 'closed', 'noted')}, 'runs': sum(a.ours(r) for r in a.rows['runs'].values())}
