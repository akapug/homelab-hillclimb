"""The page: a pure function of the record. build() -> {file: text}; check() computes it again and names what differs."""
import datetime
import glob
import hashlib
import json
import os
import re

from . import engine, first, fits, record

HERE = os.path.dirname(os.path.abspath(__file__))
SHOWN = 40        # rows of a list that are in the page itself; older ones are in parts by month, loaded when asked
STAMP = re.compile(r'<script id="data" type="application/json">(.*?)</script>', re.S)
KEEP = ('id', 'when', 'what', 'goal', 'means', 'state', 'word', 'plain', 'cards', 'box', 'model', 'engine', 'gain', 'label', 'do', 'note', 'why', 'reopen', 'proof', 'measured')


def software():
    h = hashlib.sha256()
    for name in ('record.py', 'engine.py', 'fits.py', 'cards.json', 'first.py', 'models.json', 'page.py', 'page.html'):
        with open(os.path.join(HERE, name), 'rb') as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def inputs(a):
    return dict(a.digest(), software=software())


def proofs(row):
    return [{k: v for k, v in p.items() if not k.startswith('_')} for p in row.get('proof') or []]


WANTED = ('id', 'what', 'url', 'when', 'pack', 'value', 'unit', 'low', 'high', 'first', 'stops', 'note', 'why')


RUN = ('id', 'when', 'job', 'agents', 'from', 'value', 'before', 'unit', 'better', 'model', 'recipe', 'what', 'limit', 'note', 'about', 'was', 'span', 'watts', 'drawn', 'held_minutes', 'ended', 'degrees', 'paused')


def run(a, r):
    return dict({k: r[k] for k in RUN if r.get(k) not in (None, '')}, proof=proofs(r), **{'limit': t for t in [engine.but(a, r)[1]] if t}, **({'low': 1} if engine.but(a, r)[0] >= 2 else {}))


def slim(a, r):
    out = {k: r[k] for k in KEEP if r.get(k) not in (None, '', [])}
    out['proof'] = proofs(r)
    if r['id'] in a.rows['levers']:
        got = [run(a, x) for x in engine.numbers(a, r['id'])]
        if got:
            out['numbers'] = got
        out['like'] = engine.alike(a, r)
        x = engine.came(a, r)
        if x:
            out['came'] = x
    return out


SETUP = ('id', 'when', 'what', 'plain', 'state', 'goal', 'cards', 'box', 'parents', 'gave', 'why', 'next', 'untried', 'ruled_out', 'mechanism', 'suspect', 'control', 'follows', 'parked', 'opens', 'verdict', 'note', 'uses', 'command', 'version')


PACK = ('id', 'name', 'gb', 'format', 'kind', 'quality', 'exam', 'speed', 'note', 'whatif')


def smarts(a, model):
    """how we read how smart a model is, in one line: the exam most of its files took, each file's right answers of how many, and the day of the last"""
    sat, judged = {}, model.get('judged')
    for p in engine.packs(a, model['id']):
        for e in p.get('exams') or []:
            sat.setdefault(e['set'], []).append((e['right'], e['of'], fits.short(p, model), e.get('when') or ''))
    if not sat:
        return judged
    name = max(sat, key=lambda s: (len(sat[s]), max(x[3] for x in sat[s])))
    rows = sorted(sat[name], key=lambda x: -x[0][1])
    said = ', '.join('%s %s' % (f, r[0] if r[0] == r[1] else '%d to %d' % tuple(r)) for r, _, f, _ in rows[:4])
    when = max(x[3] for x in rows)[:10]
    more = ['%d more file%s' % (len(rows) - 4, 's'[:len(rows) != 5])] * (len(rows) > 4) + ['%d other exam%s' % (len(sat) - 1, 's'[:len(sat) != 2])] * (len(sat) > 1)
    return (judged + ' ' if judged else '') + 'Smarts read by %s: %s right of %d%s%s.' % (name, said, rows[0][1], ', last %s' % when if when else '', ' (and %s)' % ', '.join(more) if more else '')


def part(model):
    """the file beside the page that holds one model's recipes"""
    return 'page/hillclimb-model-%s.json' % re.sub(r'[^\w-]+', '-', model['id'].split('/', 1)[-1])


def setup(a, r, far):
    """one recipe as the page shows it, with the tries made on it"""
    out = dict({k: r[k] for k in SETUP if r.get(k) not in (None, '', [])}, far=far, proof=proofs(r))
    tries = [x['id'] for x in engine.newest([x for x in a.rows['levers'].values() if x.get('recipe') == r['id']])]
    return dict(out, tries=tries) if tries else out


def asked(a, model):
    """the answers to 'what fits' for one model, or None when it has no file"""
    if not engine.packs(a, model):
        return None
    g = fits.grid(a, model)
    return dict(g, runs={i: run(a, r) for i, r in g['runs'].items()}, files={i: dict(p, proof=proofs(p)) for i, p in g['files'].items()}) if g['answers'] else None


def climb(a, c):
    """the picture of one card: runs of one kind of work, and which of them are steps of the best so far"""
    return c and dict(c, dots=[run(a, r) for r in c['dots']])


def data(a, built, folder):
    """what the page draws. built: the UTC time the build began; ages are counted from its day. folder: where the page lies; only the
    files of the record that lie there too can be asked later whether they are newer"""
    today = built[:10]
    last, closed, best, nxt = engine.last(a), engine.closed(a), engine.best(a), engine.next_(a, today)
    rows = {}
    need = [r for r in last[:SHOWN] + closed[:SHOWN] if not r.get('_plan')] + [a.rows['levers'][r['from']] for r in nxt['ideas']]
    near = [i for r in nxt['rows'] + nxt['ideas'] for i in r['like']['near']]
    since = [i for b in best for i in (engine.climb(a, b, today) or {}).get('ticks', [])[-12:]] + [i for b in best for i in b['after'][:12]]
    for r in need + [a.rows['levers'][i] for i in near + since]:
        rows[r['id']] = slim(a, r)
    names = {r['id']: [r['what'][:140], str(r.get('when') or '')[:10], r['state'], cards(r), r['goal'], (r.get('gain') or {}).get('x'), r.get('plain')]
             for r in a.rows['levers'].values()}
    plan = lambda p: dict(slim(a, dict(p, state='closed')), what=p['goal'], goal=p.get('for'), steps=len(p['steps']))
    for p in closed[:SHOWN]:
        if p.get('_plan'):
            rows[p['id']] = plan(p)
    step = lambda r: dict(slim(a, r), **{k: r[k] for k in ('kind', 'plan', 'bar', 'stop', 'running', 'quiet', 'taken', 'who', 'by', 'from', 'because', 'cost', 'trust', 'off', 'timed') if r.get(k)}, **({'minutes': r['minutes']} if r.get('timed') else {}), like=r['like'],
                          **({'forecast': {k: r['forecast'][k] for k in ('when', 'what', 'value', 'low', 'high', 'unit')}} if r['forecast'] else {}))
    return {'title': a.meta.get('title') or a.name, 'built': built, 'inputs': dict(inputs(a), **(a.meta.get('from') or {})), 'asks': sorted(f for f in ([re.sub(r'^(\.\./)+', '', f) for f in a.meta['from']] if a.meta.get('from') else a.files) if folder and os.path.exists(os.path.join(folder, f))), 'goals': a.goals, 'means': a.means, **({'first': f} if (f := first.shown(a)) else {}), **({'run': f} if (f := first.every(a)) else {}),
            'kinds': {c['kind']: a.kinds.get(c['kind'], c['name']) for c in a.rows['cards'].values()},
            'counts': engine.counts(a), 'forecasts': engine.forecasts(a), 'quiet_days': engine.QUIET_DAYS, 'jobs': a.job_words, **({'says': a.meta['job_says']} if a.meta.get('job_says') else {}),
            'last': [r['id'] for r in last], 'closed': [r['id'] for r in closed],
            'brake': {k: 'Held back by, measured %s%s: %s' % (str(x[0][0])[:10], ', %s' % x[0][1] if x[0][1] else '', x[0][2]) for k in sorted({c['kind'] for c in a.rows['cards'].values() if a.ours(c)}) if (x := engine.measured(a, k, 1))},
            **({'split': 'Two boxes as one: links of up to %.3g Gb/s are measured between ours. A split pays for a model neither card holds, and for one long prompt somebody waits for.' % a.meta['fastest_link']} if a.meta.get('fastest_link') else {}),
            'best': [{'card': dict({k: b['card'].get(k) for k in ('id', 'name', 'kind', 'box')}, **({'thing': 1} if b['card'].get('thing') else {})),
                      'now': [dict({k: s[k] for k in ('what', 'since', 'slot', 'note', 'idle') if s.get(k)}, at=run(a, s['at']) if s['at'] else None, read=[run(a, r) for r in s['read']], proof=proofs(s)) for s in b['now']],
                      **({'power': [dict(run(a, r), **({} if engine.burst(r) else {'holds': 1})) for r in p]} if (p := engine.power(a, b['card'])) else {}),
                      'climb': climb(a, engine.climb(a, b, today)), 'heads': [run(a, r) for r in b['heads']], 'after': b['after'], **({'writes': run(a, b['beside']['writes'])} if b['beside'].get('writes') else {}), **({'ceiling': dict({k: b['beside']['ceiling'].get(k) for k in ('value', 'unit', 'agents', 'when', 'what')}, proof=proofs(b['beside']['ceiling']))} if b['beside'].get('ceiling') else {}), 'passed': b['passed'], 'quality': next((fits.picture(a, c) for c in fits.cards(a) if c['kind'] == b['card']['kind'] and c['gb'] and c.get('ours')), None), 'bare': len(b['bare']), 'runs': [run(a, r) for r in b['runs']]} for b in best],
            'next': [step(r) for r in nxt['rows']], 'together': engine.together(nxt['rows']), 'ideas': [step(r) for r in nxt['ideas']], 'wanted': [dict({k: r[k] for k in WANTED if r.get(k) not in (None, '', [])}, cards=cards(r)) for r in engine.wanted(a)], 'pairs': [dict(run(a, r), against=r['against'], cards=r.get('on') or [a.rows['cards'][r['card']]['kind']]) for r in engine.pairs(a) if r['card'] in a.rows['cards']],
            'links': a.meta.get('links') or [], **({'away': 1} if a.meta.get('counted') else {'asked': 1} if a.meta.get('asked') else {}), **({'moved': a.meta['moved']} if a.meta.get('moved') else {}), 'tools': [{k: t[k] for k in ('at', 'does', 'line') if t.get(k)} for t in a.tools], **({'shared': fits.shared_off(a)} if a.rows['packs'] else {}), 'silent': [r['id'] for r in nxt['silent']],
            'stands': record.STANDS, 'left': record.LEFT, 'models': [dict({k: m[k] for k in ('id', 'name', 'family', 'size', 'about', 'proof') if m.get(k)}, part=part(m), **({'smarts': s} if (s := smarts(a, m)) else {}), **({'fits': 1} if asked(a, m['id']) else {}),
                      packs=len(engine.packs(a, m['id'])), recipes=[[r['state'], r.get('goal'), cards(r)] for r in rs]) for m, rs in engine.models(a)],
            'plans': {p['id']: {'goal': p['goal'], 'steps': [{k: s[k] for k in ('id', 'do', 'state', 'bar', 'needs') if s.get(k)} for s in p['steps']], 'leads': p.get('leads') or []} for p in a.rows['plans'].values() if p['state'] != 'closed'},
            'fits': {'usd': {c['kind']: [c['usd'], c.get('usd_note')] for c in fits.cards(a) if c.get('usd')}, 'cards': [[c['kind'], c['name'], c['gb'], next((i for i, m in enumerate(fits.memories(a)) if m == fits.own(a, c)), 0)] for c in fits.cards(a)], 'memories': fits.memories(a), 'write': (fits._solo(a) or ['one chat'])[0], 'bare': {c['kind']: fits.memories(a).index(m) for c in a.rows['cards'].values() if not c.get('gb') and not c.get('quiet') for m in [fits.own(a, c)] if m in fits.memories(a)}, 'trust': {k: fits.trust(a, k) for k in fits.WHY},
                     'most': {k: u['most'] for k, u in fits.usual(a).items() if u['n'] >= fits.ENOUGH}} if any(engine.packs(a, m) for m in a.rows['models']) else None,
            'tried': {g or '': {'table': engine.table(a, g), 'holes': engine.holes(a, g)} for g in [None, *a.goals]} if a.rows['levers'] else None, 'rows': rows, 'names': names}


def cards(r):
    return engine.cards_of(r)


def script(x):
    """JSON that is safe inside a script element"""
    return json.dumps(x, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c').replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')


def month(r):
    m = str(r.get('when') or '')[:7]
    return m if re.match(r'^\d{4}-\d\d$', m) else 'undated'


def build(a, folder=None, built=None):
    """{file: text} for the folder the page lies in, proof pages too. Only the public view of the atlas is ever drawn"""
    a = a.public()
    built = built or datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    d = data(a, built, folder)
    with open(os.path.join(HERE, 'page.html'), encoding='utf-8') as f:
        page = f.read()
    parts = {}
    for r in a.rows['levers'].values():
        parts.setdefault(month(r), {})[r['id']] = slim(a, r)
    for p in a.rows['plans'].values():
        if p['state'] == 'closed':
            r = dict(slim(a, p), what=p['goal'], goal=p.get('for'), when=p.get('closed_when'), steps=len(p['steps']))
            parts.setdefault('plans', {})[p['id']] = r
            d['names'][p['id']] = [p['goal'][:140], str(p.get('closed_when') or '')[:10], 'closed', cards(p), p.get('for'), None, None]
    out = {'page/' + k: v for k, v in a.extras().items()}
    out.update({part(m): json.dumps({'recipes': [setup(a, r, far) for r, far in engine.descent(rs)], 'packs': [dict({k: p[k] for k in PACK if p.get(k)}, proof=proofs(p)) for p in engine.packs(a, m['id'])], 'fits': asked(a, m['id'])}, ensure_ascii=False, separators=(',', ':')) for m, rs in engine.models(a)})
    out.update({'page/hillclimb-%s.json' % m: json.dumps(rows, ensure_ascii=False, separators=(',', ':')) for m, rows in parts.items()})
    out['hillclimb.html'] = page.replace('/*TITLE*/', d['title'].replace('<', '')).replace('/*DATA*/', script(d))
    return out


def write(files, folder):
    for path in glob.glob(os.path.join(glob.escape(folder), 'page', 'proof-*.html')):   # a note that may not be shown any more goes
        if 'page/' + os.path.basename(path) not in files:
            os.unlink(path)
    for name, text in files.items():
        path = os.path.join(folder, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + '.tmp', 'w', encoding='utf-8') as f:
            f.write(text)
        os.replace(path + '.tmp', path)


def check(a, folder):
    """[] when the page in folder is exactly what the record says now; else why not"""
    path = os.path.join(folder, 'hillclimb.html')
    if not os.path.exists(path):
        return ['hillclimb.html is not built']
    with open(path, encoding='utf-8') as f:
        text = f.read()
    m = STAMP.search(text)
    if not m:
        return ['hillclimb.html carries no stamp of its record']
    stamp = json.loads(m.group(1))
    now = inputs(a)
    late = sorted(k for k in set(now) | set(stamp['inputs']) if now.get(k) != stamp['inputs'].get(k))
    if late:
        return ['hillclimb.html (built %s) is older than its record: %s changed since' % (stamp['built'], ', '.join(late))]
    bad = []
    for name, want in build(a, folder, stamp['built']).items():
        got = None
        if os.path.exists(os.path.join(folder, name)):
            with open(os.path.join(folder, name), encoding='utf-8') as f:
                got = f.read()
        if got != want and len(bad) < 5:
            bad.append('%s shows something the record does not hold' % name if got is not None else '%s is missing' % name)
    return bad
