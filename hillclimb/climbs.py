"""Climbs: any number somebody wants better, a card or not. One file for each, only ever added to; a program that counts writes, a page reads.

They lie in climbs/ beside the record, or where it says (atlas.json "climbs"). NAME.jsonl holds lines of three kinds: what the climb
is (name), a number (value) with what was changed before it (did), and what comes next (next). climbs.json is the answer, written whole after
each write: a page needs nothing else. Climbs stay home: no export, no page and no merge carries them.
"""
import datetime
import json
import os
import re

from . import record

NAME = re.compile(r'^[a-z][a-z0-9-]{1,40}$')
WORDS = 6      # in the name of a climb
POINTS = 200   # of a curve; a longer one is thinned to its latest number in each stretch of time


def moment(said=None):
    """a day, or a time with its zone (none: this computer's), as UTC"""
    if said is None:
        t = datetime.datetime.now(datetime.timezone.utc)
    else:
        try:
            t = datetime.datetime.fromisoformat(said.replace('Z', '+00:00')).astimezone(datetime.timezone.utc)
        except ValueError:
            raise record.Refused('--at: 2026-12-27, or 2026-12-27T13:20')
        if t > datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=5):
            raise record.Refused('--at: %s has not come yet' % said)
    return t.strftime('%Y-%m-%dT%H:%M:%SZ')


def when(at):
    return datetime.datetime.fromisoformat(at.replace('Z', '+00:00'))


def home(root):
    """where the climbs of a record lie; HILLCLIMB_CLIMBS goes before, for a program that has no record at hand"""
    if os.environ.get('HILLCLIMB_CLIMBS'):
        return os.path.abspath(os.path.expanduser(os.environ['HILLCLIMB_CLIMBS']))
    path = os.path.join(root, 'atlas.json')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            said = json.load(f).get('climbs')
        if said:
            return os.path.normpath(os.path.join(root, os.path.expanduser(said)))
    return os.path.join(root, 'climbs')


def lines(folder, name):
    out = []
    with open(os.path.join(folder, name + '.jsonl'), encoding='utf-8') as f:
        for n, text in enumerate(f, 1):
            try:
                out.append(json.loads(text))
            except ValueError:
                raise record.Refused('%s.jsonl line %d is not JSON' % (name, n))
    return out


def names(folder):
    return sorted(f[:-6] for f in os.listdir(folder) if f.endswith('.jsonl')) if os.path.isdir(folder) else []


def entry(ident, rows, now=None):
    """one climb, worked out from its lines"""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    head, next_, values, did = {}, None, {}, {}
    for r in rows:
        if 'name' in r:
            head = r
        if 'next' in r:
            next_ = {'plain': r['next'], 'who': r.get('who'), 'by': r.get('by')} if r['next'] else None
        if 'value' in r:   # a later line for the same moment corrects the earlier one; null takes it back
            values[r['at']] = r['value']
        if r.get('did'):
            did[r['at']] = r['did']
    series = [(at, v) for at, v in sorted(values.items()) if v is not None]
    less = head['better'] == 'less'
    good = lambda a, b: a <= b if less else a >= b
    said = lambda p, i=0: {'value': p[1][i], 'at': p[0]} if p and i < len(p[1]) else None
    met = lambda v: len(v) >= len(head['goals']) and all(good(x, g['value']) for x, g in zip(v, head['goals']))
    # the best is one moment, never the best number of each: the reading that met most goals, among those the best first number, and of equal ones the earliest
    top = max(series, key=lambda p: (sum(good(x, g['value']) for x, g in zip(p[1], head['goals'])), -p[1][0] if less else p[1][0]), default=None)
    goals = [{'value': g['value'], 'what': g.get('what'), 'start': said(series[0] if series else None, i), 'best': said(top, i), 'now': said(series[-1] if series else None, i),
              'met': bool(series) and i < len(series[-1][1]) and good(series[-1][1][i], g['value'])} for i, g in enumerate(head['goals'])]
    ends = {when(at).astimezone().date(): v for at, v in series}   # what a day ended with
    day, held = now.astimezone().date() - datetime.timedelta(days=1), 0   # today is not over
    while day in ends and met(ends[day]):
        day, held = day - datetime.timedelta(days=1), held + 1
    days = head.get('days')
    last, steps = None, sorted(did)
    for n, at in enumerate(steps):   # the newest change after which the number got better
        before = [p for p in series if p[0] < at]
        after = [p for p in series if p[0] >= at and (n + 1 == len(steps) or p[0] < steps[n + 1])]
        if before and after and before[-1][1][0] != after[-1][1][0] and good(after[-1][1][0], before[-1][1][0]):
            last = {'plain': did[at], 'at': at, 'before': before[-1][1][0], 'after': after[-1][1][0]}
    span = (when(series[-1][0]) - when(series[0][0])).total_seconds() if series else 0
    curve = {len(series) > POINTS and round((when(at) - when(series[0][0])).total_seconds() / span * (POINTS - 1)) or at: [at, v[0]] for at, v in series}
    e = {'id': ident, 'name': head['name'], 'unit': head['unit'], 'better': head['better'], 'goals': goals, 'days': days, 'days_met': held if days else None,
         'state': 'no number' if not series else 'goal' if (held >= days if days else met(series[-1][1])) else 'climbing', 'start': goals[0]['start'], 'best': goals[0]['best'], 'now': goals[0]['now'],
         'stale_after': (when(series[-1][0]) + datetime.timedelta(hours=head['stale_hours'])).strftime('%Y-%m-%dT%H:%M:%SZ') if series and head.get('stale_hours') else None,
         'last': last, 'next': next_, 'who': head.get('who'), 'source': head.get('source'), 'curve': list(curve.values()),
         **{k: head[k] for k in ('tell', 'say') if head.get(k)}}
    return dict(e, line=plain(e))


def num(v):
    return ('{:,.0f}' if abs(v) >= 1000 else '{:.3g}').format(v)


def plain(e):
    """the climb in one sentence"""
    goal = '%s %s' % (' and '.join(num(g['value']) + (' (%s)' % g['what'] if g['what'] else '') for g in e['goals']), e['unit']) + (', %d days in a row (%d so far)' % (e['days'], e['days_met']) if e['days'] else '')
    if not e['now']:
        return '%s: no number yet, goal %s' % (e['name'], goal)
    each = lambda k: ' and '.join(num(g[k]['value']) for g in e['goals'] if g[k])
    out = '%s: %s %s, goal %s, best %s, began at %s' % (e['name'], each('now'), e['unit'], goal, each('best'), each('start'))
    return out + ('. Goal reached' if e['state'] == 'goal' else '')


def read(folder):
    return [entry(n, lines(folder, n)) for n in names(folder)]


def write(folder, ident, line, new=False):
    """one line more, and the answer for every page written anew"""
    if not NAME.match(ident):
        raise record.Refused('%s: a climb is named in small letters, digits and -' % ident)
    path = os.path.join(folder, ident + '.jsonl')
    if not new and not os.path.exists(path):
        raise record.Refused('no climb is named %s%s. A new one: climb %s --says "Plain name" --unit U --better more --goal N' % (ident, ' (there are: %s)' % ', '.join(names(folder)) if names(folder) else '', ident))
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, '.lock'), 'w') as lock:
        if record.fcntl:
            record.fcntl.flock(lock, record.fcntl.LOCK_EX)
        old = lines(folder, ident) if os.path.exists(path) else []
        e = entry(ident, old + [line])   # a line that cannot be read back is not written
        with open(path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(line, ensure_ascii=False) + '\n')
        tmp = os.path.join(folder, '.climbs.json')
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(read(folder), f, ensure_ascii=False, indent=1)
            f.write('\n')
        os.replace(tmp, os.path.join(folder, 'climbs.json'))
    return e


def number(word):
    try:
        v = float(word.replace(',', ''))
    except ValueError:
        return None
    return None if v != v or abs(v) == float('inf') else int(v) if v == int(v) else v


def define(folder, o):
    """what a climb is; said again, only what is said is new"""
    rows = lines(folder, o.id) if o.id in names(folder) else []
    old = next((r for r in reversed(rows) if 'name' in r), {})
    goals = []
    for g in o.goal or ():
        v, _, what = g.partition(':')
        if number(v) is None:
            raise record.Refused('--goal 8, or 8:"nine of ten"; one for each number that is written')
        goals.append(dict({'value': number(v)}, **({'what': what.strip()} if what.strip() else {})))
    row = dict(old, **{k: v for k, v in (('at', moment()), ('name', o.says), ('unit', o.unit), ('better', o.better), ('goals', goals), ('days', o.days), ('stale_hours', o.stale), ('who', o.who), ('source', o.source)) if v})
    say = {k: v for k, v in (('goal', o.say_goal), ('lost', o.say_lost)) if v}
    row.update({k: v for k, v in (('tell', o.tell), ('say', dict(old.get('say') or {}, **say))) if v})   # who is told, and the sentences: kept until said anew
    lack = [w for k, w in (('name', '--says "Plain name"'), ('unit', '--unit U'), ('better', '--better more or less'), ('goals', '--goal N')) if not row.get(k)]
    if lack:
        raise record.Refused('a new climb also needs ' + ', '.join(lack))
    if len(row['name'].split()) > WORDS:
        raise record.Refused('--says: at most %d words' % WORDS)
    return write(folder, o.id, row, new=True)


def reading(folder, ident, words, at=None, did=None):
    """one number for each goal, or none to take back the one of that moment"""
    row = {'at': moment(at)}
    if words == ['none'] and at:
        row['value'] = None
    elif words:
        row['value'] = [number(w) for w in words]
        if None in row['value']:
            raise record.Refused('%s: numbers, one for each goal' % ' '.join(words))
        want = len(next(e for e in read(folder) if e['id'] == ident)['goals']) if ident in names(folder) else 0
        if want and len(words) != want:
            raise record.Refused('%s has %d goal%s, so %d number%s' % (ident, want, 's' * (want > 1), want, 's' * (want > 1)))
    elif not did:
        raise record.Refused('a number, or --did "what was changed"')
    if did:
        row['did'] = did
    return write(folder, ident, row)


def told(folder):
    now = datetime.datetime.now(datetime.timezone.utc)
    return ['%s%s%s\n    %s%s' % (e['line'], '. NO NEW NUMBER since %s' % re.sub(r'(?<= )0(?=\d)', '', when(e['now']['at']).astimezone().strftime('%b %d, %I:%M %p')) if e['stale_after'] and when(e['stale_after']) < now else '',
                                  '. Moved last by: %s (%s to %s)' % (e['last']['plain'], num(e['last']['before']), num(e['last']['after'])) if e['last'] else '',
                                  e['id'], '. Next: %s%s' % (e['next']['plain'], ' (%s)' % ', '.join(x for x in (e['next']['who'], 'by ' + e['next']['by'] if e['next']['by'] else '') if x) if e['next']['who'] or e['next']['by'] else '') if e['next'] else '. Next: nobody has said')
            for e in read(folder)]
