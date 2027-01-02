"""An atlas on disk: a folder with atlas.json and one file of lines for each noun.

A line is one record. A later line with the same id replaces the earlier one when read; nothing is erased, so the file is the history.
A long file may be cut into parts (runs.0001.jsonl, ...), read before the open one. atlas.json names the atlas ("name"), and every id
begins with that name, so two atlases never claim one id. An atlas whose record still lives in older files names a "reader": a python
file in the same folder with open_atlas(root, meta). merge() copies another atlas beside this one (imports/NAME/) and never runs its reader.
"""
import datetime
import difflib
import glob
import hashlib
import importlib.util
import json
import os
import re
import shutil
import tempfile

try:
    import fcntl
except ImportError:   # Windows has none: there two programs that write one record in the same moment are not kept apart
    fcntl = None

SCHEMA = 1
# noun -> the fields a line must carry. Everything else is free, and shown as written.
NOUNS = {'boxes': ('id', 'name'), 'cards': ('id', 'name', 'kind'), 'models': ('id', 'name'), 'packs': ('id', 'model', 'name'),
         # one way to run a model, and what it came from (parents), how it stands (state) and why. With a card, "since" and no "until": what the
         # card serves now; "runs": the numbers read on it; "idle": nothing serves
         'recipes': ('id', 'what'),
         'runs': ('id', 'when', 'card', 'job', 'value', 'unit', 'proof'),
         'levers': ('id', 'when', 'what', 'goal', 'means', 'state'), 'forecasts': ('id', 'when', 'what', 'value', 'low', 'high', 'unit'),
         'plans': ('id', 'goal', 'state', 'steps'), 'leads': ('id', 'what', 'url')}
# the names of other lines a line may carry: such a line must be there, a name nobody knows is dropped by every question without a word
NAMES = {'runs': {'pack': 'packs', 'lever': 'levers'}, 'forecasts': {'lever': 'levers'}, 'leads': {'like': 'models'}}   # like: a model of the same shape, whose packing would fit the lead
# open: still to be settled. kept / closed: settled. noted: measured, and neither kept nor closed.
STATES = ('open', 'kept', 'closed', 'noted')
# how a recipe stands. LEFT: something can still be tried on it
STANDS = {'live': 'serving', 'open': 'room left', 'caveat': 'has a catch', 'suspect': 'setting in doubt', 'planned': 'planned', 'untested': 'not tried', 'blocked': 'stuck',
          'kept': 'stands', 'parked': 'set aside', 'dead': 'ended'}
LEFT = ('open', 'caveat', 'suspect', 'planned', 'untested', 'blocked')
# what gets better, and where a change is made. An atlas may bring its own lists (atlas.json "goals", "means").
# how a run on a power limit ended. A run may say: watts (the limit set on the card), drawn (what it took), held_minutes, ended, degrees (the hottest it got),
# paused (the share of the time it waited to cool, .12). against: a run that set its model beside another one of ours, its value a ratio (unit x)
ENDED = {'time': 'as long as it was asked to', 'heat': 'stopped by heat', 'error': 'stopped by an error', 'stopped': 'stopped by hand'}
GOALS = {'speed': 'Speed', 'room': 'Room', 'smarts': 'Smarts', 'reliability': 'Reliability', 'reach': 'Reach', 'cost': 'Cost'}
MEANS = {'recipe': 'Recipe', 'engine': 'Engine', 'pack': 'Number format', 'placement': 'Where the weights live', 'other': 'Other'}
NAME = re.compile(r'^[a-z0-9][a-z0-9-]{0,40}$')
DAY = re.compile(r'^\d{4}-\d\d-\d\d')
LINK = re.compile(r'^(https?://|[\w./-]+(#[\w./-]*)?$)')
PLAIN_WORDS = 15   # a lever's plain line: what changed and what it gave, for a person who did not do it


class Refused(Exception):
    """a record that does not hold, or a write this atlas cannot take; the text says what to do"""


def today():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d')


def short_id(*parts):
    return hashlib.sha1('\n'.join(str(p) for p in parts).encode()).hexdigest()[:8]


def lower_is_better(unit, better=None):
    """by its unit, unless the run says better: less or more"""
    return better == 'less' if better else str(unit or '').strip().lower() in ('s', 'ms', 'w', 'gb', 'gib', 'mib', 'j', 'eur', 'usd')


def whole(parts):
    """do the parts of a run hold: each a name and a number of its own, no less than 0; floor and times when they are said"""
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
    return isinstance(parts, list) and bool(parts) and all(isinstance(p, dict) and p.get('what') and number(p.get('value')) and all(p.get(k) is None or number(p[k]) for k in ('floor', 'times')) for p in parts)


def inside(folder, rel):
    """the file rel names inside folder, None when it leads anywhere else. A record somebody hands over names files: relative to its folder, with no .., and still there after links are followed"""
    if not isinstance(rel, str) or not rel or os.path.isabs(rel) or '..' in rel.split('/'):
        return None
    path = os.path.join(folder, rel)
    return path if os.path.realpath(path).startswith(os.path.join(os.path.realpath(folder), '')) else None


OUTSIDE = "picks: a file inside the record's folder, written relative to it"


def problems(noun, row, name=None, folder=None):
    """why a line does not hold, as text; [] when it does"""
    out = ['%s: missing' % k for k in NOUNS[noun] if row.get(k) in (None, '')]
    if name and not str(row.get('id') or '').startswith(name + '/'):
        out.append('id must begin with %s/' % name)
    if noun == 'models' and row.get('picks') is not None and not inside(folder or os.sep + 'nowhere', row['picks']):   # no folder: the words alone
        out.append(OUTSIDE)
    for k in ('when', 'by'):
        if row.get(k) and not DAY.match(str(row[k])):
            out.append('%s: a day, YYYY-MM-DD' % k)
    for k in ('value', 'low', 'high', 'agents', 'before', 'slowest', 'gb', 'gb_s', 'reads', 'always', 'picked', 'share', 'table', 'watts', 'drawn', 'held_minutes', 'degrees', 'paused'):
        if row.get(k) is not None and (isinstance(row[k], bool) or not isinstance(row[k], (int, float))):
            out.append('%s: a number' % k)
    if row.get('parts') is not None and not whole(row['parts']):
        out.append('parts: [{"what": "attention", "value": 3, "floor": 1, "times": 40}], numbers in the unit of the run')
    if noun == 'runs' and row.get('ended') not in (None, *ENDED):
        out.append('ended: one of ' + ', '.join(ENDED))
    if row.get('better') not in (None, 'less', 'more'):
        out.append('better: less or more')
    if noun == 'forecasts' and not out and not row['low'] <= row['value'] <= row['high']:
        out.append('low, value, high: the number lies inside its own range')
    if noun == 'recipes':
        if row.get('since') and not row.get('card'):
            out.append('card: which card serves it since then')
        if row.get('state') is not None and row['state'] not in STANDS:
            out.append('state: one of ' + ', '.join(STANDS))
        if row.get('state') == 'dead' and not str(row.get('why') or '').strip():
            out.append('why: a recipe that ended says why')
    if noun == 'levers':
        if len(str(row.get('plain') or '').split()) > PLAIN_WORDS:
            out.append('plain: at most %d words' % PLAIN_WORDS)
        if len(str(row.get('do') or '').split()) > PLAIN_WORDS:
            out.append('do: at most %d words, the first one says what to do' % PLAIN_WORDS)
        if row.get('state') not in STATES:
            out.append('state: one of ' + ', '.join(STATES))
        if row.get('state') == 'closed' and not str(row.get('why') or '').strip():
            out.append('why: a closed lever says why')
        g = row.get('gain')
        if g is not None and not (isinstance(g, dict) and g.get('text') and (g.get('gone') is True or isinstance(g.get('x'), (int, float)))):
            out.append('gain: {"x": 1.2, "text": "from what to what"}, or {"gone": true, "text": ...}')
    for p in row.get('proof') or []:
        href = str(p.get('href') or '') if isinstance(p, dict) else ''
        if not isinstance(p, dict) or not p.get('text') or (href and not LINK.match(href)):
            out.append('proof: [{"text": ..., "href": a web address or a file beside the page}]')
    return [x for x in out if not (x in (row.get('older') or ()) and OLDER.match(x))]


# what an export forgives a line written before the rule; it says so on the line (older), and what must hold for a page to be safe is never forgiven
OLDER = re.compile(r'^(when: missing|when: a day, YYYY-MM-DD|value: missing|why: .*|low, value, high: .*|plain: .*|do: .*)$')


def older(noun, row, name):
    """the line with what it lacks written on it, when that can be forgiven; else as it is"""
    lack = problems(noun, row, name)
    return dict(row, older=lack) if lack and all(OLDER.match(x) for x in lack) else row


def asked(noun, row):
    """what a line written from now on must carry too; older lines are read as they are"""
    return ['plain: one line of at most %d words, what changed and what it gave' % PLAIN_WORDS] if noun == 'levers' and not str(row.get('plain') or '').strip() else []


def frozen(old, row):
    """why a line may not follow the forecast it names: a forecast is never changed, and gets its result once"""
    out = ['%s was said before: write a new forecast' % k for k in ('what', 'value', 'low', 'high', 'unit', 'lever', 'means') if row.get(k) != old.get(k)]
    cause = row.get('missed') and not old.get('missed') and row.get('measured') == old.get('measured')   # why it lay outside may be found out later, once
    return out + (['it has its result already: %s' % old['measured']] if old.get('measured') is not None and not cause else [])


def unlinked(x):
    """a copy as it leaves the house: its proofs name their page (proof/) but no longer open it, and who holds a try stays home"""
    if isinstance(x, dict):
        return {'text': x['text']} if str(x.get('href') or '').startswith('page/proof-') and x.get('text') else {k: unlinked(v) for k, v in x.items() if k not in ('who', 'by')}
    return [unlinked(v) for v in x] if isinstance(x, list) else x


class Atlas:
    """one atlas, read whole: rows[noun][id] -> the last line of that id"""

    def __init__(self, root, meta):
        self.root, self.meta, self.name = root, meta, meta['name']
        self.rows = {n: {} for n in NOUNS}
        self.files = []   # every file the record was read from, relative to root
        self.goals, self.means = meta.get('goals') or GOALS, meta.get('means') or MEANS
        self.jobs = meta.get('jobs') or []     # the jobs a card's best is asked for, the first one first; none given: the job with the most runs
        self.kinds, self.job_words = meta.get('kinds') or {}, meta.get('job_words') or {}   # kind of card, or job -> the words a page shows for it
        self.prices = meta.get('prices') or {} # kind of card -> {"usd": 175, "usd_note": "seen 2026-12"}, of cards one has or may buy
        self.floor = meta.get('floor')         # {"value": 20, "unit": "tok/s"}: a run whose slowest chat gets less is no best
        if self.floor and not (isinstance(self.floor, dict) and isinstance(self.floor.get('value'), (int, float)) and self.floor.get('unit')):
            raise Refused('atlas.json: floor is {"value": 20, "unit": "tok/s"}')
        self.writes = meta.get('writes') or []   # the jobs that all count one chat writing: a speed of a file not yet tried is worked out from their runs
        self.costs = meta.get('costs') or {}   # place of change -> what a try of it usually costs
        self.minutes = meta.get('minutes') or {}   # place of change -> minutes of the card such a try takes
        self.around = meta.get('around') or {}   # goal -> places of change that lie around the model: they save waiting, the card writes no faster
        self.tools = meta.get('tools') or []   # calculators and gates of the house, each named where a climber needs it: {"at": "try", "does": "Before a launch", "line": "node check.js FILE"}

    def read(self, folder='', name=None):
        name = name or self.name
        for noun in NOUNS:
            base = os.path.join(self.root, folder, noun)
            for path in sorted(p for p in glob.glob(glob.escape(base) + '.*.jsonl') if re.search(r'\.\d+\.jsonl$', p)) + [base + '.jsonl']:
                if not os.path.exists(path):
                    continue
                rel = os.path.relpath(path, self.root)
                self.files.append(rel)
                with open(path, encoding='utf-8') as f:
                    for n, line in enumerate(f, 1):
                        if line.strip():
                            try:
                                row = json.loads(line)
                            except ValueError as e:
                                raise Refused('%s line %d is not JSON: %s' % (rel, n, e))
                            bad = problems(noun, row, name, os.path.join(self.root, folder))
                            if bad:
                                raise Refused('%s line %d: %s' % (rel, n, '; '.join(bad)))
                            self.rows[noun][row['id']] = row
        return self

    def settle(self):
        """a lever without a gain of its own takes it from the run that names it, value against before; one without a plain line takes the run's"""
        for r in self.rows['levers'].values():
            if (r.get('gain') or {}).get('run'):
                del r['gain']
        for run in self.rows['runs'].values():
            r = self.rows['levers'].get(run.get('lever'))
            if r is not None and run.get('what') and not r.get('plain'):
                r['plain'] = run['what']
            if r is None or r.get('gain') or not run.get('before') or not run.get('value'):
                continue
            x = run['before'] / run['value'] if lower_is_better(run['unit'], run.get('better')) else run['value'] / run['before']
            r['gain'] = {'x': float('%.3g' % x), 'run': run['id'], 'text': '%g to %g %s%s' % (run['before'], run['value'], run['unit'], ', %d agents' % run['agents'] if (run.get('agents') or 1) > 1 else '')}
        return self

    def booked(self):
        """rounds of the cards that somebody booked: [{"card": id, "line": what and when}]; a reader whose computers have a list of them reads it here"""
        return []

    def frozen(self, until=None):
        """open tries that nobody wrote into the record: a reader whose people write a forecast down elsewhere before they run reads them there. They stand in what is asked, never in a page or a copy"""
        return []

    def profiles(self, until=None):
        """breakdowns of a step (runs with parts) that nobody wrote into the record: a reader whose people keep them elsewhere reads them there"""
        return []

    def public(self, away=False):
        """this atlas as its page may show it, or, with away, as it leaves the house: without its proof pages. A reader with private words leaves them out here"""
        if not away:
            return self
        out = type(self)(self.root, self.meta)
        out.__dict__.update(self.__dict__, rows=unlinked(self.rows))
        return out

    def path(self, noun):
        return os.path.join(self.root, noun + '.jsonl')

    def ours(self, row):
        return row['id'].startswith(self.name + '/')

    def find(self, ident):
        """(noun, row) of an id, or of its end when that names one row"""
        hits = [(n, r) for n, rows in self.rows.items() for i, r in rows.items() if i == ident or i.split('/', 1)[-1] == ident]
        if len(hits) != 1:
            raise Refused('%s names %s' % (ident, 'no record' if not hits else '%d records: write the whole id' % len(hits)))
        return hits[0]

    def unknown(self, noun, row):
        """the lines this one names that are not there"""
        return ['%s: no line of %s is named %s%s' % (k, of, row[k], ' (like it: %s)' % (', '.join(difflib.get_close_matches(str(row[k]).split('/')[-1], [i.split('/', 1)[-1] for i in self.rows[of]], 5, .4)) or 'nothing') if self.rows[of] else ', none is recorded yet: record %s first' % of)
                for k, of in NAMES.get(noun, {}).items() if row.get(k) and row[k] not in self.rows[of]]

    def holds(self, noun, row):
        old = self.rows[noun].get(row['id']) if noun == 'forecasts' else None
        bad = problems(noun, dict(row, older=None), self.name, self.root) + asked(noun, row) + (frozen(old, row) if old else []) + self.unknown(noun, row)
        if bad:
            raise Refused('%s: %s' % (noun, '; '.join(bad)))

    def append(self, noun, row):
        """write one line; the row must hold"""
        row = {k: v for k, v in row.items() if k != 'older'}
        row.setdefault('id', '%s/%s-%s' % (self.name, noun[0], short_id(json.dumps(row, sort_keys=True), datetime.datetime.now().isoformat())))
        self.holds(noun, row)
        with open(self.path(noun), 'a', encoding='utf-8') as f:
            if fcntl:
                fcntl.flock(f, fcntl.LOCK_EX)
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        new = os.path.relpath(self.path(noun), self.root)
        if new not in self.files:   # the first line of its kind made this file: the page is drawn from it too
            self.files.append(new)
        self.rows[noun][row['id']] = row
        return row

    def learn(self, k, word):
        """a new word for goal or means, in a climb the first words were not made for; -> the words that are its own already"""
        key = {'goal': 'goals', 'means': 'means'}[k]
        if not re.match(r'^[^\W_][\w -]{0,30}$', word):
            raise Refused('%s: one or two plain words' % k)
        with open(os.path.join(self.root, 'atlas.json'), encoding='utf-8') as f:
            meta = json.load(f)
        was = getattr(self, key)   # words of an earlier try stay, the rest of the list was made for model servers
        old = meta.get(key) or {w: was.get(w, w) for w in dict.fromkeys(r[k] for r in self.rows['levers'].values())}
        meta[key] = dict(old, **{word: word[:1].upper() + word[1:]})
        fd, tmp = tempfile.mkstemp(dir=self.root)
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=1, ensure_ascii=False)
            f.write('\n')
        os.replace(tmp, os.path.join(self.root, 'atlas.json'))
        self.meta, _ = meta, setattr(self, key, meta[key])
        return list(old)

    def act(self, row, line, **held):
        """what to do, in one line, for an open try; held: who does it, by which day"""
        if row['id'] not in self.rows['levers']:
            raise Refused('%s is a step of a plan: it says what to do itself (do)' % row['id'])
        self.append('levers', dict({k: v for k, v in row.items() if k not in ('who', 'by')}, do=line, **held))

    held = None   # the folder a reader keeps those plain files in

    def plain(self):
        """the atlas its page is drawn from: plain files. This one is; a reader of other files writes them first, into a folder of their own"""
        return self

    def stale(self):
        """why those plain files are not what a reader would write now; [] here, where they are the record itself"""
        return []

    def digest(self):
        """{file: checksum} of the record as it is on disk now"""
        out = {}
        for rel in sorted(set(self.files + ['atlas.json'])):
            path = os.path.join(self.root, rel)
            with open(path, 'rb') as f:
                out[rel] = hashlib.sha256(f.read()).hexdigest()[:16]
        return dict(out, **checksums(self.root, self.meta.get('from') or ()))

    def extras(self):
        """{file name beside the page: text}: the proof pages that lie in proof/"""
        out = {}
        for path in glob.glob(os.path.join(glob.escape(self.root), 'proof', '*.html')):
            with open(path, encoding='utf-8') as f:
                out[os.path.basename(path)] = f.read()
        return out


def checksums(root, files):
    """{file: checksum} as they lie there now; a file that is gone has none"""
    out = {}
    for rel in files:
        path = os.path.join(root, rel)
        if os.path.exists(path):
            with open(path, 'rb') as f:
                out[rel] = hashlib.sha256(f.read()).hexdigest()[:16]
    return out


def open_atlas(root):
    root = os.path.abspath(root)
    path = os.path.join(root, 'atlas.json')
    if not os.path.exists(path):
        raise Refused('%s holds no record (no atlas.json): start one with  python3 -m hillclimb init my-record' % root)
    with open(path, encoding='utf-8') as f:
        meta = json.load(f)
    if not NAME.match(str(meta.get('name') or '')):
        raise Refused('atlas.json: name is lower case letters, digits and -')
    if meta.get('schema') != SCHEMA:
        raise Refused('atlas.json: schema %s, this Hillclimb reads %s' % (meta.get('schema'), SCHEMA))
    if meta.get('reader'):
        path = inside(root, meta['reader'])
        if not path:
            raise Refused('atlas.json: the reader is a file of this folder')
        spec = importlib.util.spec_from_file_location('hillclimb_reader', path)
        if spec is None or spec.loader is None:
            raise Refused('atlas.json: the reader is a python file')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        atlas = mod.open_atlas(root, meta)
    else:
        atlas = Atlas(root, meta).read()
    for sub in sorted(glob.glob(os.path.join(glob.escape(root), 'imports', '*', 'atlas.json'))):
        atlas.files.append(os.path.relpath(sub, root))
        with open(sub, encoding='utf-8') as f:
            theirs = json.load(f)
        atlas.read(os.path.relpath(os.path.dirname(sub), root), theirs['name'])
        for k in ('goals', 'means', 'kinds', 'job_words'):   # their words where we have none of our own
            setattr(atlas, k, dict(theirs.get(k) or {}, **getattr(atlas, k)))
    return atlas.settle()


def init(root, name=None):
    root = os.path.abspath(root)
    title = name or os.path.basename(root)
    name = re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')[:40]
    if not NAME.match(name):
        raise Refused('--name: letters or digits')
    if os.path.exists(os.path.join(root, 'atlas.json')):
        raise Refused('%s is a record already' % root)
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, 'atlas.json'), 'w', encoding='utf-8') as f:
        json.dump({'name': name, 'title': title, 'schema': SCHEMA}, f, indent=1)
        f.write('\n')
    return open_atlas(root)


PICKS_AWAY = ('counts', 'k', 'first_gib', 'read_gib', 'hop_bytes', 'note', 'measured')   # of a model's expert counts, what a copy that leaves the house holds


def copied(folder):
    """True where the record of that folder is an export: somebody's record as plain files, not one of this computer's own"""
    try:
        with open(os.path.join(folder, 'atlas.json'), encoding='utf-8') as f:
            return bool(json.load(f).get('copy'))
    except (OSError, ValueError, AttributeError):
        return False


def export(atlas, out, away=True, sources=None):
    """this atlas's own rows as plain files, whatever they were read from -> (rows written, rows left out because they do not hold). A line written
    before a rule it breaks goes along and says what it lacks: without it the copy would answer otherwise than its atlas.
    sources: {file, seen from out: checksum} it was written from; its page is red when one of them is another now"""
    atlas = atlas.public(away=away)
    os.makedirs(out, exist_ok=True)
    if os.listdir(out):
        raise Refused('%s is not empty' % out)
    for r in atlas.rows['models'].values():   # how often each expert of a model is picked goes along, or the copy could not say which card holds which
        if not r.get('picks') or not atlas.ours(r):
            continue
        held, to = inside(atlas.root, r['picks']), inside(out, r['picks'])
        if not held or not to:   # a reader's rows were never read line by line
            raise Refused('%s: %s' % (r['id'], OUTSIDE))
        if os.path.isfile(held):
            os.makedirs(os.path.dirname(to), exist_ok=True)
            with open(held, encoding='utf-8') as f, open(to, 'w', encoding='utf-8') as g:
                json.dump({k: v for k, v in json.load(f).items() if not away or k in PICKS_AWAY}, g)
    with open(os.path.join(out, 'atlas.json'), 'w', encoding='utf-8') as f:
        json.dump({k: v for k, v in dict(atlas.meta, copy=True, goals=atlas.goals, means=atlas.means, kinds=atlas.kinds, job_words=atlas.job_words, jobs=atlas.jobs, writes=atlas.writes, costs=atlas.costs, minutes=atlas.minutes, prices=atlas.prices).items() if k not in ('reader', 'from', 'climbs', '_doc') + ('tools', 'moved', 'asked') * away and v} | ({'from': sources} if sources else {}), f, indent=1, ensure_ascii=False)
        f.write('\n')
    n = left = 0
    plain = lambda x: {k: plain(v) for k, v in x.items() if not k.startswith('_') and v is not None} if isinstance(x, dict) else [plain(v) for v in x] if isinstance(x, list) else x
    for noun, rows in atlas.rows.items():
        every = [older(noun, plain(r), atlas.name) for r in rows.values() if atlas.ours(r)]
        mine = [r for r in every if not problems(noun, r, atlas.name)]
        left += len(every) - len(mine)
        if mine:
            with open(os.path.join(out, noun + '.jsonl'), 'w', encoding='utf-8') as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in mine)
            n += len(mine)
    notes = {} if away else atlas.extras()
    if notes:
        os.makedirs(os.path.join(out, 'proof'))
    for name, text in notes.items():
        with open(os.path.join(out, 'proof', os.path.basename(name)), 'w', encoding='utf-8') as f:
            f.write(text)
    return n, left


def merge(atlas, other):
    """copy another atlas (plain files) into imports/NAME/, replacing the copy that was there; its rows keep their ids"""
    with open(os.path.join(other, 'atlas.json'), encoding='utf-8') as f:
        meta = json.load(f)
    name = str(meta.get('name') or '')
    if not NAME.match(name) or name == atlas.name:
        raise Refused('the other record needs a name of its own, not %r' % name)
    if meta.get('reader'):
        raise Refused('%s is read by a program of its own; ask for its export' % name)
    if meta.get('schema') != SCHEMA:
        raise Refused('%s has schema %s, this Hillclimb reads %s' % (name, meta.get('schema'), SCHEMA))
    theirs = Atlas(os.path.abspath(other), meta).read()   # every line is checked before anything is copied
    dest = os.path.join(atlas.root, 'imports', name)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = tempfile.mkdtemp(dir=os.path.dirname(dest), prefix='.' + name)
    export(theirs, tmp)
    os.chmod(tmp, 0o755)
    old = dest + '.old'
    if os.path.exists(dest):
        os.rename(dest, old)
    os.rename(tmp, dest)
    if os.path.exists(old):
        shutil.rmtree(old)
    return name, sum(len(r) for r in theirs.rows.values())
