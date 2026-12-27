"""Is the page still one to look at? Its words and its height as a phone shows them, against the limits, and the picture of it.
"The page is right" and "the page can be read" are two questions; page.check answers the first one."""
import hashlib
import json
import os
import shutil
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PHONE = (412, 900)
# before anything is opened. The one place these limits stand; an atlas may bring its own (atlas.json "limits")
LIMITS = {'words': 150, 'screens': 1.5}
PICTURE, SEEN = 'page/hillclimb-phone.png', 'page/hillclimb-phone.json'


def look(folder):
    """-> {'words', 'screens', 'picture'} of the page in folder, or {'why': ...} when nothing here can look. A page already looked at is not opened again"""
    page, picture, seen = (os.path.join(folder, p) for p in ('hillclimb.html', PICTURE, SEEN))
    if not os.path.exists(page):
        return {'why': 'hillclimb.html is not built'}
    h = hashlib.sha256()
    for path in (page, os.path.join(HERE, 'look.mjs')):
        with open(path, 'rb') as f:
            h.update(f.read())
    sha = h.hexdigest()[:16]
    if os.path.exists(picture) and os.path.exists(seen):
        with open(seen, encoding='utf-8') as f:
            old = json.load(f)
        if old.get('page') == sha:
            return dict(old, picture=picture)
    os.makedirs(os.path.dirname(picture), exist_ok=True)
    got = shoot(page, picture)
    if 'why' in got:
        return got
    out = {'page': sha, 'words': got['words'], 'screens': round(got['height'] / PHONE[1], 2), **({'broke': got['broke']} if got.get('broke') else {})}
    with open(seen, 'w', encoding='utf-8') as f:
        json.dump(out, f)
    return dict(out, picture=picture)


def shoot(page, picture, *until):
    """the page as a phone shows it, written as a picture -> its words and height, or {'why': ...}. until: the part of the page the picture ends before"""
    node = shutil.which('node')
    chrome = next(filter(None, map(shutil.which, ('google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser'))), None)
    if not node or not chrome:
        return {'why': 'no ' + ' and no '.join(w for w, x in (('node', node), ('Chrome or Chromium', chrome)) if not x) + ' here'}
    with tempfile.TemporaryDirectory(prefix='hillclimb-look-', ignore_cleanup_errors=True) as profile:
        r = subprocess.run([node, os.path.join(HERE, 'look.mjs'), chrome, profile, os.path.abspath(page), picture + '.tmp', *map(str, PHONE), *until], capture_output=True, text=True)
    if r.returncode or not r.stdout.strip():
        return {'why': 'the browser did not show it: ' + ((r.stderr.strip().split('\n') or [''])[-1] or 'exit %d' % r.returncode)}
    os.replace(picture + '.tmp', picture)
    return json.loads(r.stdout)


def over(got, limits=None):
    """which limits the page breaks, each by its name; and before them whether its own code broke, for a page that draws nothing is short"""
    limits = dict(LIMITS, **(limits or {}))
    return (['hillclimb.html breaks in the browser: ' + got['broke']] if got.get('broke') else []) + ['hillclimb.html is over its limit of %s on a phone: %g, limit %g' % (k, got[k], limits[k]) for k in LIMITS if k in got and got[k] > limits[k]]
