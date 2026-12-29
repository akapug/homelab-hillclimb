"""How often a record is asked, one number a day and nothing else: no word of a question is kept, and nobody's name. It counts only where atlas.json names a
file for it ("asked"); a record on your own computer counts nothing. A loop that is fed and never asked helps nobody: the page draws the days."""
import json
import os
import time

from . import record

ASKS = ('next', 'like', 'best', 'closed', 'last', 'show', 'tried', 'models', 'fits', 'pick', 'wanted', 'pairs', 'forecasts')   # not climbs (a console reads it by itself), not check or a line that writes
DAYS = 60


def one(root, cmd):
    """one question more today; a second checkout beside the served one counts nothing, and a file that cannot be written stops no answer"""
    if cmd not in ASKS or not os.path.isdir(os.path.join(root, '.git')):
        return
    try:
        with open(os.path.join(root, 'atlas.json'), encoding='utf-8') as f:
            said = json.load(f).get('asked')
        if not said:
            return
        path = os.path.expanduser(said)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + '.lock', 'w') as lock:
            if record.fcntl:
                record.fcntl.flock(lock, record.fcntl.LOCK_EX)
            days = {}
            if os.path.exists(path):
                with open(path, encoding='utf-8') as f:
                    days = json.load(f)['days']
            now = time.strftime('%Y-%m-%d')   # the day of the people who ask, not the record's UTC day
            days[now] = days.get(now, 0) + 1
            text = json.dumps({'days': dict(sorted(days.items())[-DAYS:])}, indent=1) + '\n'
            for to in (path, os.path.join(root, 'page', 'asked.json')):
                if os.path.isdir(os.path.dirname(to)):
                    with open(to + '.new', 'w', encoding='utf-8') as f:
                        f.write(text)
                    os.replace(to + '.new', to)
    except (OSError, ValueError, KeyError):
        pass
