"""One model of the list from nothing to a number: fetches llama.cpp and the model, starts it, asks it two questions as a person would in a chat, says how fast it wrote and
gives the line that keeps the number. Stopped half way it goes on where it was. Python alone, the same steps on every system; what was never played on one is said (UNTRIED)."""
import json
import os
import platform
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile

from . import first, record

ASKS = ('Explain to a grown-up in about 200 words how a bicycle stays upright.', 'Now say the same to a child of six, in about 100 words.')
TOKENS = 300, 2000   # an answer may be so long: at least enough to read a speed off, and as much as is written in half a minute, for some models think first
PATIENCE = 900    # seconds with nothing fetched and nothing answered: longer than any start seen
UNTRIED = {'Windows': 'Hillclimb was never tried on a Windows computer: this is written for it and not played there. The commands of "pick --why" do the same by hand.'}
# what llama-server says when it stops, and what then
STOPS = ((r'(invalid|unknown) argument', 'This llama.cpp does not know a word of the line: it is too old, or the word was taken out. Give the same line with --fetch: that brings the newest one.'),
         (r"failed to load model ''", 'Hugging Face turned the look-up away, as it does when too many come from one address. Wait five minutes and give the same line again.'),
         (r'(?i)no space left', 'The disk is full. The models lie in .cache/huggingface in your home folder; delete one there.'),
         (r'(?i)out of memory|failed to allocate|unable to allocate', 'There was not enough room, most likely because another program took some meanwhile. Give the same line again: it looks anew at what is free.'))


def say(text):
    print(text, flush=True)


def get(url, path):
    """a file, fetched on from where an earlier try stopped"""
    part, told = path + '.part', time.monotonic()
    for n in range(12):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'hillclimb', **({'Range': 'bytes=%d-' % have} if have else {})}), timeout=60) as r:
                have = have if r.status == 206 else 0
                whole = have + int(r.headers.get('Content-Length') or 0)
                with open(part, 'ab' if have else 'wb') as f:
                    while True:
                        x = r.read(1 << 20)
                        if not x:
                            break
                        f.write(x)
                        have += len(x)
                        if time.monotonic() - told > 15:
                            told = time.monotonic()
                            say('  %d of %d MB' % (have >> 20, whole >> 20))
            if have >= whole:
                os.replace(part, path)
                return
        except urllib.error.HTTPError as e:
            if e.code == 416:   # it was whole already, or another file by now
                os.remove(part)
            elif e.code in (401, 404):
                raise record.Refused('%s is not there (%d)' % (url, e.code))
        except OSError as e:
            if 'CERTIFICATE' in str(e).upper() and shutil.which('curl'):   # a Python on a Mac that was never given the certificates
                if subprocess.run(['curl', '-fsSL', '-C', '-', '-o', part, url]).returncode == 0:
                    os.replace(part, path)
                    return
        time.sleep(min(30, 2 + 3 * n))
    raise record.Refused('%s could not be fetched. Give the same line again later: it goes on where it stopped' % url)


def bring(card, folder):
    """llama.cpp for this system and card, unpacked into the folder"""
    ends, n = first.asset(card)
    os.makedirs(folder, exist_ok=True)
    index = os.path.join(folder, 'releases.json')
    get(first.LIST, index)
    with open(index, encoding='utf-8') as f:
        got = [[x['browser_download_url'] for x in r.get('assets') or [] if re.search(ends, x['browser_download_url'])][:n] for r in json.load(f)]
    os.remove(index)
    urls = next((g for g in got if len(g) == n), None)
    if not urls:
        raise record.Refused('no llama.cpp for this system and card in its newest releases. By hand: %s' % first.shelf()['engine'])
    say('Fetching llama.cpp: %s' % ', '.join(u.rsplit('/', 1)[1] for u in urls))
    for u in urls:
        path = os.path.join(folder, u.rsplit('/', 1)[1])
        get(u, path)
        if path.endswith('.zip'):
            with zipfile.ZipFile(path) as z:
                z.extractall(folder)
        else:
            with tarfile.open(path) as t:
                every = [m for m in t.getmembers() if '/' in m.name]
                for m in every:
                    m.name = m.name.split('/', 1)[1]   # without the folder everything in it lies in
                    if m.islnk():
                        m.linkname = m.linkname.split('/', 1)[-1]
                t.extractall(folder, members=[m for m in every if m.name], **({'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}))
        os.remove(path)


def server(card, new):
    """llama-server: the one in the folder llama.cpp here, else the one this computer has when it knows the words of our lines, else fetched"""
    name = 'llama-server' + ('.exe' if os.name == 'nt' else '')
    folder = os.path.abspath('llama.cpp')
    knows = lambda p: p and '--moe-cache-fit' in subprocess.run([p, '--help'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, universal_newlines=True, encoding='utf-8', errors='replace').stdout
    for p in () if new else (os.path.join(folder, name), shutil.which(name)):
        if p and os.path.exists(p) and knows(p):
            return p
    if new:
        shutil.rmtree(folder, ignore_errors=True)
    bring(card, folder)
    p = os.path.join(folder, name)
    if not os.path.exists(p) or not knows(p):
        raise record.Refused('llama.cpp was fetched into %s, and it does not start here: %s --help says why' % (folder, p))
    return p


def devices(exe):
    """the cards llama.cpp can use here, the one with the most room first -> [(its word for one, the card's name, its GB)]"""
    out = subprocess.run([exe, '--list-devices'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, universal_newlines=True, encoding='utf-8', errors='replace').stdout
    return [(i, name, int(gb) / 1024) for i, name, gb, _ in sorted(re.findall(r'(?m)^\s+(\w+): (.+?) \((\d+) MiB, (\d+) MiB free', out), key=lambda x: -int(x[3]))]


def cache(repo):
    """where llama-server keeps the files of one model"""
    e = os.environ
    hub = e.get('HF_HUB_CACHE') or os.path.join(e.get('HF_HOME') or os.path.join(os.path.expanduser('~'), '.cache', 'huggingface'), 'hub')
    return e.get('LLAMA_CACHE') or os.path.join(hub, 'models--' + repo.replace('/', '--'))


def size(folder):
    n = 0
    for d, _, fs in os.walk(folder):
        for f in fs:
            try:
                n += 0 if os.path.islink(os.path.join(d, f)) else os.path.getsize(os.path.join(d, f))
            except OSError:   # just renamed
                pass
    return n


def reply(port, path, body=None, wait=5):
    q = urllib.request.Request('http://127.0.0.1:%d%s' % (port, path), data=json.dumps(body).encode() if body else None, headers={'Content-Type': 'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(q, timeout=wait) as r:
        return json.loads(r.read())


def up(proc, port, folder, gb):
    """waits until it answers, and says what is going on meanwhile; False when it stopped"""
    was = last = size(folder)
    begun = moved = told = time.monotonic()
    while proc.poll() is None:
        try:
            reply(port, '/health')
            fetched = moved - begun if last > was else 0
            say('Ready:%s loaded in %d s.' % (' fetched in %d s,' % fetched if fetched else '', time.monotonic() - begun - fetched))
            return True
        except (OSError, ValueError):
            pass
        time.sleep(1)
        t = time.monotonic()
        if t - told > 15 or t - told > 3 and told == begun:
            n = size(folder)
            if n > last:
                moved = t
            say('  fetching the model: %.1f GB since the start, %d MB/s; %s' % ((n - was) / 1e9, (n - last) / 1e6 / (t - told), 'the whole is about %.2g GB' % gb if (n - was) / 1e9 < gb else 'the last of it') if n > last else '  reading the model from the disk into memory, %d s; up to 3 minutes' % (t - moved))
            last, told = n, t
            if t - moved > PATIENCE:
                raise record.Refused('nothing moved for %d minutes' % (PATIENCE // 60))
    return False


def why(log):
    """what the log says of its end, and what to do"""
    with open(log, encoding='utf-8', errors='replace') as f:
        text = f.read()
    hint = next((do for x, do in STOPS if re.search(x, text)), 'Its last words are above. The whole log: %s' % log)
    return '\n'.join('  ' + x[:200] for x in text.strip().split('\n')[-6:]) + '\n' + hint


def left(path):
    """a server an earlier run could not stop any more, killed outright itself, holds the room of the next one: it is stopped now, when it is still that one"""
    try:
        with open(path, encoding='utf-8') as f:
            pid, port = json.load(f)
        said = subprocess.run(['ps', '-o', 'command=', '-p', str(pid)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True).stdout
        if 'llama-server' in said and '--port %d' % port in said:
            say('The llama-server of a run that was cut off is still there: stopped.')
            os.kill(pid, signal.SIGTERM)
            for _ in range(20):
                time.sleep(1)
                os.kill(pid, 0)
            os.kill(pid, getattr(signal, 'SIGKILL', signal.SIGTERM))
    except (OSError, ValueError):   # none was left, or it is gone; a system without ps stops nothing it cannot name
        pass


def play(a, p, card, memory, again, job='one chat', more='', new=False, stay=False):
    """p: an answer of first.files; again: the line that was given; more: words added to the line of llama-server"""
    if platform.system() in UNTRIED:
        say(UNTRIED[platform.system()])
    exe, f = server(card, new), p['file']
    line = first.line(p, memory).split()[1:]
    extra = shlex.split(more)
    if '-cmoe' in extra or '--cpu-moe' in extra:   # said by hand what that word works out by itself
        line = [x for x in line if x != '--moe-cache-fit']
    seen = devices(exe)
    if card.get('gb') and not seen:
        raise record.Refused('llama.cpp sees no card here, so it would run on the processor alone and the number would not be of the %s. Is its driver installed? %s --list-devices' % (card['name'], exe))
    mine = [i for i, name, _ in seen if first.fits.word(card['name']) in first.fits.word(name)] or [i for i, _, gb in seen if card.get('gb') and abs(gb / card['gb'] - 1) < .1]   # Vulkan calls the newest Arc cards "Intel(R) Graphics (BMG G31)": then by its size
    if len(seen) > 1 and mine:   # else it is laid over every card there is
        line += ['--device', mine[0]]
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    os.makedirs(os.path.join(a.root, 'logs'), exist_ok=True)
    log = os.path.join(a.root, 'logs', '%s-%s.log' % (f['id'], time.strftime('%m%d-%H%M%S')))
    gb = f['always'] + f['picked'] + (f.get('table') or 0)
    say('%s, %s: %s' % (p['model']['name'], f['name'], first.speed(p)))
    say('  llama-server ' + ' '.join(line + extra))
    proc, mark, most = None, os.path.join(a.root, 'logs', 'running.json'), int(min(TOKENS[1], max(TOKENS[0], 30 * p['value'])))
    left(mark)
    signal.signal(signal.SIGTERM, signal.default_int_handler)   # told to stop by another program: as with Ctrl+C the server goes too
    try:
        with open(log, 'w', encoding='utf-8') as out:
            proc = subprocess.Popen([exe, *line, *extra, '--host', '127.0.0.1', '--port', str(port)], stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        with open(mark, 'w', encoding='utf-8') as out:
            json.dump([proc.pid, port], out)
        if not up(proc, port, cache(p['model']['repo']), gb):
            raise record.Refused('llama-server stopped before it answered:\n' + why(log))
        with open(log, encoding='utf-8', errors='replace') as t:
            if 'nothing is changed' in t.read():
                say('There was no room on the card for the busy parts after all: it runs as it would without --moe-cache-fit, and slower than said. Nothing for you to do.')
        chat, got = [], []
        for i, ask in enumerate(ASKS):
            say('%d. %s' % (i + 1, ask))
            chat.append({'role': 'user', 'content': ask})
            try:
                r = reply(port, '/v1/chat/completions', {'messages': chat, 'max_tokens': most, 'chat_template_kwargs': {'enable_thinking': False}}, max(PATIENCE, 4 * most / max(.2, p.get('low') or p['value'])))
            except OSError as e:
                raise record.Refused('it did not answer (%s):\n%s' % (e, why(log)))
            m, t = r['choices'][0]['message'], r['timings']
            text = ' '.join((m.get('content') or '').split())
            chat.append({'role': 'assistant', 'content': m.get('content') or ''})
            got.append((t['predicted_n'], t['predicted_ms']))
            say('   %s\n   it began after %s s and wrote %d tokens in %s s: %s tok/s%s%s' % ('"%s"' % (text[:150] + ' ...' * (len(text) > 150)) if text else '(it thinks before it answers and was stopped after %d tokens, so there is no answer to read; the speed is the same. --stay lets you chat with it)' % most, first.round2(max(.1, t.get('prompt_ms', 0) / 1e3)), t['predicted_n'], first.round2(t['predicted_ms'] / 1e3), first.round2(t['predicted_per_second']), '; most of them it thought, which nobody reads' if p['model'].get('thinks') and text else '', '. The first answer waits longest, while the rest of the model is read from the disk' if len(got) == 1 and t.get('prompt_ms', 0) > 1e4 else ''))
        v = float('%.3g' % (1e3 * sum(n for n, _ in got) / sum(ms for _, ms in got)))
        one, two = (1e3 * n / ms for n, ms in got)
        say('\nIt wrote %g tok/s. %s' % (v, 'You measured %.3g before.' % p['value'] if p['run'] else 'Said was about %s, likely %s to %s: %s.' % (*(first.round2(p[k]) for k in ('value', 'low', 'high')), 'inside' if p['low'] <= v <= p['high'] else 'outside, we were wrong')))
        if not .75 < two / one < 1.33:
            say('The second answer came %s, %s tok/s after %s.' % ('slower' if two < one else 'quicker', first.round2(two), first.round2(one)))
        say('Keep it, and the next forecasts lean on it:\n  %sadd %g tok/s --job %s --file %s%s --proof %s' % (first.SAY, v, shlex.quote(job) if job != 'one chat' else '"one chat"', f['id'], ' --what "with %s"' % more if more else '', shlex.quote(log)))
        if stay:
            say('\nIt stays open for a chat: http://127.0.0.1:%d in your browser. Ctrl+C here stops it. It has no password, and any page open in your browser could ask it too. Another program that speaks to OpenAI reaches it at http://127.0.0.1:%d/v1. Here it thinks before it answers when it can; --with "--reasoning off" stops that.' % (port, port))
            proc.wait()
        else:
            say('It is stopped now. To chat with it in your browser: %s --stay' % again)
            say('The model stays on your disk for the next time, %.3g GB. To be rid of it, delete the folder %s' % (gb, cache(p['model']['repo'])))
        return 0
    finally:
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
        if os.path.exists(mark):
            os.remove(mark)
