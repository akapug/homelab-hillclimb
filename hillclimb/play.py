"""One model of the list from nothing to a number: fetches llama.cpp and the model, starts it, asks it two questions as a person would in a chat, says how fast it wrote and
gives the line that keeps the number. Stopped half way it goes on where it was. Python alone, the same steps on every system; what was never played on one is said (UNTRIED)."""
import ctypes.util
import glob
import hashlib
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
import textwrap
import threading
import time
import urllib.error
import urllib.request
import zipfile

from . import first, record

ASKS = ('Explain to a grown-up in about 200 words how a bicycle stays upright.', 'Now say the same to a child of six, in about 100 words.')
WAKES = tuple('Here are notes. ' + ' '.join('Note %d: the pump in hall %d ran for %d hours and was then cleaned by the night shift.' % (i, i % 17, i % 23) for i in range(n)) + ' What are they about?' for n in (1, 9, 60))   # about 40, 230 and 1500 tokens: SYCL builds other kernels for a longer question
TOKENS = 600, 2000   # an answer may be so long: at least twice what is asked for, so that it comes to its end, and as much as is written in half a minute
READS = 4   # words a second a grown-up reads, about
PATIENCE = 900    # seconds with nothing fetched and nothing answered: longer than any start seen
BUILDING = 3600   # the same while SYCL builds its kernels: ten minutes with eight threads (2026-12-29), and a computer may have two
SYCL = 'llama.cpp-sycl'   # bin: the build; kernels: what it built for this card, kept for every later start; intel: where the line of NEEDS puts Intel's run-time
NEEDS = 'python3 -m pip install --prefix %s/intel dpcpp-cpp-rt onemkl-sycl-blas onednn' % SYCL   # played on Debian, 2026-12-29: 0.8 GB to fetch, 2.7 GB on the disk. With --target pip leaves the libraries out
DRIVER = 'sudo apt install libze1 libze-intel-gpu1'
UNTRIED = {'Windows': 'Hillclimb was never tried on a Windows computer: this is written for it and not played there. The commands of "pick --why" do the same by hand.'}
# what llama-server says when it stops, and what then
STOPS = ((r'(invalid|unknown) argument', 'This llama.cpp does not know a word of the line: it is too old, or the word was taken out. Give the same line with --fetch: that brings the newest one.'),
         (r"failed to load model ''", 'Hugging Face turned the look-up away, as it does when too many come from one address. Wait five minutes and give the same line again.'),
         (r'(?i)no space left', 'The disk is full. The models lie in .cache/huggingface in your home folder; delete one there.'),
         (r'failed to create command queue', 'This Mac does not let the program reach its graphics part: it runs in a sandbox, or in a session without the right to it. Give the same line in a Terminal window of the Mac itself.'),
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
            elif e.code in (403, 429) and url == first.LIST:
                raise record.Refused('GitHub gives no list of the files of llama.cpp now: it answers 60 such questions an hour for one address. Give the same line again in an hour')
        except OSError as e:
            if 'CERTIFICATE' in str(e).upper() and shutil.which('curl'):   # a Python on a Mac that was never given the certificates
                if subprocess.run(['curl', '-fsSL', '-C', '-', '-o', part, url]).returncode == 0:
                    os.replace(part, path)
                    return
        time.sleep(min(30, 2 + 3 * n))
    raise record.Refused('%s could not be fetched. Give the same line again later: it goes on where it stopped' % url)


def bring(card, folder, sycl=False):
    """llama.cpp for this system and card, as its own project published it, unpacked into the folder"""
    ends, n = first.asset(card, sycl=sycl)
    os.makedirs(folder, exist_ok=True)
    index = os.path.join(folder, 'releases.json')
    get(first.LIST, index)
    with open(index, encoding='utf-8') as f:
        got = [[(x['browser_download_url'], str(x.get('digest') or '')) for x in r.get('assets') or [] if re.search(ends, x['browser_download_url'])][:n] for r in json.load(f)]
    os.remove(index)
    urls = next((g for g in got if len(g) == n), None)
    if not urls:
        raise record.Refused('no llama.cpp for this system and card in its newest releases. By hand: %s' % first.shelf()['engine'])
    say('Fetching llama.cpp: %s' % ', '.join(u.rsplit('/', 1)[1] for u, _ in urls))
    for u, sha in urls:
        path = os.path.join(folder, u.rsplit('/', 1)[1])
        get(u, path)
        with open(path, 'rb') as f:
            h = hashlib.sha256()
            for x in iter(lambda: f.read(1 << 20), b''):
                h.update(x)
        if sha != 'sha256:' + h.hexdigest():
            os.remove(path)
            raise record.Refused('%s is not the file its project published: its checksum is another one%s. It is deleted. Give the same line again' % (u, '' if sha else ', or none was given'))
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


def sycl(card, new):
    """llama.cpp's own SYCL build for an Arc card -> (llama-server, its environment, the file that says its kernels are built), or None when it cannot run here, with what it needs said in one line"""
    room, windows = os.path.abspath(SYCL), os.name == 'nt'
    folder = os.path.join(room, 'bin')
    exe, env = os.path.join(folder, 'llama-server' + ('.exe' if windows else '')), dict(os.environ, SYCL_CACHE_PERSISTENT='1', SYCL_CACHE_DIR=os.path.join(room, 'kernels'))
    instead = ' Until then: Vulkan, which is slower (%s).' % first.sycl_said(first.shelf())
    if not windows:   # the build for Windows brings Intel's run-time along
        libs = [x for x in (*glob.glob(os.path.join(room, 'intel', 'lib')), *glob.glob(os.path.join(room, 'intel', 'local', 'lib')), *os.environ.get('LD_LIBRARY_PATH', '').split(':'), *glob.glob(os.environ.get('ONEAPI_ROOT', '/opt/intel/oneapi') + '/*/latest/lib')) if x]
        env['LD_LIBRARY_PATH'] = ':'.join(libs)
        lacks = [line for name, line in (('sycl', NEEDS), ('ze_loader', DRIVER)) if not ctypes.util.find_library(name) and not any(glob.glob(os.path.join(x, 'lib%s.so.*' % name)) for x in libs)]
        if lacks:
            say("For its quicker build, SYCL, llama.cpp needs Intel's run-time, once: %s%s" % (' ; '.join(lacks), instead))
            return None
    try:
        if new or not os.path.exists(exe):
            shutil.rmtree(folder, ignore_errors=True)
            bring(card, folder, True)
        if devices(exe, env):
            return exe, env, os.path.join(folder, 'built-' + first.fits.word(card['name']))
        said = "it sees no card. Is Intel's driver for computing there? " + ('' if windows else DRIVER)
    except (record.Refused, OSError, subprocess.SubprocessError) as e:
        said = str(e)
    say("llama.cpp's quicker build, SYCL, does not run here: %s.%s" % (said.strip().rstrip('.'), instead))
    return None


def devices(exe, env=None):
    """the cards llama.cpp can use here, the one with the most room first -> [(its word for one, the card's name, its GB)]"""
    out = subprocess.run([exe, '--list-devices'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, universal_newlines=True, encoding='utf-8', errors='replace', env=env, timeout=300).stdout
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


def asked(port, body, wait, kernels):
    """one answer of a server that may still build kernels for it: a word every half minute"""
    got = []
    def ask():
        try:
            got.append(reply(port, '/v1/chat/completions', body, wait))
        except Exception as e:
            got.append(e)
    t, begun = threading.Thread(target=ask, daemon=True), time.monotonic()
    t.start()
    while t.join(30) or t.is_alive():
        say('  still building the kernels for this: %d s, %d MB of them' % (time.monotonic() - begun, size(kernels) >> 20))
    if isinstance(got[0], Exception):
        raise got[0]
    return got[0]


def up(proc, port, folder, gb, kernels=None):
    """waits until it answers, and says what is going on meanwhile; False when it stopped. kernels: the folder that fills while SYCL builds them, at its first start"""
    was = last = size(folder)
    built = size(kernels) if kernels else 0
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
        if kernels and t - told > 30 and size(folder) == last:
            now = size(kernels)
            say('  still building the kernels for this card: %d s, %d MB of them' % (t - begun, now >> 20))
            if now > built:
                moved = t
            built, told = now, t
        elif t - told > 15 and (not kernels or size(folder) > last) or t - told > 3 and told == begun and not kernels:
            n = size(folder)
            if n > last:
                moved = t
            say('  fetching the model: %.1f GB since the start, %d MB/s; %s' % ((n - was) / 1e9, (n - last) / 1e6 / (t - told), 'the whole is about %.2g GB' % gb if (n - was) / 1e9 < gb else 'the last of it') if n > last else '  reading the model from the disk into memory, %d s; up to 3 minutes' % (t - moved))
            last, told = n, t
        if t - moved > (BUILDING if kernels else PATIENCE):
            raise record.Refused('nothing moved for %d minutes' % ((t - moved) // 60))
    return False


def why(log):
    """what the log says of its end, and what to do"""
    with open(log, encoding='utf-8', errors='replace') as f:
        text = f.read()
    hint = next((do for x, do in STOPS if re.search(x, text)), 'Its last words are above. The whole log: %s' % log)
    return '\n'.join('  ' + x[:200] for x in text.strip().split('\n')[-6:]) + '\n' + hint


def left(path):
    """a server an earlier run could not stop any more, killed outright itself, holds the room of the next one: it is stopped now, when it is still that one"""
    if os.name == 'nt':   # there no program here says what a number runs, and os.kill(it, 0) would send Ctrl+C
        return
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


def play(a, p, card, memory, again, job='one chat', more='', new=False, stay=False, vulkan=False):
    """p: an answer of first.files; again: the line that was given; more: words added to the line of llama-server. On an Arc card with SYCL where it runs, and with Vulkan where it does not"""
    if platform.system() in UNTRIED:
        say(UNTRIED[platform.system()])
    quick = first.arc(card) and not vulkan and sycl(card, new)
    if quick:
        try:
            return once(a, first.quicker(p, first.shelf(), card), card, memory, again, job, more, stay, *quick)
        except record.Refused as e:
            say('With SYCL it did not go: %s\n\nNow the same with Vulkan, which is slower. --vulkan at the end of the line goes there at once.' % e)
    return once(a, p, card, memory, again, job, more, stay, server(card, new))


def told(chat, most):
    """a question to llama-server that is answered at once: each model is told in its own word not to think first (enable_thinking for most, reasoning_effort for others), and the server gives those
    that listen to neither no token for it. On LFM2.5 and Inkling, which thought through their first minute, all three together gave an answer to read (2026-12-30)"""
    return {'messages': chat, 'max_tokens': most, 'reasoning_effort': 'none', 'thinking_budget_tokens': 0, 'chat_template_kwargs': {'enable_thinking': False}}


def answer(m):
    """what a person reads of a message: without the thoughts, or the empty brackets of them, that some models write into it"""
    return re.sub(r'^\s*<think>.*?(</think>|$)', '', m.get('content') or '', flags=re.S).strip()


def means(words, seconds):
    """a speed as a person feels it"""
    x = words / seconds / READS
    return 'You read about %d words a second: it writes %s.' % (READS, '%s times as fast, so you never wait for the next word' % first.round2(x) if x >= 1.5 else 'about as fast as you read' if x >= .8 else 'slower, %s words a second, so you wait for it' % first.round2(x * READS))


def once(a, p, card, memory, again, job, more, stay, exe, env=None, built=None):
    """env, built: the environment of the SYCL build, and the file that says its kernels are built"""
    f, kernels = p['file'], env['SYCL_CACHE_DIR'] if env and not os.path.exists(built) else None
    line = first.line(p, memory).split()[1:]
    extra = shlex.split(more)
    if '-cmoe' in extra or '--cpu-moe' in extra:   # said by hand what that word works out by itself
        line = [x for x in line if x != '--moe-cache-fit']
    seen = devices(exe, env)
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
    if kernels:
        say("This first start with SYCL takes long: it builds its kernels for this card before it answers, about 10 minutes with 8 threads of a processor, longer with fewer. It keeps them in %s, and every start after this one takes seconds. Not now? Ctrl+C, and the same line with --vulkan." % kernels)
    signal.signal(signal.SIGTERM, signal.default_int_handler)   # told to stop by another program: as with Ctrl+C the server goes too
    try:
        with open(log, 'w', encoding='utf-8') as out:
            proc = subprocess.Popen([exe, *line, *extra, '--host', '127.0.0.1', '--port', str(port)], stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
        with open(mark, 'w', encoding='utf-8') as out:
            json.dump([proc.pid, port], out)
        if not up(proc, port, cache(p['model']['repo']), gb, kernels):
            raise record.Refused('llama-server stopped before it answered:\n' + why(log))
        with open(log, encoding='utf-8', errors='replace') as t:
            if 'nothing is changed' in t.read():
                say('There was no room on the card for the busy parts after all: it runs as it would without --moe-cache-fit, and slower than said. Nothing for you to do.')
        chat, got, read = [], [], []
        if env:   # questions build kernels too, a longer one others: at a first start the second question waited 150 s without a word and wrote 43 tok/s, at the next start 100 (2026-12-29)
            say('First three questions of other lengths, not counted: the last kernels are built with them.')
            try:
                for ask in WAKES:
                    asked(port, told([{'role': 'user', 'content': ask}], 32), BUILDING, env['SYCL_CACHE_DIR'])
            except Exception as e:
                raise record.Refused('it did not answer (%s):\n%s' % (e, why(log)))
            with open(built, 'w', encoding='utf-8') as out:
                out.write(time.strftime('%Y-%m-%d %H:%M'))
        for i, ask in enumerate(ASKS):
            say('%d. %s' % (i + 1, ask))
            chat.append({'role': 'user', 'content': ask})
            for tries in range(3):
                body, had = told(chat, most), env and size(env['SYCL_CACHE_DIR'])
                try:
                    r = asked(port, body, BUILDING, env['SYCL_CACHE_DIR']) if env else reply(port, '/v1/chat/completions', body, max(PATIENCE, 4 * most / max(.2, p.get('low') or p['value'])))
                except Exception as e:
                    raise record.Refused('it did not answer (%s):\n%s' % (e, why(log)))
                if not env or size(env['SYCL_CACHE_DIR']) == had:
                    break
                say('   Kernels were built during this answer, so its speed does not count%s' % (': asked once more.' if tries < 2 else ', and neither did that of the two before it.'))
            else:   # no answer without a kernel built in it: its words go on in the chat, its speed goes nowhere
                chat.append({'role': 'assistant', 'content': answer(r['choices'][0]['message'])})
                continue
            m, t, cut = r['choices'][0]['message'], r['timings'], r['choices'][0].get('finish_reason') == 'length'
            text = answer(m)
            chat.append({'role': 'assistant', 'content': text})
            got.append((t['predicted_n'], t['predicted_ms']))
            if text and not m.get('reasoning_content'):
                read.append((len(text.split()), t['predicted_ms'] / 1e3))
            say('\n'.join(textwrap.fill(x, max(40, min(100, shutil.get_terminal_size().columns)), initial_indent='   ', subsequent_indent='   ') for x in text.splitlines() if x.strip()) or '   (it thinks before it answers and was stopped after %d tokens, so there is no answer to read; the speed is the same. --stay lets you chat with it)' % t['predicted_n'])
            say('   [it began after %s s and wrote %d tokens in %s s: %s tok/s%s%s%s]' % (first.round2(max(.1, t.get('prompt_ms', 0) / 1e3)), t['predicted_n'], first.round2(t['predicted_ms'] / 1e3), first.round2(t['predicted_per_second']), '; part of them it thought, which nobody reads' if m.get('reasoning_content') and text else '',
                                                                                     '; stopped here, it wanted to write more' if cut and text else '', '. The first answer waits longest, while the rest of the model is read from the disk' if len(got) == 1 and t.get('prompt_ms', 0) > 1e4 else ''))
        if not got:
            raise record.Refused('Kernels were built during every answer, so there is no speed to tell. They are kept, and the same line goes quicker the next time.')
        v = float('%.3g' % (1e3 * sum(n for n, _ in got) / sum(ms for _, ms in got)))
        one, two = (1e3 * n / ms for n, ms in (got[0], got[-1]))
        say('\nIt wrote %g tok/s. %s' % (v, 'You measured %.3g before.' % p['value'] if p['run'] else 'Said was about %s, likely %s to %s: %s.' % (*(first.round2(p[k]) for k in ('value', 'low', 'high')), 'inside' if p['low'] <= v <= p['high'] else 'outside, we were wrong')))
        if read:
            say(means(sum(n for n, _ in read), max(.001, sum(s for _, s in read))))
        if not .75 < two / one < 1.33:
            say('The second answer came %s, %s tok/s after %s.' % ('slower' if two < one else 'quicker', first.round2(two), first.round2(one)))
        say('Keep it, and the next forecasts lean on it:\n  %sadd %g tok/s --job %s --file %s%s --proof %s' % (first.SAY, v, shlex.quote(job) if job != 'one chat' else '"one chat"', f['id'], ' --what "%s"' % ', '.join(x for x in ('with SYCL' if env else 'with Vulkan' if first.arc(card) else '', 'with %s' % more if more else '') if x) if more or first.arc(card) else '', shlex.quote(log)))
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
