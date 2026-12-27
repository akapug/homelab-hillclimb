"""An agent can climb too: two skills lie in skills/ (how to climb, and what holds for a model server), and this puts them where an agent program looks for
skills. The first is a part of this program; where the second comes from, NOTICE says."""
import os
import shutil

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'skills')
AGENTS = (('Claude Code', 'CLAUDE_CONFIG_DIR'), ('Codex', 'CODEX_HOME'), ('Gemini', None))


def program(name):
    """what one types to start it; the folder of its settings is called so too, behind a dot"""
    return name.split()[0].lower()


def ours():
    return sorted(n for n in os.listdir(HERE) if os.path.isdir(os.path.join(HERE, n))) if os.path.isdir(HERE) else []


def found():
    """the agent programs on this computer -> [(name, the folder it reads skills from)]"""
    return [(name, os.path.join(os.path.expanduser(env and os.environ.get(env) or '~/.' + program(name)), 'skills')) for name, env in AGENTS if shutil.which(program(name))]


def lacking():
    return [(name, d) for name, d in found() if any(not os.path.lexists(os.path.join(d, s)) for s in ours())]


def hint(say):
    """one line, only where an agent program is found that has not got the skills"""
    names = [name for name, _ in lacking()]
    return '%s %s on this computer and can climb with you: %sskills   (gives it the two skills in %s, writes over nothing)' % (
        ' and '.join(names), 'is' if len(names) == 1 else 'are', say, HERE) if names else ''


def put(folders):
    """each skill into each folder; one that is there stays as it is -> lines"""
    out = []
    for d in folders:
        for s in ours():
            at = os.path.join(os.path.abspath(os.path.expanduser(d)), s)
            if os.path.lexists(at):
                out.append('left as it is: %s' % at)
            else:
                shutil.copytree(os.path.join(HERE, s), at)
                out.append('written: %s' % at)
    return out
