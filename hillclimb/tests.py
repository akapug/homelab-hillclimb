"""the tests of the program: they need this folder and nothing else.   python3 -m unittest hillclimb.tests"""
import html as html_
import datetime
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from hillclimb import agents, engine, first, fits, look, page, record
from hillclimb.__main__ import main

HERE = os.path.dirname(os.path.abspath(__file__))


def read(path):
    with open(path, encoding='utf-8') as f:
        return f.read()


class Case(unittest.TestCase):
    """an atlas of its own in a throwaway folder, and the command line on it"""
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d)
        self.at = os.path.join(self.d, 'garage')
        still = mock.patch('hillclimb.__main__.memory_speed', lambda *a, **k: None)   # what the memory of the computer under the test can do is not what is tested
        still.start(), self.addCleanup(still.stop)
        for name in ('allowed', 'at_it'):
            every = mock.patch('hillclimb.__main__.' + name, lambda: None)
            every.start(), self.addCleanup(every.stop)

    def cli(self, *a, atlas=None, rc=0):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            got = main(['--atlas', atlas or self.at] + list(a))
        self.assertEqual(got, rc, out.getvalue())
        return out.getvalue()

    def stranger(self, name='garage', speed=20):
        at = os.path.join(self.d, name)
        self.cli('init', at)
        self.cli('page', atlas=at)
        self.assertEqual(page.check(record.open_atlas(at), at), [], 'an empty atlas has a page')
        self.cli('record', 'cards', 'id=%s/one' % name, 'name=My card', 'kind=some-card', atlas=at)
        for v, agents in ((speed, 1), (speed + 5, 1), (speed + 40, 8)):
            self.cli('record', 'runs', 'card=%s/one' % name, 'job=one chat', 'agents=%d' % agents, 'value=%d' % v, 'unit=tok/s', 'proof=my log', atlas=at)
        self.cli('record', 'runs', 'card=%s/one' % name, 'job=first word', 'agents=1', 'value=3', 'unit=s', 'proof=my log', atlas=at)
        self.cli('record', 'runs', 'card=%s/one' % name, 'job=first word', 'agents=1', 'value=2', 'unit=s', 'proof=my log', atlas=at)
        self.cli('record', 'levers', 'id=%s/l-1' % name, 'what=bigger batches </script><b>', 'goal=speed', 'means=engine', 'state=open', 'cards=["some-card"]', 'plain=Bigger batches, not measured yet', atlas=at)
        return at


class Hillclimb(Case):
    def test_a_stranger_starts_empty_and_goes_round_once(self):
        self.stranger()
        runs = engine.best(record.open_atlas(self.at))[0]['runs']
        self.assertEqual([(r['job'], r['agents'], r['value']) for r in runs], [('first word', 1, 2), ('one chat', 1, 25), ('one chat', 8, 60)])
        self.assertIn('bigger batches', self.cli('next'))
        self.assertIn('nobody can say', self.cli('predict', 'l-1', '--value', '1.2', '--low', '1.1', '--high', '1.3', '--unit', 'x', '--job', 'one chat', '--agents', '8'))
        self.cli('predict', 'l-1', '--value', '80', '--low', '76', '--high', '90', '--unit', 'tok/s', '--job', 'one chat', '--agents', '8')
        self.assertIn('inside its own range', self.cli('predict', 'l-1', '--value', '2', '--low', '3', '--high', '4', '--unit', 'x', rc=2))
        self.assertIn('why', self.cli('record', 'levers', 'what=x', 'goal=speed', 'means=engine', 'state=closed', rc=2))
        end = ('close', 'l-1', '--verdict', 'kept', '--why', 'faster at 8', '--proof', 'my log')
        self.assertIn('--before', self.cli(*end, rc=2), 'a try ends with its numbers, or says why it has none')
        said = self.cli(*end, '--job', 'one chat', '--agents', '8', '--before', '60', '--after', '75', '--unit', 'tok/s')
        self.assertIn('1.2 times [1.1 to 1.3], measured 1.25: inside', said)
        self.assertIn('80 tok/s [76 to 90], measured 75: outside', said)
        a = record.open_atlas(self.at)
        u = engine.usual(a, 'engine')
        self.assertEqual((u['n'], u['inside'], u['much'], round(u['off'], 2)), (2, 1, 1, 5.21))
        self.assertIn('too few', engine.trust(u))
        f = next(iter(a.rows['forecasts'].values()))
        for new in (dict(f, value=1.25), dict(f, measured=9)):
            with self.assertRaises(record.Refused):
                a.append('forecasts', new)
        self.assertIn('before its result', self.cli('predict', 'l-1', '--value', '2', '--low', '1', '--high', '4', '--unit', 'x', rc=2))
        self.assertEqual(engine.best(a)[0]['heads'][0]['value'], 75, 'a kept change with its number is the best')
        self.assertEqual(a.rows['levers']['garage/l-1']['gain']['x'], 1.25)
        self.assertIn('plain', self.cli('record', 'levers', 'what=y', 'goal=speed', 'means=engine', 'state=noted', rc=2))
        self.assertIn('15 words', self.cli('plain', 'l-1', ' '.join(['word'] * 16), rc=2))
        self.assertNotIn('bigger batches', self.cli('next'))
        self.assertIn('is not JSON', self.broken())

    def test_a_kept_change_leaves_a_line_for_every_other_card(self):
        # 2026-12-30: a change kept on one card was asked of no other unless somebody thought of it, and the other card stood with nothing queued
        self.stranger()
        self.cli('record', 'cards', 'id=garage/two', 'name=Other card', 'kind=other-card')
        self.cli('record', 'levers', 'id=garage/l-2', 'what=read two prompts in one pass', 'goal=speed', 'means=engine', 'state=kept', 'cards=["some-card"]', 'plain=Two prompts read in one pass')
        said = self.cli('next', '--card', 'other-card')
        self.assertIn('CARRIED, not answered on other-card:', said)
        self.assertIn('carry from some-card: Two prompts read in one pass (l-2)', said)
        self.assertIn('Other card: nothing runs; first: carry from some-card: Two prompts', said)
        self.assertNotIn('CARRIED', self.cli('next', '--card', 'some-card'), 'the card it was kept on owes nothing')
        self.cli('record', 'levers', 'what=two prompts in one pass, on the other card', 'goal=speed', 'means=engine', 'state=closed', 'why=the engine does it already', 'from=l-2', 'cards=["other-card"]', 'plain=Already there in this engine')
        said = self.cli('next', '--card', 'other-card')
        self.assertNotIn('CARRIED', said, 'one line why not answers it')
        self.assertNotIn('carry from', said)

    def test_a_split_over_two_boxes_says_the_link_and_the_room(self):
        self.stranger()
        for n in ('a', 'b'):
            self.cli('record', 'cards', 'id=garage/' + n, 'name=Card ' + n, 'kind=card-' + n, 'box=box-' + n, 'gb=16', 'gb_s=500')
        self.cli('record', 'models', 'id=garage/m-mine', 'name=Mine')
        self.cli('record', 'files', 'id=garage/mine', 'model=garage/m-mine', 'name=4 bits', 'gb=13.4')
        said = self.cli('fits', '--card', 'card-a', '--card', 'card-b', '--boxes', '2', '--model', 'Mine')
        self.assertIn('LINK: none measured between box-a and box-b', said)
        self.assertIn('SPEED: no split is recorded as measured', said)

    def test_a_model_no_card_holds_is_answered_first_with_all_cards_as_one(self):
        self.stranger()
        for n, speed in (('fast', 800), ('slow', 400)):
            self.cli('record', 'cards', 'id=garage/' + n, 'name=Card ' + n, 'kind=card-' + n, 'box=box-' + n, 'gb=16', 'gb_s=%d' % speed, 'maker=nvidia')
        with open(os.path.join(self.at, 'picks.json'), 'w') as f:
            json.dump({'k': 1, 'counts': [[60, 30, 8, 2]]}, f)
        self.cli('record', 'models', 'id=garage/m-mine', 'name=Mine', 'picks=picks.json')
        self.cli('record', 'files', 'id=garage/mine', 'model=garage/m-mine', 'name=4 bits', 'gb=44', 'always=4', 'picked=40')
        said = self.cli('fits', 'Mine')
        self.assertTrue(said.startswith('ALL THE CARDS AS ONE'), said)
        self.assertRegex(said, r'Card fast +60.0 % of picks')   # 16 GB, less 4 read by every step: the busiest of four experts of 10 GB
        self.assertRegex(said, r'Card slow +30.0 % of picks')
        self.assertRegex(said, r'left in memory +10.0 % of picks: 2 experts')
        self.assertIn('round trip not measured', said)

    def test_a_record_names_no_file_outside_its_folder(self):
        # 2026-01-01, another family's read: a record somebody hands over made merge read and write any file of this computer
        self.stranger()
        theirs, mine = self.stranger('theirs'), os.path.join(self.d, 'mine.json')
        held = '{"k": 1, "counts": [[1]], "kept": "to myself"}'
        with open(mine, 'w') as f:
            f.write(held)
        os.symlink(mine, os.path.join(theirs, 'link.json'))
        os.symlink(mine, os.path.join(self.at, 'link.json'))
        for bad in (mine, '../mine.json', 'link.json'):
            self.assertIn("inside the record's folder", self.cli('record', 'models', 'id=garage/m-x', 'name=X', 'picks=' + bad, rc=2))
            with open(os.path.join(theirs, 'models.jsonl'), 'w') as f:
                f.write(json.dumps({'id': 'theirs/m-x', 'name': 'X', 'picks': bad}) + '\n')
            self.assertIn("inside the record's folder", self.cli('merge', theirs, rc=2))
            with open(mine) as f:
                self.assertEqual(f.read(), held)

    def test_a_measured_wire_is_not_overwritten_by_the_guess_for_another(self):
        self.stranger()
        for n, speed in (('fast', 800), ('near', 600), ('far', 400)):
            self.cli('record', 'cards', 'id=garage/' + n, 'name=Card ' + n, 'kind=card-' + n, 'box=box-' + n, 'gb=16', 'gb_s=%d' % speed, 'maker=nvidia')
        with open(os.path.join(self.at, 'picks.json'), 'w') as f:
            json.dump({'k': 1, 'counts': [[30, 25, 20, 10, 8, 7]]}, f)
        self.cli('record', 'models', 'id=garage/m-mine', 'name=Mine', 'picks=picks.json')
        self.cli('record', 'files', 'id=garage/mine', 'model=garage/m-mine', 'name=4 bits', 'gb=64', 'always=4', 'picked=60')
        a = record.open_atlas(self.at)
        def speed(rtt):
            a.meta['wires'] = [{'ends': ['box-fast', 'box-near'], 'rtt_ms': rtt}]
            return fits.pool(a, 'garage/m-mine')['speed'][0][1]
        self.assertLess(speed(50), speed(5))

    def test_how_long_one_task_took_stands_beside_the_speed(self):
        self.stranger()
        self.cli('record', 'cards', 'id=garage/c', 'name=Card C', 'kind=card-c', 'box=box-c', 'gb=16', 'gb_s=500')
        self.cli('record', 'models', 'id=garage/m-mine', 'name=Mine')
        self.cli('record', 'files', 'id=garage/mine', 'model=garage/m-mine', 'name=4 bits', 'gb=13.4')
        self.cli('add', '90', 's/task', '--job', 'a passing draft', '--pack', 'mine', '--card', 'card-c', '--model', 'Mine', '--proof', 'my notes, line 1')
        self.assertIn('one task done: 90 s, a passing draft', self.cli('fits', '--card', 'card-c', '--model', 'Mine'))

    def test_a_card_with_a_size_and_no_memory_speed_breaks_nothing(self):
        self.stranger()
        self.cli('record', 'cards', 'id=garage/mystery', 'name=Mystery Card', 'gb=12')
        self.cli('record', 'models', 'id=garage/m-mine', 'name=Mine')
        self.cli('record', 'files', 'id=garage/mine', 'model=garage/m-mine', 'name=4 bits', 'gb=13.4')
        self.cli('add', '20', 'tok/s', '--job', 'one chat', '--card', 'Mystery Card', '--model', 'Mine', '--proof', 'my notes')
        self.cli('page'), self.cli('fits', 'Mine')
        self.assertIn('gb_s=GB_A_SECOND', self.cli('fits', '--card', 'Mystery Card', '--model', 'Mine', rc=2))

    def test_the_page_says_how_the_smarts_of_a_model_were_read(self):
        self.stranger()
        self.cli('record', 'models', 'id=garage/m-mine', 'name=Mine')
        with open(os.path.join(self.at, 'packs.jsonl'), 'a') as f:
            for name, right, when in (('4 bits', 19, '2026-12-25'), ('2 bits', 11, '2026-12-06')):
                f.write(json.dumps({'id': 'garage/' + name[0], 'model': 'garage/m-mine', 'name': 'Mine ' + name, 'gb': 13, 'exams': [{'set': 'forty problems', 'right': [right, right], 'of': 40, 'judged': [1, 1], 'when': when}]}) + '\n')
        a = record.open_atlas(self.at)
        self.assertEqual(page.smarts(a, a.rows['models']['garage/m-mine']), 'Smarts read by forty problems: 4 bits 19, 2 bits 11 right of 40, last 2026-12-25.')

    def test_a_model_the_card_does_not_hold_is_no_dead_end(self):
        """a stranger's first three stops, 12-31: an empty table, a bare 'does not fit', and a card named after a start that saw none changing nothing"""
        at = os.path.join(self.d, 'mine')
        with mock.patch('hillclimb.__main__.at_work', lambda c: c):
            self.cli('start', at, '--card', 'none', '--memory', '16', atlas=at)
            self.cli('start', at, '--card', 'RTX 3060 12 GB', '--memory', '16', atlas=at)
        a = record.open_atlas(at)
        self.assertEqual(first.mine(a)['name'], 'RTX 3060 12 GB')
        said = self.cli('fits', 'Qwen3.8-Flash-Next', atlas=at)
        self.assertIn('beside 16 GB of main memory', said)
        self.assertRegex(said, r'wants about \d+ GB of main memory beside this card')
        self.assertRegex(said, r'no card of the list holds any file of it in a computer with 32 GB')

    def test_what_works_on_the_measured_brake_stands_first(self):
        self.stranger()
        self.cli('record', 'cards', 'id=garage/c', 'name=Card C', 'kind=card-c', 'box=box-c', 'gb=16', 'gb_s=500')
        with open(os.path.join(self.at, 'levers.jsonl'), 'a') as f:
            for ident, what, more in (('reads', 'Read the prompt in bigger pieces', {}), ('bus', 'Fewer bytes over the bus', {}), ('held', 'A try that was timed', {'braked': {'what': 'the bus, while writing', 'when': '2026-12-31'}})):
                f.write(json.dumps(dict({'id': 'garage/' + ident, 'what': what, 'goal': 'speed', 'means': 'kernel', 'state': 'noted' if more else 'open', 'word': 'noted' if more else 'open', 'cards': ['card-c'], 'when': '2026-12-30' if ident == 'bus' else '2026-12-31'}, **more)) + '\n')
        said = self.cli('next', '--card', 'card-c')
        self.assertLess(said.index('Fewer bytes over the bus'), said.index('Read the prompt in bigger pieces'), said)

    def test_the_measured_brake_is_said_and_none_is_said_to_be_none(self):
        self.stranger()
        self.assertIn('BRAKE not measured on some-card: the cheapest look is a trace of one step', self.cli('next', '--card', 'some-card'))
        self.cli('record', 'levers', 'id=garage/l-m', 'what=a trace of one step', 'goal=speed', 'means=engine', 'state=noted', 'cards=["some-card"]', 'plain=A trace of one step',
                 'braked={"what": "the processor takes 41 % of the time", "when": "2026-12-29"}')
        self.assertIn('BRAKE, measured 2026-12-29', self.cli('next', '--card', 'some-card'))

    def test_what_was_proven_and_is_not_in_service_is_said(self):
        # 2026-12-31: one model over two boxes was kept at 2.5 times and never put to work; "kept" read as "in use"
        self.stranger()
        self.cli('record', 'levers', 'id=garage/l-s', 'what=one model over two boxes', 'goal=reach', 'means=engine', 'state=kept', 'cards=["some-card"]', 'plain=One model over two boxes',
                 'idle={"why": "no model needs it", "pays": "a model larger than one card"}')
        said = self.cli('next', '--card', 'some-card')
        self.assertIn('PROVEN, NOT IN SERVICE:', said)
        self.assertIn('Not used: no model needs it. Would pay: a model larger than one card', said)

    def test_a_number_others_name_far_above_ours_is_said(self):
        # 2026-12-31: others wrote 110 tok/s with a model on a card since 12-18, and the record still said 35.4 to whoever asked
        self.stranger()
        self.cli('record', 'runs', 'card=garage/one', 'job=one chat', 'agents=1', 'value=35', 'unit=tok/s', 'proof=my log', 'model=Big Model 95B')
        self.cli('record', 'leads', 'what=Their engine', 'url=https://example.org/page', 'theirs={"value": 110, "unit": "tok/s", "agents": 1, "card": "some-card", "model": "Big Model"}')
        self.assertIn('OTHERS: Their engine 110 tok/s', self.cli('next', '--card', 'some-card'))

    def test_a_change_is_found_by_the_part_of_the_machine_it_works_on(self):
        # 2026-12-31: "like expert cache" gave page-cache lines first and "mixed-bit experts" nothing, though the record held the answers
        self.stranger()
        for i, what, more in (('a', 'fetch the next layer experts over PCIe ahead of time', ('state=closed', 'why=slower')),
                              ('b', 'one model over two boxes, the experts that do not fit in main memory', ('state=kept',)),
                              ('c', 'a louder fan', ('state=open',))):
            self.cli('record', 'levers', 'id=garage/l-' + i, 'what=' + what, 'goal=speed', 'means=engine', 'plain=' + what[:40], 'cards=["some-card"]', *more)
        said = self.cli('next', '--brake', 'bus')
        self.assertIn('(l-a): slower', said)
        self.assertIn('(l-b)', said)
        self.assertNotIn('(l-c)', said)
        self.assertEqual(self.cli('like', '--brake', 'bus'), said)

    def test_a_forecast_about_something_new_makes_its_record(self):
        # 2026-12-31: a forecast for a model new to the record was refused, and lay only in a file of its own
        self.stranger()
        end = ('--value', '100', '--low', '70', '--high', '130', '--unit', 'tok/s')
        said = self.cli('predict', 'a new model on a card nobody named', '--card', 'Fresh card', '--model', 'New model', *end)
        self.assertIn('written down as an open try', said)
        a = record.open_atlas(self.at)
        self.assertIn('New model', [m['name'] for m in a.rows['models'].values()])
        self.assertEqual(next(iter(a.rows['forecasts'].values()))['value'], 100)
        self.assertNotIn('written down as an open try', self.cli('predict', 'a new model on a card nobody named', *end), 'once is enough')
        self.assertIn('no record', self.cli('predict', 'l-deadbeef', *end, rc=2))

    def test_a_change_that_ran_before_it_was_written_down_is_one_line(self):
        # 2026-12-29: a try could be ended, but a finished change could not be added; the one who measured it sent its numbers to somebody else
        self.stranger()
        done = ('--verdict', 'kept', '--why', 'less waiting', '--proof', 'my log')
        said = self.cli('add', 'I raised the batch', rc=2)
        self.assertIn("close 'I raised the batch' --verdict", said)
        said = self.cli('close', 'I raised the batch', *done, rc=2)
        self.assertTrue(all(x in said for x in ('--goal', '--means', '--plain')), said)
        self.assertEqual(len(record.open_atlas(self.at).rows['levers']), 1, 'nothing half written')
        full = ('close', 'I raised the batch', '--goal', 'throughput', '--means', 'engine', '--plain', 'A larger batch, 5 % faster', *done, '--back', 'the old number', '--said', '+3 % [1, 6]')
        self.assertIn('--gain', self.cli(*full, rc=2), 'it has a number, or says why not')
        self.assertIn('+1.4 % [-0.3, 3.1]', self.cli(*full, '--gain', '5 percent', rc=2))
        self.assertIn('inside its range', self.cli(*full[:-1], '+3 % [4, 6]', '--gain', '+5 %', rc=2))
        self.assertEqual(len(record.open_atlas(self.at).rows['levers']), 1, 'nothing half written')
        self.assertIn('measured 5: inside', self.cli(*full, '--gain', '+5 % [2, 8]'))
        a = record.open_atlas(self.at)
        r = next(r for r in a.rows['levers'].values() if r['what'] == 'I raised the batch')
        self.assertEqual((r['state'], r['goal'], r['gain'], r['why'], r['cards']), ('kept', 'speed', {'x': 1.05, 'text': '+5 % [2, 8]'}, 'less waiting Way back: the old number.', ['some-card']))
        self.assertEqual([(f['lever'], f['value'], f['measured']) for f in a.rows['forecasts'].values()], [(r['id'], 3, 5)])
        self.assertIn('stands already', self.cli(*full, '--gain', '+5 % [2, 8]', rc=2))
        self.cli('close', 'A smaller index', '--on-paper', '--goal', 'speed', '--means', 'engine', '--plain', 'A smaller index, half a percent', '--verdict', 'closed', '--why', 'too little', '--proof', 'my sum', '--gain', '+0.5 %')
        self.assertEqual(next(r for r in record.open_atlas(self.at).rows['levers'].values() if r['what'] == 'A smaller index')['label'], 'DERIVED', 'what was worked out is not told as measured')
        r = next(r for r in record.open_atlas(self.at).rows['levers'].values() if r['what'] == 'A smaller index')
        self.assertEqual((r['why'], r.get('gain')), ('too little Worked out: +0.5 %.', None))
        self.assertIn('kept', self.cli('close', 'Half the threads', '--goal', 'speed', '--means', 'engine', '--plain', 'Half the threads, a third faster', *done, '--said', '+20 % [0, 40]', '--job', 'one chat', '--before', '60', '--after', '80', '--unit', 'tok/s', '--agents', '8'))
        a = record.open_atlas(self.at)
        b = next(r for r in a.rows['levers'].values() if r['what'] == 'Half the threads')
        self.assertEqual([(x['value'], x['before']) for x in a.rows['runs'].values() if x.get('lever') == b['id']], [(80, 60)])
        self.assertEqual([round(f['measured'], 1) for f in a.rows['forecasts'].values() if f['lever'] == b['id']], [33.3])
        self.cli('check')

    def broken(self):
        with open(os.path.join(self.at, 'runs.jsonl'), 'a') as f:
            f.write('{"id": \n')
        return self.cli('best', rc=2)

    def test_the_page_is_red_when_it_is_older_or_shows_another_number(self):
        self.stranger()
        self.cli('page')
        path = os.path.join(self.at, 'hillclimb.html')
        good = read(path)
        self.assertEqual(good.lower().count('</script>'), 2, 'a word in the record cannot end the script')
        self.cli('check')
        with open(path, 'w') as f:
            f.write(good.replace('"value":60', '"value":66'))
        self.assertIn('does not hold', self.cli('check', rc=1))
        with open(path, 'w') as f:
            f.write(good)
        a = record.open_atlas(self.at)
        a.append('runs', dict(next(iter(a.rows['runs'].values())), id='garage/r-x', value=61))
        self.assertIn('older than its record: runs.jsonl', self.cli('check', rc=1))

    def test_how_far_off_is_said_from_five_results_on(self):
        self.stranger()
        a = record.open_atlas(self.at)
        for n, (value, unit, better, got) in enumerate(((1.2, 'x', None, 1.08), (10, '% change', None, 21), (4, 'ms', None, 5), (.5, 'x', 'less', .4), (3, 'points', None, 0))):
            row = {'id': 'garage/f-%d' % n, 'when': '2026-12-01', 'what': 'x', 'value': value, 'low': value - 1, 'high': value + 1, 'unit': unit, 'means': 'engine', 'measured': got}
            a.append('forecasts', dict(row, better=better) if better else row)
            self.assertEqual('too few' in engine.trust(engine.usual(a, 'engine')), n < 4)
        self.assertEqual(engine.trust(engine.usual(a, 'engine')), 'Our forecasts for this kind: 3 of 5 inside the range, usually 15 % off; 3 promised too much.')

    def test_what_runs_now_is_not_the_best_ever(self):
        self.stranger()
        run = record.open_atlas(self.at).rows['runs']
        slow = next(i for i, r in run.items() if r['value'] == 20)
        self.cli('record', 'recipes', 'what=the old engine', 'card=garage/one', 'since=2026-12-01', 'until=2026-12-02')
        self.cli('record', 'recipes', 'what=the plain engine', 'card=garage/one', 'since=2026-12-02', 'runs=%s' % json.dumps([slow]))
        b = engine.best(record.open_atlas(self.at))[0]
        self.assertEqual((b['heads'][0]['value'], [(s['what'], s['at']['value']) for s in b['now']]), (60, [('the plain engine', 20)]))
        self.assertIn('runs now: the plain engine', self.cli('best'))

    def drawn(self, today):
        """the card rows the page writes"""
        return self.whole(page.build(record.open_atlas(self.at), built=today + 'T12:00:00Z')['hillclimb.html']).split('id="next"')[0]

    def whole(self, html, card=''):
        """the page's own script, run on the page's own data with a stand-in for the browser -> what it writes; card: what it answers for the one chosen"""
        path = os.path.join(self.d, 'draw.js')
        with open(path, 'w') as f:
            f.write('''const el = {}, doc = %s;
const box = i => el[i] = el[i] || { textContent: i === 'data' ? doc : '', innerHTML: '', value: '', hidden: true, dataset: {}, style: {}, options: i === 'card' ? [{ value: %s }] : [], classList: { toggle() {} }, addEventListener() {} };
globalThis.document = { body: { classList: { toggle() {} } }, getElementById: box, addEventListener() {} }; globalThis.addEventListener = () => {};
globalThis.matchMedia = () => ({ matches: false }); globalThis.location = { protocol: 'file:', hash: '#' + %s };
%s
setTimeout(() => console.log(box(%s).innerHTML), 50);''' % (json.dumps(page.STAMP.search(html).group(1)), json.dumps(card), json.dumps(card), html.rsplit('<script>', 1)[1].split('</script>')[0], json.dumps('run' if card else 'main')))
        r = subprocess.run(['node', path], capture_output=True, text=True, timeout=60)
        self.assertEqual((r.returncode, r.stderr), (0, ''))
        self.assertNotRegex(r.stdout, 'NaN|undefined|Infinity')
        return r.stdout

    @unittest.skipUnless(shutil.which('node'), 'needs node')
    def test_the_climb_of_a_card_with_no_number_one_and_more(self):
        self.cli('init', self.at)
        self.drawn('2026-12-20')
        self.cli('record', 'cards', 'id=garage/one', 'name=Card 1', 'kind=one')
        self.assertIn('Nothing measured yet', self.drawn('2026-12-20'))
        dots = lambda s: re.findall(r'<circle cx="([\d.]+)%" cy="([\d.]+)" r="4" fill="var\(--best\)"', s)
        run = lambda v, day, **k: self.cli('record', 'runs', 'card=garage/one', 'job=one chat', 'when=' + day, 'value=%s' % v, 'unit=tok/s', 'proof=my log', *['%s=%s' % t for t in k.items()])
        run(20, '2026-12-10')
        s = self.drawn('2026-12-20')
        self.assertEqual((len(dots(s)), s.count('class="hit"'), s.count('<text x="8.6%"')), (1, 1, 0), 'one dot, no scale made up')
        run(15, '2026-12-12')
        run(30, '2026-12-14')
        run(90, '2026-12-15', limit='two minutes')
        run(99, '2026-12-16', model='another')
        run(500, '2026-12-16', job='another')
        c = engine.climb(record.open_atlas(self.at), engine.best(record.open_atlas(self.at))[0], '2026-12-20')
        self.assertTrue(len({(r['job'], r['unit'], r.get('model')) for r in c['dots']}) == 1, 'a line never joins two kinds of work or two models')

    def test_the_best_so_far_steps_only_up_and_only_on_runs_that_hold(self):
        self.stranger()
        for v, day, more in ((20, '2026-12-10', []), (15, '2026-12-12', []), (90, '2026-12-13', ['limit=two minutes']), (61, '2026-12-14', [])):
            self.cli('record', 'runs', 'card=garage/one', 'job=one chat', 'when=' + day, 'value=%d' % v, 'unit=tok/s', 'proof=my log', *more)
        a = record.open_atlas(self.at)
        for r in a.rows['runs'].values():
            r['when'] = '2026-12-11' if r['value'] == 60 else r['when']
        c = engine.climb(a, engine.best(a)[0], '2030-01-01')
        self.assertEqual([a.rows['runs'][i]['value'] for i in c['steps']], [20, 60, 61])
        self.assertIn(90, [r['value'] for r in c['dots']])

    def test_start_and_add_are_all_a_stranger_needs(self):
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.d)
        cmd = lambda *a, rc=0: self.assertEqual((r := subprocess.run([sys.executable, '-B', '-m', 'hillclimb', *a], stdin=subprocess.DEVNULL, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=os.path.dirname(HERE)))).returncode, rc, r.stderr) or r.stdout + r.stderr
        self.assertIn('RTX 4090', cmd('start', '--card', 'rtx 4090'))
        self.assertIn('--job', cmd('add', '40', '--proof', 'x', rc=2))
        self.assertIn('--proof', cmd('add', '40', '--job', 'one chat', rc=2))
        self.assertIn('the best so far', cmd('add', '40', 'tok/s', '--job', 'one chat', '--proof', 'my log'))
        self.assertIn('The best for this is 40 tok/s', cmd('add', '30', '--proof', 'my log'))
        self.assertIn('the page is what the record says', cmd('check'))
        self.assertIn('my-record', cmd('start'), 'again: the same atlas, nothing doubled')
        a = record.open_atlas('my-record')
        self.assertEqual(([(r['job'], r['value'], r['unit']) for r in a.rows['runs'].values()], [c['gb'] for c in a.rows['cards'].values()]), ([('one chat', 40, 'tok/s'), ('one chat', 30, 'tok/s')], [24]))
        self.assertRegex(cmd('start', 'other'), 'Found in this computer|the answer is for the processor alone', 'nobody sits there: the card, or the processor, that is in here')

    def test_it_starts_where_python_lacks_what_only_unix_has(self):
        # 2026-12-27, a reader before it was given away: record.py asked for fcntl, so on Windows every command, --help too, would have died at once
        bare = '''import os, runpy, signal, sys
for m in ('fcntl', 'termios', 'pwd', 'grp', 'resource', 'syslog'):
    sys.modules[m] = None
for m, names in ((os, 'fork sched_getaffinity sysconf getuid geteuid getgid killpg getpgid setsid uname getloadavg statvfs'), (signal, 'SIGKILL SIGHUP SIGALRM alarm')):
    for n in names.split():
        if hasattr(m, n):
            delattr(m, n)
sys.argv = ['hillclimb'] + sys.argv[1:]
runpy.run_module('hillclimb', run_name='__main__', alter_sys=False)'''
        env = dict(os.environ, PYTHONPATH=os.path.dirname(HERE), PYTHONDONTWRITEBYTECODE='1')
        for name in sorted(n[:-3] for n in os.listdir(HERE) if n.endswith('.py') and n not in ('__main__.py', 'tests.py')):
            r = subprocess.run([sys.executable, '-c', bare.split('sys.argv =')[0] + 'import hillclimb.' + name], env=env, capture_output=True, text=True)
            self.assertEqual((r.returncode, r.stderr), (0, ''), name)
        for line in (['--help'], ['start', '--card', 'RTX 4070', '--memory', '32'], ['pick', '--why'], ['add', '40', 'tok/s', '--job', 'one chat', '--proof', 'my log'], ['next'], ['best'], ['check']):
            r = subprocess.run([sys.executable, '-c', bare, *line], cwd=self.d, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, (line, r.stderr[-2000:]))

    def test_a_card_is_the_one_that_was_named_never_its_neighbour(self):
        # 2026-12-25: "RTX 4070" (12 GB at 504 GB/s) was answered with the RTX 4070 Ti Super
        a = record.init(self.at)
        every = fits.catalogue()
        self.assertEqual(len({c['name'] for c in every}), len(every))
        self.assertEqual(len({c['kind'] for c in every}), len(every))
        for c in every:
            self.assertEqual([x['name'] for x in fits.called(a, c['name'])], [c['name']])
            sizes = [x['name'] for x in every if x['of'] == c['of']]
            got = [x['name'] for x in fits.called(a, c['of'])]
            self.assertEqual([x for x in got if x in sizes], sizes, 'every size of it, and more only where two cards carry one name')
            self.assertTrue(set(got) == set(sizes) or c.get('also') or any(c['of'] in (x.get('also') or []) for x in every), (c['of'], got))
        one = lambda text: [(c['name'], c['gb'], c['gb_s']) for c in fits.called(a, text)]
        self.assertEqual(one('RTX 4070'), [('RTX 4070', 12, 504)])
        self.assertEqual(one('NVIDIA GeForce RTX 4070 SUPER'), [('RTX 4070 Super', 12, 504)])
        self.assertEqual(one('4070 ti super'), [('RTX 4070 Ti Super', 16, 672)])
        self.assertEqual(one('rtx3060 12gb'), [('RTX 3060 12 GB', 12, 360)])
        self.assertEqual([c[0] for c in one('RTX 3060')], ['RTX 3060 12 GB', 'RTX 3060 8 GB'])
        self.assertEqual([c[0] for c in one('RTX 4060 Ti')], ['RTX 4060 Ti 16 GB', 'RTX 4060 Ti 8 GB'])
        self.assertGreater(len(one('Apple M4 Max')), 3)
        self.assertEqual(one('RTX 40'), [])
        self.assertIn('RTX 4070 Ti', fits.close(a, 'RTX 4070 Ti Supreme'))

    @unittest.skipUnless(shutil.which('node'), 'needs node')
    def test_the_page_answers_for_any_card_what_pick_answers(self):
        # 2026-12-26: "what runs on my computer?" is asked on the page of a record that never saw that computer
        self.cli('init', self.at)
        self.cli('record', 'cards', 'name=The computer', 'kind=none', 'gb=0', 'gb_s=0')
        a = record.open_atlas(self.at)
        html = page.build(a, self.at)['hillclimb.html']
        said = first.every(a)
        self.assertEqual({c[0] for c in said['cards']}, {c['kind'] for c in fits.catalogue()} | {'none'})
        self.assertTrue(all(c[4] and said['rows'][i] for c in said['cards'] for held in c[4] for cell in held for i in cell), 'every card has an answer')
        # 2026-12-27: beside 32 GB of memory stood "12 GB of it a word table that stays on the disk", and the line left it there: what is named here lies in memory, all of it
        tables = {i for i, x in enumerate(said['files']) if x[7] > first.HUGE}
        self.assertTrue(tables and all(('--lazy-mode off --load-mode none' in x[8]) == (i in tables) for i, x in enumerate(said['files'])))
        both = {c['kind'] for c in fits.catalogue() if c.get('shared')}   # card and processor use the same memory
        for c in said['cards']:
            for held in c[4]:
                for gb, cell in zip([c[2]] if c[0] in both else first.GB, held):
                    for i, _, _, _, off, *_ in [r for n in cell for r in said['rows'][n] if r[0] in tables]:
                        on = said['files'][i][4] if c[0] in both else off
                        self.assertLessEqual(on + said['files'][i][7], gb * fits.GIB - 6.9, (c[1], gb, said['files'][i][3]))
        ti = next(c for c in said['cards'] if c[1] == 'GTX 1080 Ti')   # 7 GB of it in other hands: the processor works on a part, and how many of its cores rest is asked
        cell, card = ti[4][first.TAKEN.index(7)][first.GB.index(32)], next(c for c in fits.catalogue() if c['name'] == 'GTX 1080 Ti')
        for i, more in zip(cell, [{}] + [{'cores': n} for n in first.CORES], strict=True):
            want = first.pick(None, dict(card, used=7), dict({'gb': 32, 'gb_s': fits.SLOW}, **more), 3)[:3]
            self.assertEqual([(x[1], x[2], x[3]) for x in said['rows'][i]], [tuple(float('%.2g' % p[k]) for k in ('value', 'low', 'high')) for p in want], more)
        for kind in ('rtx-4060', 'rtx-3060', 'rtx-5090', 'rx-7900-xtx', 'tesla-t4', 'arc-b580', 'apple-m4-24-gb', 'none'):
            card = first.NONE if kind == 'none' else next(c for c in fits.catalogue() if c['kind'] == kind)
            got, want = self.whole(html, kind), first.pick(None if card.get('gb') else a, card, {'gb': card.get('shared') or 32, 'gb_s': fits.SLOW})
            self.assertEqual([html_.unescape(re.sub('<[^>]+>', '', x)) for x in re.findall(r'<code class="line">(<span>llama-server.+?)</code>', got)], [first.line(p, {}) for p in want], kind)
            self.assertEqual([float(x) for x in re.findall(r'<span class="n top">~([\d.]+)', got)], [float('%.2g' % p['value']) for p in want if not p.get('seen')], kind)
            self.assertEqual([float(x) for x in re.findall(r'<span class="n top">([\d.]+)', got)], [float('%.3g' % p['value']) for p in want if p.get('seen')], 'measured, so without the sign for about')
            self.assertEqual([(float(x), float(y)) for x, y in re.findall(r'<span class="n sub">(?:measured<br>)?([\d.]+) to ([\d.]+)', got)], [(float('%.2g' % p['low']), float('%.2g' % p['high'])) for p in want], kind)
            # 2026-12-27: "about 1 GB of the card stays free" was public beside a line that fills it, and nobody saw that 2 GB in other hands take 120 to 34
            close = [p['z']['close'] for p in want]
            self.assertEqual(['It fills the card' in got, 'A line with --fit-target 256 fills' in got, 'It leaves about 1 GB' in got], [all(close), any(close) and not all(close), bool(card.get('gb')) and not any(close)], kind)
            self.assertEqual("NVIDIA's own driver" in got, card.get('maker') == 'nvidia', kind)
            if card.get('gb') and not card.get('shared') and card['gb'] > 5:
                less = first.pick(None, dict(card, used=2), {'gb': 32, 'gb_s': fits.SLOW})[0]['value']
                self.assertEqual(re.findall(r'With 2 GB held .*?writes ~([\d.]+) tok/s, not ~([\d.]*\d)', got), [('%.3g' % float('%.2g' % less), '%.3g' % float('%.2g' % want[0]['value']))] if float('%.2g' % want[0]['value']) >= 1.2 * float('%.2g' % less) else [], kind)

    def test_a_speed_measured_on_this_card_goes_before_one_worked_out(self):
        # 2026-12-27: Gemma-4-E4B wrote 57.5 on an old card, the run was in the record, and the next version still said about 21 for the same file on the same card
        d, n = first.shelf(), 0
        for name, gb_s, i, value, *said in d['played']:
            m, _ = first.on_list(d)[i]
            for card in [c for c in fits.catalogue() if name in (c['name'], c['of']) and abs(c['gb_s'] / gb_s - 1) < .05]:
                p = next((p for p in first.files(None, m, card, {'gb': 64, 'gb_s': fits.SLOW}, d) if p['file']['id'] == i), None)
                if said and p and not p['z']['off'] and said[1:] in ([], [card.get('shared')]):
                    n += 1
                    self.assertEqual((p['value'], p.get('seen')), (value, said[0]), (card['name'], i))
                    self.assertTrue(p['low'] < value < p['high'] < 1.6 * p['low'], (card['name'], i))
                elif p and not any(r[:3] == [name, gb_s, i] and r[4:] for r in d['played']):
                    self.assertNotIn('seen', p, 'another program, another size of the card, or a part in main memory: not what was measured')
        self.assertGreater(n, 30)
        # 2026-12-29: run said about 30 tok/s to the owner of an Arc and wrote 88. With SYCL a number measured with SYCL is shown, and whose it is; a card of the same maker that nobody measured is said more than Vulkan writes
        arc = next(c for c in fits.catalogue() if first.same(c) in d['law']['sycl']['wrote'])
        said = lambda c, **k: next(p for p in first.files(None, m, c, {'gb': 64, 'gb_s': fits.SLOW}, dict({x: y for x, y in d.items() if x[0] != '_'}, **k)) if p['file'] is f)
        for i, (v, words) in d['law']['sycl']['wrote'][first.same(arc)].items():
            m, f = first.on_list(d)[i]
            p = first.quicker(said(arc), d, arc)
            self.assertEqual((p['value'], p['seen']), (v, words))
        m, f = first.on_list(d)['gemma-4-e4b-ud-q4-k-xl']
        p = said(arc, played=[r for r in d['played'] if (r[0], r[2]) != (arc['name'], f['id'])])
        self.assertNotIn('seen', p)
        self.assertTrue(59.3 / 1.5 < p['value'] < 59.3 * 1.5, 'the forecast for that card with its own speed left out: 16 before, %.3g now' % p['value'])
        self.cli('init', self.at)   # and one's own run goes before what others had
        self.assertIn('Gemma-4-26B-A4B, UD-Q3_K_XL: 44.9 tok/s, measured on such a card by us', self.cli('pick', '--card', 'Tesla T4', '--memory', '32'))
        self.cli('add', '40', 'tok/s', '--job', 'one chat', '--file', 'gemma-4-26b-a4b-ud-q3-k-xl', '--card', 'Tesla T4', '--proof', 'my log')
        self.assertIn('Gemma-4-26B-A4B, UD-Q3_K_XL: 40 tok/s, measured by you', self.cli('pick', '--card', 'Tesla T4', '--memory', '32'))

    def test_a_model_larger_than_the_card_is_not_left_to_the_processor(self):
        # 2026-12-26, a stranger on a GTX 1080 Ti: 12 tok/s were promised and 5.2 came; with --moe-cache-fit the same file wrote 10 and more
        card = lambda name: next(c for c in fits.catalogue() if c['name'] == name)
        rows = lambda name: [(p['z']['off'] > 0, first.line(p, {}).endswith(' --moe-cache-fit')) for p in first.pick(None, card(name), {'gb': 32, 'gb_s': fits.SLOW}) if p['file']['share'] < 1]
        self.assertIn((True, True), rows('RTX 4060'))
        self.assertTrue(all(off == said for off, said in rows('RTX 4060') + rows('RTX 5090')))
        self.assertTrue(not any(said for _, said in rows('RX 7600')), 'llama.cpp has it for NVIDIA cards only')
        # the ninth, with 4 GB of that card free: 22 tok/s were said for gpt-oss-20b and 6.6 came, for only 11 % of its experts found room; left to the processor it wrote 11.3
        beside = {p['model']['name']: p for p in first.pick(None, dict(card('GTX 1080 Ti'), used=7), {'gb': 64, 'gb_s': 35, 'cores': 6}, 99)}
        for name, kept, got in (('LFM2.5-8B-A1B', True, 49), ('gpt-oss-20b', False, 11.3), ('Gemma-4-26B-A4B', False, 8.2)):
            p = beside[name]
            self.assertEqual(p['z']['cache'], kept, name)
            self.assertTrue(p['low'] <= got <= p['high'], (name, p['low'], got, p['high']))

    def test_the_first_minute_answers_and_the_first_run_corrects_it(self):
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.d)
        cmd = lambda *a, rc=0: self.assertEqual((r := subprocess.run([sys.executable, '-B', '-m', 'hillclimb', *a], stdin=subprocess.DEVNULL, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=os.path.dirname(HERE)))).returncode, rc, r.stderr) or r.stdout + r.stderr
        self.assertIn('RTX 3060 8 GB', cmd('start', '--card', 'RTX 3060', rc=2), 'two sizes: it asks')
        self.assertEqual(os.listdir('.'), [], 'and makes nothing before it knows')
        said = cmd('start', '--card', 'RTX 4070', '--memory', '32')
        self.assertIn('12 GB read at 504 GB/s', said)
        self.assertEqual(len(set(re.findall(r' -m hillclimb run \S+', said))), 3)
        self.assertIn('UD-IQ2_XXS -c 16384 --prompt-hints off -np 1 --no-mmproj --lazy-mode off --load-mode none --fit-target 256\n', cmd('pick', '--why'), 'the line that was played: without its last word it wrote a third, and with room for four chats another one half')
        self.assertIn('pick --why', said, 'the long words stand behind one more word')
        self.assertIn('8 of 10 inside', cmd('pick', '--why'))
        a = record.open_atlas('my-record')
        card, memory = first.mine(a), {'gb': 32, 'gb_s': fits.SLOW}
        was = first.pick(a, card, memory)
        speeds = lambda a: {p['file']['id']: p['value'] for m in first.shelf()['models'] for p in first.files(a, m, card, memory) if not p['z']['off'] and p['model']['name'] != was[0]['model']['name']}
        before = speeds(a)
        for p in first.pick(a, card, memory, 99):
            lies = p['file']['always'] + p['file']['picked']
            self.assertLessEqual(lies - p['z']['off'], 12 * fits.GIB)
            self.assertLessEqual(p['z']['off'], 32 * fits.GIB * fits.USABLE)
            self.assertLess(p['value'], 1 / p['z']['t'], 'never more than the memories can hand over')
        larger = lambda gb: max(p['file']['always'] + p['file']['picked'] for p in first.pick(a, card, {'gb': gb, 'gb_s': 40}, 99))
        self.assertGreater(larger(32), 12 * fits.GIB, 'main memory counts for a file larger than the card')
        half = '%.1f' % (was[0]['value'] / 2)
        said = cmd('add', half, 'tok/s', '--job', 'one chat', '--pack', was[0]['file']['id'], '--proof', 'my log')
        self.assertIn(was[0]['model']['name'] + ' ' + half.replace('.0', '') + ' tok/s, measured by you (', said)
        a = record.open_atlas('my-record')
        now, after = first.pick(a, card, memory), speeds(a)
        self.assertEqual((now[0]['file']['id'], now[0]['value']), (was[0]['file']['id'], float(half)))
        self.assertGreater(len(before), 5)
        for i in before:
            self.assertAlmostEqual(after[i] / before[i], .5 ** .5, 2, 'one run of another model: half the way in steps of times')
        self.assertIn('the page is what the record says', cmd('check'))
        self.assertIn(was[1]['model']['name'], open('my-record/hillclimb.html', encoding='utf-8').read())

    def test_a_run_corrects_the_forecast_or_says_why_not(self):
        # 2026-12-25, a stranger with a server log: his run of a file nobody listed was written down, the next answer was word for word the one before, and nothing said so
        self.cli('init', self.at)
        self.cli('record', 'cards', 'name=RTX 4070')
        add = lambda *more: self.cli('add', '40', 'tok/s', '--job', 'one chat', '--proof', 'my log', *more)
        said = add('--card', 'Quadro RTX 6000', '--model', 'Another')
        self.assertIn('24 GB read at 672 GB/s', said, 'a card the atlas has not met is brought in')
        self.assertIn('corrects no forecast', said)
        answer = lambda: self.cli('pick', '--memory', '32').split('For one chat')[1]
        self.assertIn('Quadro RTX 6000, 24 GB', self.cli('pick'), 'the answer is for the card of the last run')
        was = answer()
        said = self.cli(*shlex.split(re.search(r'hillclimb (record runs .*)', said).group(1).replace('SIZE_OF_THE_FILE', '8.5')))
        self.assertIn('That corrects the forecast for the Quadro RTX 6000', said)
        self.assertNotEqual(was, answer())
        self.assertIn('lean on your run of Another: 40 tok/s for one chat', self.cli('pick'))
        was = answer()
        for bad in (('--gb', '.9'), ('--gb', '60'), ('--gb', '8.5', '--agents', '4'), ('--gb', '8.5', '--job', 'reading')):
            self.assertIn('corrects no forecast', add('--card', 'Quadro RTX 6000', '--model', 'Third', *bad), bad)
            self.assertEqual(was, answer(), bad)
        self.assertIn('qwen3-8b-q8-0', add('--card', 'Quadro RTX 6000', '--model', 'Qwen3-8B'), 'the files of a model of the list are named')
        self.assertIn('RTX 4070, 12 GB', self.cli('pick', '--card', 'RTX 4070 12GB'))
        # the second try: 39.8 tok/s of one of 13 chats was taken as one chat's speed, and 81.7 with drafts as plain writing
        file_ = ('--card', 'Quadro RTX 6000', '--pack', 'qwen4-35b-a3b-ud-q4-k-m')
        said = add(*file_)
        said = self.cli(*shlex.split(re.search(r'hillclimb (record runs id=\S+ agents=\S+ value=[A-Z_]+)', said).group(1).replace('HOW_MANY', '13').replace('ALL_OF_THEM_TOGETHER', '517')))
        self.assertIn('of 13 chats at once', said)
        self.assertIn('517 tok/s for 13 chats together, 39.8 each', self.cli('pick'))
        others = lambda: re.findall(r'(?m)^[23]\. .*', self.cli('pick'))
        was = others()
        self.assertIn('with drafts', add(*file_, '--drafts'))
        self.assertIn('40 tok/s, measured by you, with drafts', self.cli('pick'))
        self.assertEqual(was, others())

    def test_every_card_of_the_list_names_the_page_its_numbers_were_read_on(self):
        with open(os.path.join(HERE, 'cards.json'), encoding='utf-8') as f:
            rows = json.load(f)
        bare = [c['name'] for c in rows if not (src := [c['src']] if isinstance(c.get('src'), str) else c.get('src')) or not all(re.match(r'https://[\w.-]+/\S+$', x) for x in src)]
        self.assertEqual(bare, [], 'a size and a speed nobody can look up are not in the list')
        self.assertEqual(len({c['name'] for c in rows}), len(rows))

    def test_every_card_of_a_computer_is_named_and_one_nobody_knows_is_asked_for(self):
        # 2026-12-25, two strangers: "Found in this computer: GTX 1080 Ti." where a Radeon VII sat beside it, and "No card" on a computer with two new Arc cards
        from . import __main__ as cli
        def here(*devices, nvidia='', lspci=''):
            top = tempfile.mkdtemp(dir=self.d)
            for i, (vendor, device, more) in enumerate(devices):
                os.makedirs(d := os.path.join(top, '0000:%02x:00.0' % (i + 1)))
                for k, v in dict({'class': '0x030000', 'vendor': vendor, 'device': device}, **more).items():
                    with open(os.path.join(d, k), 'w') as f:
                        f.write(v)
            said = {'nvidia-smi': nvidia, 'lspci': lspci}
            run = lambda c, **k: subprocess.CompletedProcess(c, 0 if said.get(c[0]) else 1, said.get(c[0], ''), '')
            with mock.patch.object(cli, 'SYS', top), mock.patch.object(cli.subprocess, 'run', run):
                return cli.in_here()
        radeon, arc = ('0x1002', '0x66af', {'mem_info_vram_total': str(16 << 30)}), ('0x8086', '0xe20b', {})
        self.assertEqual([c['name'] for c in here(('0x10de', '0x1b06', {}), radeon, ('0x1a03', '0x2000', {}), nvidia='NVIDIA GeForce GTX 1080 Ti, 11264')], ['GTX 1080 Ti', 'Radeon VII'])
        self.assertEqual([c['name'] for c in here(arc, arc)], ['Arc B580'] * 2)
        self.assertEqual(here(('0x8086', '0xffff', {}))[0], {'number': '8086:ffff'})
        caged = here(lspci='0000:23:00.0 VGA compatible controller [0300]: Intel Corporation Battlemage G21 [Intel Graphics] [8086:e20b]\n0000:8d:00.0 VGA compatible controller [0300]: NVIDIA Corporation GP102 [GeForce GTX 1080 Ti] [10de:1b06] (rev a1)')
        self.assertEqual([c['name'] for c in caged], ['Arc B580', 'GTX 1080 Ti'], 'a container without /sys')
        self.assertTrue(here()[0]['blind'], 'and without either: it cannot look, which is not the same as no card')
        self.assertNotIn('number', here(('0x1002', '0x13c0', {'mem_info_vram_total': str(512 << 20)}))[0], 'a graphics part of the processor')

        # 2026-12-26, a stranger whose card already carried 7.3 GB of other programs was offered files for the whole of it; another card stood under a power limit
        busy = here(nvidia='NVIDIA GeForce GTX 1080 Ti, 11264, 7299, 250.00, 250.00')[0]
        self.assertEqual((busy['used'], 'cap' in busy), (7.1, False))
        self.assertEqual(here(nvidia='NVIDIA GeForce RTX 3090, 24576, 300, 200.00, 350.00')[0], {'name': 'RTX 3090', 'gb': 24, 'cap': 200, 'stock': 350})
        card = dict(fits.sized('GTX 1080 Ti'), name='GTX 1080 Ti')
        on = lambda c: [p['file']['always'] + p['file']['picked'] - p['z']['off'] for p in first.pick(None, c, {'gb': 32, 'gb_s': 40}, 99)]
        self.assertGreater(max(on(card)), 8)
        self.assertLess(max(on(dict(card, used=7.1))), 11 * fits.GIB - 7.1)
        self.assertIn('in use by other programs', '\n'.join(first.told(None, dict(card, used=7.1), {'gb': 32, 'gb_s': 40}, '')))

        # the same day: 20 threads on the 8 cores it might use wrote 20 tok/s, 8 threads 47
        said = lambda **k: '\n'.join(first.told(None, card, dict({'gb': 32, 'gb_s': 40}, **k), '', why=True))
        self.assertNotIn(' -t ', said())
        self.assertRegex(said(threads=8), r'llama-server -hf \S+ -c \d+.* -t 8\n')
        self.assertIn('about 3 of the 4 cores busy', said(busy=(3, 4)))

    def test_what_you_measured_as_slow_does_not_stand_first(self):
        # 2026-12-26, a computer without a card: after his own runs the slowest, 5.2 tok/s, stood first as "quick enough", before one of 18.7
        self.cli('start', self.at, '--no-open', '--card', 'none', '--memory', '32')
        for v, pack in ((18.7, 'lfm2-5-8b-a1b-ud-q4-k-xl'), (5.2, 'inkling-2-mini-ud-q2-k-xl')):
            self.cli('add', str(v), 'tok/s', '--job', 'one chat', '--pack', pack, '--proof', 'my log')
        said = self.cli('pick', '--memory', '32')
        self.assertNotRegex(said, r'\n1\. Inkling|start with Inkling')
        self.assertIn('Inkling-2-Mini, UD-Q2_K_XL: 5.2 tok/s, measured by you', said, 'and it is still in the answer')
        # the same day: it writes at 18.7 tok/s, thinks first, and its answer came last
        self.assertIn('thinks before it answers', said)
        self.assertNotIn('start with LFM2.5', said)

    def test_one_that_was_measured_stands_before_every_slower_one(self):
        # the same day, a GTX 1080 Ti beside other programs: LFM2.5 measured at 41.3 still stood under Gemma-4 at 21.8, because Gemma is fetched more often
        self.cli('start', self.at, '--no-open', '--card', 'GTX 1080 Ti', '--memory', '32')
        order = lambda: re.findall(r'(?m)^\d+\. ([^,]+), [^:]+: (?:about )?([\d.]+) tok/s, (measured|worked)', self.cli('pick', '--memory', '32'))
        was = [r[0] for r in order()][:3]
        self.assertEqual(order()[0][2], 'worked')
        for v, pack in ((21.8, 'gemma-4-e4b-ud-q4-k-xl'), (141.3, 'gemma-4-26b-a4b-ud-q4-k-xl')):
            self.cli('add', str(v), 'tok/s', '--job', 'one chat', '--pack', pack, '--proof', 'my log')
        # the same evening the ninth stranger found three other lines after he had added a result: those named first keep their places, what to start with is said above them
        said = self.cli('pick', '--memory', '32')
        self.assertIn('start with Gemma-4-26B-A4B.', said)
        self.assertEqual([r[0] for r in order()][:3], was)
        self.assertRegex(said, r'Your results moved [^\n]*Gemma-4-26B-A4B from [\d.]+ to 141')
        first_ = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', read(os.path.join(self.at, 'hillclimb.html')), re.S).group(1))['first']['rows']
        self.assertEqual((len(first_), sorted(r['value'] for r in first_ if r.get('run'))), (3, [21.8, 141.0]), 'three lines on a phone, both of his among them')
        a = record.open_atlas(self.at)
        self.assertEqual([(r['name'], r['lead']) for r in first.shown(a)['rows'] if r.get('lead')], [('Gemma-4-26B-A4B', 1)], 'and the page points at the same one')

    def test_one_line_goes_from_nothing_to_a_number(self):
        # 2026-12-26: a stranger fetched, started and read by hand, and was left alone with "nothing is changed". The server here is a play of one: 20 tokens a second, then 10
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.d)
        os.makedirs('llama.cpp')
        with open('llama.cpp/llama-server', 'w') as f:
            f.write('#!%s\n' % sys.executable + '''import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
if '--help' in sys.argv: sys.exit(print('--moe-cache-fit'))
if '--list-devices' in sys.argv: sys.exit(print('Available devices:\\n  CUDA0: NVIDIA GeForce GTX 1080 Ti (11264 MiB, 4000 MiB free)'))
print('common_moe_cache_fit: nothing is changed', flush=True)
n = [0]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def out(self, x):
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(x).encode())
    def do_GET(self): self.out({})
    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        n[0] += 1
        assert len(asked['messages']) == 2 * n[0] - 1 and asked['thinking_budget_tokens'] == 0 and '<think>' not in str(asked)
        self.out({'choices': [{'message': {'content': '<think>\\n</think>It leans, ' + 'and is steered back, ' * 40 + 'so it stands.'}, 'finish_reason': 'stop'}], 'timings': {'predicted_n': 200, 'predicted_ms': 1e4 * n[0], 'predicted_per_second': 20 / n[0]}})
HTTPServer(('127.0.0.1', int(sys.argv[sys.argv.index('--port') + 1])), H).serve_forever()
''')
        os.chmod(f.name, 0o755)
        env = dict(os.environ, PYTHONPATH=os.path.dirname(HERE), HOME=self.d)
        cmd = lambda *a: subprocess.run([sys.executable, '-B', '-m', 'hillclimb', *a], stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env, timeout=120)
        said = cmd('start', '--card', 'GTX 1080 Ti', '--memory', '32').stdout
        r = cmd(*shlex.split(re.search(r'hillclimb (run .*)', said).group(1)))
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertIn('Nothing for you to do', r.stdout)
        self.assertIn('It wrote 13.3 tok/s. Said was about', r.stdout, '400 tokens in 30 seconds')
        self.assertIn('slower, 10 tok/s after 20', r.stdout)
        self.assertNotIn('think', r.stdout.split('Ready:')[1].split('Keep it')[0], '2026-12-29: a stranger waited five minutes and got no answer to read, for the model had thought until it was stopped')
        self.assertRegex(r.stdout, r'It leans, and is(?s:.*)so it stands\.\n   \[it began after')
        self.assertIn('You read about 4 words a second: it writes 2.8 times as fast', r.stdout)
        self.assertEqual(os.listdir('my-record/logs'), [x for x in os.listdir('my-record/logs') if x.endswith('.log')], 'nothing is left running')
        self.assertIn('13.3 tok/s', cmd(*shlex.split(re.search(r'hillclimb (add .*)', r.stdout).group(1))).stdout)
        self.assertIn('13.3 tok/s, measured by you', cmd('pick').stdout)
        n = re.search(r'hillclimb run (\S+)', said).group(1)
        os.rename('my-record', 'before')   # the line as the public page gives it, with nothing started here
        os.rename('before/atlas.json', 'before/was.json')
        r = cmd('run', n, '--card', 'GTX 1080 Ti', '--memory', '32')
        self.assertIn('Your record is new, in %s' % os.path.realpath('my-record'), r.stdout, r.stderr)
        self.assertIn('It wrote 13.3 tok/s', r.stdout)
        self.assertEqual(cmd(*shlex.split(re.search(r'hillclimb (add .*)', r.stdout).group(1))).returncode, 0)
        r = cmd('run', n, '--card', 'a card of nobody')
        self.assertIn('no card is called', r.stderr)

    def test_an_arc_card_takes_the_sycl_build_and_never_fails_for_it(self):
        # 2026-12-29: SYCL wrote 1.2 to 3.1 times what Vulkan did, and needs files most computers lack: what is missing is said in a line and Vulkan goes on
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.d)
        play = '''import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
if '--help' in sys.argv: sys.exit(print('--moe-cache-fit'))
if '--list-devices' in sys.argv: sys.exit(print('Available devices:\\n  %s0: Intel(R) Arc(TM) Pro B60 Graphics (24480 MiB, 24000 MiB free)'))
if os.path.exists('broken') and '%s' == 'SYCL': sys.exit('it breaks')
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def out(self, x):
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(x).encode())
    def do_GET(self): self.out({})
    def do_POST(self):
        self.rfile.read(int(self.headers['Content-Length']))
        slow = 1
        if '%s' == 'SYCL':
            H.n = getattr(H, 'n', 0) + 1
            if os.path.exists('grows'):
                n = int(open('grows').read()); first = H.n in (4, 5, 6)
                if first or n == 2:
                    slow = 8
                    with open(os.environ['SYCL_CACHE_DIR'] + '/k', 'a') as f: f.write('more')
            elif H.n == 5 and not os.path.exists(os.environ['SYCL_CACHE_DIR']):
                os.makedirs(os.environ['SYCL_CACHE_DIR']); slow = 2
                with open(os.environ['SYCL_CACHE_DIR'] + '/k', 'w') as f: f.write('kernel')
        self.out({'choices': [{'message': {'content': 'So.'}}], 'timings': {'predicted_n': 200, 'predicted_ms': slow * 2e5 / %d, 'predicted_per_second': %d}})
HTTPServer(('127.0.0.1', int(sys.argv[sys.argv.index('--port') + 1])), H).serve_forever()
'''
        for folder, name, v in (('llama.cpp', 'Vulkan', 40), ('llama.cpp-sycl/bin', 'SYCL', 80)):
            os.makedirs(folder)
            with open(folder + '/llama-server', 'w') as f:
                f.write('#!%s\n' % sys.executable + play % (name, name, name, v, v))
            os.chmod(f.name, 0o755)
        env = dict(os.environ, PYTHONPATH=os.path.dirname(HERE), HOME=self.d, LD_LIBRARY_PATH='', ONEAPI_ROOT=self.d)
        run = lambda *a: subprocess.run([sys.executable, '-B', '-m', 'hillclimb', 'run', 'qwen3-8b-q4-k-m', '--card', 'Arc Pro B60', '--memory', '64', *a], stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env, timeout=120)
        r = run()
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertRegex(r.stdout, r'needs Intel.s run-time, once: python3 -m pip install --prefix llama.cpp-sycl/intel .*Until then: Vulkan', 'one line, and on it goes')
        self.assertIn('It wrote 40 tok/s', r.stdout)
        os.makedirs('llama.cpp-sycl/intel/lib')
        for x in ('libsycl.so.9', 'libze_loader.so.1'):
            open('llama.cpp-sycl/intel/lib/' + x, 'w').close()
        r = run()
        self.assertLess(r.stdout.index('This first start with SYCL takes long'), r.stdout.index('Ready:'), 'said before it begins')
        self.assertIn('It wrote 80 tok/s', r.stdout, r.stderr)
        self.assertIn('so its speed does not count', r.stdout, 'a first start built kernels in the middle of its second answer and 58 was kept in place of 86')
        self.assertIn('--what "with SYCL"', r.stdout)
        self.assertNotIn('takes long', run().stdout, 'its kernels are kept')
        self.assertIn('It wrote 40 tok/s', run('--vulkan').stdout)
        for n in '12':   # kernels in three answers in a row, of the first question and then of both: the third was said not to count, and counted
            with open('grows', 'w') as f:
                f.write(n)
            r = run()
            self.assertIn('neither did that of the two before it', r.stdout, r.stderr)
            self.assertIn('It wrote 80 tok/s' if n == '1' else 'It wrote 40 tok/s', r.stdout, r.stderr)
            self.assertNotIn('It wrote 10', r.stdout)
        os.remove('grows')
        open('broken', 'w').close()
        r = run()
        self.assertIn('With SYCL it did not go', r.stdout)
        self.assertIn('It wrote 40 tok/s', r.stdout, r.stderr)
        self.assertEqual(r.returncode, 0)

    def test_a_llama_cpp_that_is_not_the_published_file_is_not_unpacked(self):
        from . import play
        good, name = io.BytesIO(), 'llama-b9-bin-ubuntu-sycl-fp16-x64.tar.gz'
        with tarfile.open(fileobj=good, mode='w:gz') as t:
            x = tarfile.TarInfo('llama-b9/llama-server')
            t.addfile(x, io.BytesIO(b''))
        for sha, ok in ((hashlib.sha256(good.getvalue()).hexdigest(), True), ('0' * 64, False), (None, False)):
            def get(url, path, sha=sha):
                with open(path, 'wb') as f:
                    f.write(json.dumps([{'assets': [{'browser_download_url': 'https://x/' + name, 'digest': sha and 'sha256:' + sha}]}]).encode() if url == first.LIST else good.getvalue())
            folder = os.path.join(self.d, str(sha))
            with mock.patch.object(play, 'get', get), mock.patch.object(first.platform, 'system', lambda: 'Linux'), mock.patch.object(first.platform, 'machine', lambda: 'x86_64'), mock.patch.object(play, 'say', lambda x: None):
                if ok:
                    play.bring({'maker': 'intel', 'gb': 32}, folder, True)
                else:
                    self.assertRaisesRegex(record.Refused, 'not the file its project published', play.bring, {'maker': 'intel', 'gb': 32}, folder, True)
            self.assertEqual(os.listdir(folder), ['llama-server'] if ok else [])

    def test_one_command_brings_the_right_llama_cpp(self):
        # the names of the files of release b13723; each command was run on 2026-12-26: Linux and Mac to the version it ends with, Windows in PowerShell 7 up to there
        names = ['cudart-llama-b9-bin-ubuntu-cuda-12.8-x64.tar.gz', 'cudart-llama-b9-bin-ubuntu-cuda-13.1-x64.tar.gz', 'cudart-llama-bin-win-cuda-12.4-x64.zip', 'llama-b9-bin-macos-arm64.tar.gz', 'llama-b9-bin-ubuntu-arm64.tar.gz',
                 'llama-b9-bin-ubuntu-cuda-12.8-x64.tar.gz', 'llama-b9-bin-ubuntu-cuda-13.1-x64.tar.gz', 'llama-b9-bin-ubuntu-vulkan-arm64.tar.gz', 'llama-b9-bin-ubuntu-vulkan-x64.tar.gz', 'llama-b9-bin-ubuntu-x64.tar.gz',
                 'llama-b9-bin-win-cpu-arm64.zip', 'llama-b9-bin-win-cpu-x64.zip', 'llama-b9-bin-win-cuda-12.4-x64.zip', 'llama-b9-bin-win-vulkan-x64.zip']
        def takes(maker, system, machine='x64'):
            says = first.fetch({'maker': maker, 'gb': 8} if maker else first.NONE, system, machine)
            asks, n = re.search(r"grep -o '([^']+)' \| head -(\d)|-match '([^']+)' \} \| select -First (\d)", says).group(1, 2, 3, 4)[0 if system != 'Windows' else 2:][:2]
            return [x for x in names if re.search(asks, 'https://x/' + x)][:int(n)]
        for want, *of in ((['cudart-llama-b9-bin-ubuntu-cuda-12.8-x64.tar.gz', 'llama-b9-bin-ubuntu-cuda-12.8-x64.tar.gz'], 'nvidia', 'Linux'), (['llama-b9-bin-ubuntu-vulkan-x64.tar.gz'], 'amd', 'Linux'),
                          (['llama-b9-bin-ubuntu-x64.tar.gz'], None, 'Linux'), (['llama-b9-bin-ubuntu-arm64.tar.gz'], None, 'Linux', 'aarch64'), (['llama-b9-bin-macos-arm64.tar.gz'], 'apple', 'Darwin', 'arm64'),
                          (['cudart-llama-bin-win-cuda-12.4-x64.zip', 'llama-b9-bin-win-cuda-12.4-x64.zip'], 'nvidia', 'Windows'), (['llama-b9-bin-win-vulkan-x64.zip'], 'intel', 'Windows'), (['llama-b9-bin-win-cpu-x64.zip'], None, 'Windows')):
            self.assertEqual(takes(*of), want, of)

    def test_a_run_is_held_against_the_forecast_that_was_shown(self):
        # 2026-12-26: 39 tok/s said for a card other programs had 7.6 GB of, 56.9 measured, answered "1.1 times what was worked out": for the card as if it were empty
        from . import __main__ as cli
        with mock.patch.object(cli, 'in_here', lambda: [{'name': 'GTX 1080 Ti', 'gb': 11, 'used': 7.6}]), mock.patch.object(cli, 'main_memory', lambda: 64):
            said = self.cli('start', self.at, '--no-open')
            self.assertNotIn(' --fit-target 256\n', said, 'the last GB is left to the others')
            v = float(re.search(r'Qwen4-35B-A3B, UD-IQ2_XXS: about ([\d.]+) tok/s', said).group(1))
            add = lambda n: float(re.search(r'It wrote ([\d.]+) times', self.cli('add', str(n), 'tok/s', '--job', 'one chat', '--pack', 'qwen4-35b-a3b-ud-iq2-xxs', '--proof', 'my log')).group(1))
            self.assertAlmostEqual(add(v), 1, 1)
            self.assertAlmostEqual(add(v * 1.3), 1.3, 1)

    def test_a_forecast_that_did_not_hold_is_counted_and_asked_for_its_cause(self):
        self.stranger()
        self.cli('record', 'cards', 'name=RTX 3090')
        for n, (low, high, got) in enumerate(((-2, 6, 12), (-1, 5, -9), (0, 6, 4), (-3, 7, 10), (0, 5, -8))):
            i = re.search(r'(l-\w+)', self.cli('record', 'levers', 'what=try %d' % n, 'goal=smarts', 'means=engine', 'state=open', 'cards=["%s"]' % record.open_atlas(self.at).rows['cards']['garage/one']['kind'], 'plain=Try %d' % n)).group(1)
            f = re.search(r'frozen: garage/(\S+)', self.cli('predict', i, '--value', '2', '--low', str(low), '--high', str(high), '--unit', 'points')).group(1)
            said = self.cli('score', f, '--measured', str(got), '--proof', 'my log')
            self.assertEqual('--missed' in said, not low <= got <= high)
            self.cli('score', f, '--missed', 'the test was too small', rc=0 if not low <= got <= high else 2)
        d = engine.forecasts(record.open_atlas(self.at))['lately']
        self.assertEqual((d['inside'], d['n'], [(g['name'], g['n'], {m['missed'] for m in g['missed']}) for g in d['by']]), (1, 5, [(engine.CHANGES, 5, {'the test was too small'})]))
        i = re.search(r'(l-\w+)', self.cli('record', 'levers', 'what=one more', 'goal=smarts', 'means=engine', 'state=open', 'plain=One more')).group(1)
        said = self.cli('predict', i, '--value', '2', '--low', '0', '--high', '4', '--unit', 'points', rc=2)
        self.assertIn('narrower than our results were', said)
        self.cli('predict', i, '--value', '2', '--low', re.search(r'--low (\S+)', said).group(1), '--high', re.search(r'--high (\S+),', said).group(1), '--unit', 'points')
        self.cli('page')
        self.assertEqual(json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', read(os.path.join(self.at, 'hillclimb.html')), re.S).group(1))['forecasts']['lately']['inside'], 1)

    @mock.patch('hillclimb.__main__.main_memory', lambda: 64)   # whatever the computer under the test has: on one with 16 GB the file does not fit
    def test_a_run_on_a_card_nobody_named_is_not_said_to_correct_anything(self):
        # the second of them: his run, 3.15 times what the processor's memory can hand over, was answered with "Set right by it", and nothing had changed
        self.cli('init', self.at)
        self.cli('record', 'cards', 'name=The computer', 'kind=none', 'gb=0', 'gb_s=0')
        said = self.cli('add', '40.06', 'tok/s', '--job', 'one chat', '--pack', 'qwen4-35b-a3b-ud-q4-k-m', '--proof', 'the metrics of my server')
        self.assertRegex(said, r'corrects no forecast: it is 3\.\d times what the memory of the processor can hand over .* ran on another card')
        said = self.cli(*shlex.split(re.search(r'hillclimb (record runs .*)', said).group(1).replace('THE CARD IT RAN ON', 'Arc B580')))
        self.assertIn('That corrects the forecast for the Arc B580', said)
        self.assertIn('40.1 tok/s, measured by you', self.cli('pick'))

    def newcomer(self, *card):
        """from the folder of the program, with nobody at the keyboard, only by lines the tool itself printed; a word in capitals is what a person fills in"""
        shutil.copytree(HERE, os.path.join(self.d, 'new', 'hillclimb'), ignore=shutil.ignore_patterns('__pycache__', 'my-record'))
        there, bin_ = os.path.join(self.d, 'new'), os.path.join(self.d, 'bin')
        os.makedirs(bin_)
        with open(os.path.join(bin_, agents.program('Claude Code')), 'w') as f:
            f.write('#!/bin/sh\n')
        os.chmod(f.name, 0o755)
        env = {'PATH': bin_ + os.pathsep + '/usr/bin:/bin', 'HOME': self.d}

        def run(line, rc=0):
            words = shlex.split(line)
            self.assertEqual(words[:3], ['python3', '-m', 'hillclimb'])
            r = subprocess.run([sys.executable, '-B', *words[1:]], cwd=there, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, env=env)
            self.assertEqual(r.returncode, rc, line + '\n' + r.stdout + r.stderr)
            self.assertNotRegex(r.stdout + r.stderr, r'(?m)^ *hillclimb [a-z]+ ', 'a line to give begins with python3')
            return r.stdout + r.stderr

        def line(said, cmd, **fill):
            got = re.findall(r'python3 -m hillclimb %s.*' % cmd, said)
            self.assertTrue(got, '%s is not named in: %s' % (cmd, said))
            for k, v in fill.items():
                self.assertIn(k, got[0])
                got[0] = got[0].replace(k, v)
            return re.sub(r'\s{2,}\(.*$', '', got[0])
        said = run(line(run('python3 -m hillclimb start --card "%s"' % card[0], 2), 'start')) if len(card) == 1 else run('python3 -m hillclimb start --card "%s" --memory %s' % card)
        html = lambda: read(os.path.join(there, 'my-record', 'hillclimb.html'))
        self.assertEqual(len(set(re.findall(r' -m hillclimb run \S+', said))), 3)
        skills = run(line(said, 'skills'))
        self.assertIn('written: ' + os.path.join(self.d, '.' + agents.program('Claude Code'), 'skills', 'hillclimb'), skills)
        self.assertNotIn('written', run('python3 -m hillclimb skills'), 'what is there stays')
        run(line(said, 'add', NUMBER='78.4'))
        self.assertNotIn(' skills', run('python3 -m hillclimb next'), 'its agent has them now')
        said = run(line(run('python3 -m hillclimb next'), 'record changes'))
        self.assertIn('Let it guess a few words ahead', html(), 'the page is new after each line')
        said = run(line(said, 'predict'))
        said = run(line(said, 'close', NUMBER='91.2'))
        self.assertIn('measured 1.163', said, 'the forecast has its result')
        self.assertIn('too few', run('python3 -m hillclimb forecasts'))
        a = record.open_atlas(os.path.join(there, 'my-record'))
        self.assertEqual([len(engine.last(a)), next(iter(a.rows['levers'].values()))['gain']['x']], [1, 1.16])
        self.assertEqual(page.check(a, a.root), [])
        self.assertIn('91.2', run('python3 -m hillclimb pick') + run('python3 -m hillclimb best'))
        run('python3 -m hillclimb fits --model Qwen4-35B-A3B')
        self.assertIn('measured by you', run('python3 -m hillclimb fits --card "%s"' % next(iter(a.rows['cards'].values()))['name']))
        self.assertIn('another-computer', run('python3 -m hillclimb start --card "RTX 5090"'), 'a card it does not take is not passed over in silence')
        if shutil.which('node'):
            last = self.whole(html()).split('id="last"')[1]
            self.assertIn('Let it guess a few words ahead', last)
            self.assertIn('1.16×', last.split('id="closed"')[0], 'the reward for the round')
            self.assertNotIn('fits this choice', last)
        return a

    def test_a_newcomer_with_a_pc_goes_round_by_the_printed_lines(self):
        # 2026-12-25, the first stranger: the page of a closed try was empty, add stopped to ask for watts, close did not score
        self.assertEqual(self.newcomer('RTX 3060').rows['cards']['my-record/rtx-3060-12-gb']['gb'], 12)

    def test_a_newcomer_with_a_mac_goes_round_by_the_printed_lines(self):
        self.assertEqual(next(iter(self.newcomer('M3 Max', '64').rows['cards'].values()))['shared'], 64)

    def test_a_card_named_after_the_start_counts_like_any_other(self):
        # 2026-12-25, the second stranger: a card written down by its name had no size, so its runs corrected nothing and "fits" said 1110 tok/s
        self.cli('init', self.at)
        self.cli('record', 'cards', 'name=The computer', 'kind=none', 'gb=0', 'gb_s=0')
        self.assertIn('which one', self.cli('record', 'cards', 'name=RTX 3060', rc=2))
        self.assertIn('12 GB read at 504 GB/s', self.cli('record', 'cards', 'name=RTX 4070'))
        with open(os.path.join(self.at, 'cards.jsonl')) as f:
            rows = [json.loads(x) for x in f]
        with open(os.path.join(self.at, 'cards.jsonl'), 'w') as f:   # as the books of that day have it
            f.writelines(json.dumps({k: v for k, v in r.items() if k not in ('gb', 'gb_s', 'maker') or r['kind'] == 'none'}) + '\n' for r in rows)
        was = self.cli('pick')
        self.assertIn('RTX 4070, 12 GB', was)
        pack = re.search(r'--file (\S+)', was).group(1)
        add = lambda v, card: self.cli('add', v, 'tok/s', '--job', 'one chat', '--card', card, '--pack', pack, '--proof', 'my log')
        for v, card in (('60', 'RTX 4070'), ('62', 'rtx-4070'), ('64', '4070')):
            add(v, card)
        self.assertIn('64 tok/s, measured by you', self.cli('pick'))
        self.assertIn('beside 32 GB', self.cli('fits', '--card', 'rtx-4070', '--memory', '32'))
        self.assertIn('beside 32 GB', self.cli('fits', '--card', 'RTX 4070', '--model', 'Qwen4-35B-A3B'), 'the memory once named is kept')
        self.cli('record', 'changes', 'what=Bigger batches', 'goal=speed', 'means=engine')   # the page says change and file, the files lever and pack: both are taken
        for card in ('RTX 4070', 'rtx-4070', '4070'):
            self.assertIn('Bigger batches', self.cli('next', '--card', card))
        i = next(iter(record.open_atlas(self.at).rows['levers'])).split('/')[1]
        self.cli('predict', i, '--value', '1.2', '--low', '1.1', '--high', '1.3', '--unit', 'x')
        self.assertIn('inside', self.cli('close', i, '--verdict', 'kept', '--why', 'w', '--proof', 'p', '--job', 'one chat', '--before', '64', '--after', '75', '--unit', 'tok/s', '--card', 'RTX 4070'))
        self.assertIn('1 of 1', self.cli('last', '--card', '4070'))
        add('9000', 'RTX 4070')
        a = record.open_atlas(self.at)
        for p in first.pick(a, first.mine(a), {'gb': 32, 'gb_s': 40}, 99):
            self.assertTrue(p['run'] or p['value'] <= 1 / p['z']['t'], 'a number no memory can hand over makes no other')
        self.assertIn('written', self.cli('record', 'files', 'id=garage/four', 'model=Qwen4-35B-A3B', 'name=4 bits', 'gb=13.4'))
        ran = re.search(r'garage/r-\w+', self.cli('record', 'runs', 'job=other', 'value=41', 'unit=tok/s', 'card=RTX 4070', 'file=garage/four', 'proof=my log')).group(0)
        self.assertEqual(record.open_atlas(self.at).rows['runs'][ran]['pack'], 'garage/four')

    def test_a_result_goes_only_to_the_forecast_of_its_whole_condition(self):
        # 2026-12-25: "no layer on the card" got the 30.4 of the arm with an expert cache
        self.stranger()
        say = lambda what, *more: self.cli('predict', 'l-1', '--what', what, '--value', '30', '--low', '20', '--high', '40', '--unit', 'tok/s', *more)
        say('no layer on the card', '--agents', '1')
        say('an expert cache on the card', '--job', 'one chat', '--agents', '1')
        end = ('--verdict', 'kept', '--why', 'faster', '--proof', 'my log', '--job', 'one chat', '--before', '14', '--after', '30.4', '--unit', 'tok/s')
        said = self.cli('close', 'l-1', *end)
        self.assertEqual([f.get('measured') for f in record.open_atlas(self.at).rows['forecasts'].values()], [None, None])
        self.assertIn('no layer on the card', said, 'it asks which one was measured')
        first = [f['id'] for f in record.open_atlas(self.at).rows['forecasts'].values()][0]
        self.cli('score', first, '--measured', '14', '--proof', 'my log')
        self.cli('close', 'l-1', *end)
        self.assertEqual([f.get('measured') for f in record.open_atlas(self.at).rows['forecasts'].values()], [14, None], 'the last one waiting is not the one measured')

    def test_a_file_is_named_so_that_the_planner_finds_it(self):
        self.stranger()
        run = lambda *a, rc=0: self.cli('record', 'runs', 'card=garage/one', 'job=one chat', 'value=60', 'unit=tok/s', 'proof=my log', *a, rc=rc)
        self.assertIn('pack', run('pack=large', rc=2), 'no file is recorded')
        self.cli('record', 'models', 'name=My model')
        self.cli('record', 'packs', 'id=garage/large', 'model=garage/m-my-model', 'name=large', 'gb=20')
        run('pack=large', 'agents=1')
        self.assertEqual(list(record.open_atlas(self.at).rows['runs'].values())[-1]['pack'], 'garage/large')
        a = record.open_atlas(self.at)
        with self.assertRaises(record.Refused):
            a.append('runs', dict(list(a.rows['runs'].values())[-1], id='garage/r-x', pack='large'))

    def test_a_run_that_heat_ended_is_no_speed_to_plan_with(self):
        self.cli('init', self.at)
        self.cli('record', 'cards', 'name=One', 'gb=24', 'gb_s=1000')
        self.cli('record', 'models', 'name=My model')
        self.cli('record', 'packs', 'id=garage/large', 'model=garage/m-my-model', 'name=large', 'gb=20')
        for v, more in ((50, ()), (90, ('ended=heat',))):
            self.cli('record', 'runs', 'card=One', 'job=one chat', 'agents=1', 'value=%d' % v, 'unit=tok/s', 'proof=my log', 'pack=garage/large', *more)
        self.assertEqual([q['run']['value'] for q in fits.points(record.open_atlas(self.at))], [50])

    def test_a_card_holds_what_it_held_and_a_short_load_or_a_pause_does_not_lead(self):
        self.stranger()
        run = lambda v, *more: self.cli('record', 'runs', 'card=garage/one', 'job=one chat', 'agents=1', 'value=%d' % v, 'unit=tok/s', 'proof=my log', *more)
        run(70, 'watts=45', 'held_minutes=25', 'ended=time')
        run(200, 'watts=100', 'held_minutes=0.3', 'ended=time')
        run(90, 'watts=50', 'held_minutes=25', 'ended=time', 'paused=0.12')
        a = record.open_atlas(self.at)
        self.assertEqual(engine.best(a)[0]['heads'][0]['value'], 70)
        self.assertEqual(engine.holds(a, 'garage/one')['watts'], 45)
        self.assertEqual(engine.but(a, next(r for r in a.rows['runs'].values() if r['value'] == 90))[1], 'paused 12 % of the time to cool')

    def test_a_power_limit_is_never_guessed(self):
        self.stranger()
        add = lambda *a, rc=0: self.cli('add', *a, '--job', 'one chat', '--proof', 'my log', rc=rc)
        self.assertNotIn('ower', add('40'), 'and nobody is asked for it')
        rows = lambda: list(record.open_atlas(self.at).rows['runs'].values())
        self.assertFalse({'watts', 'drawn', 'held_minutes', 'ended', 'degrees'} & set(rows()[-1]), 'what nobody said is not in the record')
        add('50', '--watts', '65', '--drawn', '59', '--held', '4.9', '--ended', 'heat 100')
        self.assertEqual({k: rows()[-1][k] for k in ('watts', 'drawn', 'held_minutes', 'ended', 'degrees')}, {'watts': 65, 'drawn': 59, 'held_minutes': 4.9, 'ended': 'heat', 'degrees': 100})
        self.assertEqual(engine.power(record.open_atlas(self.at), {'id': rows()[-1]['card']}), [], 'one limit is no curve')
        add('45', '--watts', '50')
        self.assertEqual([r['watts'] for r in engine.power(record.open_atlas(self.at), {'id': rows()[-1]['card']})], [50, 65])
        said = self.cli('held')
        self.assertIn('held 4.9 min, stopped by heat, 100 C at the hottest', said)
        self.assertIn('how long: not known', said)
        self.assertEqual([r['value'] for r in engine.leading(record.open_atlas(self.at), rows()[-2:])], [45], 'heat ended the 50: it was not held, so it does not lead')
        add('45', '--ended', 'tired', rc=2)

    def test_how_often_it_is_asked_is_counted_at_home_and_told_to_nobody(self):
        self.stranger()
        path, at = os.path.join(self.at, 'atlas.json'), os.path.join(self.d, 'asked.json')
        self.cli('next')
        self.assertFalse(os.path.exists(at), 'a record that names no file for it counts nothing')
        with open(path, encoding='utf-8') as f:
            meta = dict(json.load(f), asked=at)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(meta, f)
        self.cli('next')
        self.assertFalse(os.path.exists(at), 'nor does a copy that is no checkout')
        os.mkdir(os.path.join(self.at, '.git'))
        for line in (('next', '--goal', 'throughput'), ('like', 'batches'), ('check',)):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                main(['--atlas', self.at, *line])
        self.assertEqual(list(json.loads(read(at))['days'].values()), [2], 'two questions; a check asks nothing')
        self.cli('export', os.path.join(self.d, 'out'))
        self.assertNotIn('asked', read(os.path.join(self.d, 'out', 'atlas.json')))
        self.assertIn('The goals: speed', self.cli('next', '--goal', 'nonsense', rc=2))

    def test_what_somebody_holds_for_this_week_stands_first(self):
        self.stranger()
        self.cli('record', 'levers', 'id=garage/l-2', 'what=other', 'goal=speed', 'means=other', 'state=open', 'plain=Other')
        day = lambda n: (datetime.date.fromisoformat(record.today()) + datetime.timedelta(n)).isoformat()
        first = lambda today: engine.next_(record.open_atlas(self.at), today)['rows'][0]['id']
        last = engine.next_(record.open_atlas(self.at), record.today())['rows'][-1]['id']
        for more in (('--who', 'Ann'), ('--who', 'Ann', '--by', day(8)), ('--who', 'Ann', '--by', day(-1))):
            self.cli('act', last, 'Do it', *more, rc=2)
        self.cli('act', last, 'Do it', '--who', 'Ann', '--by', day(2))
        self.assertEqual(first(record.today()), last)
        self.assertNotEqual(first(day(3)), last, 'a day that has passed holds nothing')
        self.cli('export', os.path.join(self.d, 'out'))
        self.assertNotIn('Ann', read(os.path.join(self.d, 'out', 'levers.jsonl')), 'a name stays home')

    def test_next_asks_the_card_itself_first(self):
        # 2026-12-29: asked before the engine that doubled a card, next said nothing was tried there and named what had paid on other cards. The card stood at a fifth of its memory's speed, the
        # parts of its step had been read, an engine of others for its chip was known, and our own kernels were filed under another goal
        self.cli('init', self.at)
        add = lambda noun, *a: self.cli('record', noun, *a)
        add('models', 'id=garage/m', 'name=Mix')
        add('packs', 'id=garage/p', 'model=garage/m', 'name=2 bit', 'gb=12', 'always=2', 'picked=10', 'share=0.1')
        for k in ('old', 'new'):
            add('cards', 'id=garage/' + k, 'name=Card ' + k, 'kind=' + k, 'family=vee', 'gb=16', 'gb_s=600')
        run = lambda *a: add('runs', 'card=garage/old', 'pack=garage/p', 'gb=12', 'proof=my log', *a)
        run('job=Writing', 'agents=1', 'value=50', 'unit=tok/s')
        run('job=Writing', 'agents=1', 'value=150', 'unit=tok/s', 'drafts=1')
        run('job=A step', 'value=20', 'unit=ms', 'parts=[{"what": "weights", "value": 8, "floor": 7}, {"what": "small sums", "value": 6, "floor": 0, "times": 700}, {"what": "the rest", "value": 6}]')
        self.assertIn('parts:', self.cli('record', 'runs', 'card=garage/old', 'job=x', 'value=1', 'unit=ms', 'proof=y', 'parts=[{"what": "a", "value": "3"}]', rc=2))
        add('leads', 'what=vee-engine', 'kind=engine', 'url=https://example.org/vee', 'cards=["old"]')
        add('levers', 'what=our own sums', 'plain=Our own sums joined', 'goal=reach', 'means=%s' % engine.coded(record.open_atlas(self.at)), 'state=kept', 'cards=["new"]', 'proof=my log')
        for i in range(4):
            add('levers', 'what=other %d' % i, 'plain=Other %d' % i, 'goal=speed', 'means=other', 'state=open', 'cards=["new"]')
        a = record.open_atlas(self.at)
        got = engine.room(a, 'old')
        self.assertEqual([(x['agents'], x['run']['value'], round(x['top'])) for x in got], [(1, 50, 200)], 'words guessed ahead are no share of what the memory carries')
        said = self.cli('next', '--card', 'new', '--goal', 'speed')
        self.assertIn('takes the same kernels', said)
        self.assertLess(said.index('small sums 6, floor 0: 6 over it, 700 launches'), said.index('weights 8, floor 7: 1 over it'), 'by what lies over the floor')
        self.assertIn('the rest 6, floor not known', said, 'a floor nobody knows is not 0')
        self.assertIn('vee-engine', said.split('STILL OPEN')[0])
        brief = self.cli('next', '--card', 'new', '--brief')
        for known in ('small sums 6, floor 0', 'vee-engine', 'tried there', 'Our own sums', 'Name three trials'):
            self.assertIn(known, brief)
        self.assertLessEqual(len(brief.split()), 1500)
        self.assertNotIn('IDEA', said)
        self.assertIn('25 % of 200', self.cli('next', '--card', 'old'))

    def test_a_newcomer_writes_only_what_the_program_says_next(self):
        told = lambda text: shlex.split([x for x in text.splitlines() if x.startswith('  python3 -m hillclimb ')][0])[3:]
        # 2026-12-25: a sales page had to be a card, a try on a text fitted no word, "week 50" was no day
        page_ = os.path.join(self.d, 'page')
        said = self.cli('init', page_, '--name', 'Our sales page')
        self.assertNotIn(' card', said)
        for step in ('add', 'record', 'predict', 'close'):
            words = told(said)
            self.assertEqual(words[0], step)
            said = self.cli(*['4' if w == 'NUMBER' else w for w in words], atlas=page_)
            self.assertNotIn(' card', said)
        a = record.open_atlas(page_)
        self.assertEqual((a.name, [r['cards'] for r in a.rows['levers'].values()], list(a.means), list(a.goals)), ('our-sales-page', [['our-sales-page']], ['text'], ['signups']))
        self.assertEqual([r.get('span') for r in a.rows['runs'].values()], ['week 50', None])
        self.assertIn('week 50', self.cli('best', atlas=page_) + self.cli('add', '3', '% sign up', '--job', 'x', '--proof', 'y', '--when', 'week 50', atlas=page_))
        self.cli('init', self.at, '--name', 'My Garage')
        self.cli('record', 'cards', 'name=My card')
        self.cli('record', 'runs', 'card=My card', 'job=one chat', 'value=50', 'unit=tok/s', 'proof=y')
        for bad, why in ((('levers', 'what=x', 'goal=tokens', 'means=engine'), 'speed'), (('runs', 'card=other', 'job=one chat', 'value=1', 'unit=x', 'proof=y'), 'record cards name="other"')):
            self.assertIn(why, self.cli('record', *bad, rc=2), 'a word nobody can compare is refused with the list')

    def test_what_a_change_was_measured_against_is_a_dot_not_a_best(self):
        self.stranger()
        self.cli('record', 'runs', 'card=garage/one', 'job=one chat', 'when=2026-12-11', 'agents=8', 'before=70', 'value=90', 'unit=tok/s', 'proof=my log')
        a = record.open_atlas(self.at)
        b = engine.best(a)[0]
        c = engine.climb(a, b, '2030-01-01')
        self.assertEqual([r['value'] for r in c['dots'] if r.get('was')], [70])
        self.assertNotIn(70, [r['value'] for r in b['runs'] + b['heads']])

    def test_a_page_over_a_limit_is_named_and_one_nobody_can_look_at_says_so(self):
        self.stranger()
        self.cli('page')
        got, old = {'words': 151, 'screens': 1.5, 'picture': 'x'}, look.look
        try:
            look.look = lambda folder: got
            said = self.cli('check', rc=1)
            self.assertIn('limit of words on a phone: 151, limit 150', said)
            self.assertNotIn('limit of screens', said)
            got = {'words': 9, 'screens': 0.2, 'picture': 'x', 'broke': 'TypeError: x is not a function'}   # a page that draws nothing keeps every limit
            self.assertIn('breaks in the browser: TypeError', self.cli('check', rc=1))
            look.look = lambda folder: {'why': 'no node here'}
            self.assertIn('not looked at, no node', self.cli('check'))
        finally:
            look.look = old

    def test_who_is_told_of_a_climb_and_in_what_words_stays_until_said_anew(self):
        self.stranger()
        for n in ('told', 'plain'):
            self.cli('climb', n, '--says', 'Hours a change', '--unit', 'hours', '--better', 'less', '--goal', '1')
        self.cli('climb', 'told', '--tell', 'owner', '--say-goal', 'It takes an hour now', '--say-lost', 'It takes longer again')
        self.cli('climb', 'told', '--says', 'Hours a change')   # a program says what a climb is at every tick
        self.cli('add', 'told', '2'), self.cli('add', 'plain', '2')
        with open(os.path.join(self.at, 'climbs', 'climbs.json'), encoding='utf-8') as f:
            got = {e['id']: e for e in json.load(f)}
        self.assertEqual((got['told']['tell'], got['told']['say']), ('owner', {'goal': 'It takes an hour now', 'lost': 'It takes longer again'}))
        self.assertFalse({'tell', 'say'} & set(got['plain']), 'a climb without them is as it was')

    def test_a_climb_of_any_number_is_worked_out_and_never_leaves_the_house(self):
        self.stranger()
        self.assertIn('no climb is named bad', self.cli('add', 'bad', '3', rc=2))
        self.cli('climb', 'bad', '--says', 'Secret bad changes', '--unit', 'of 100', '--better', 'less', '--goal', '5:half', '--goal', '8:nine of ten', '--days', '2', '--stale', '2', '--who', 'me')
        self.assertEqual(json.loads(self.cli('climbs', '--json'))[0]['state'], 'no number')
        self.assertIn('2 numbers', self.cli('add', 'bad', '3', rc=2))
        noon = datetime.datetime.now().replace(hour=12, minute=0, second=0, microsecond=0).astimezone()
        at = lambda days: (noon - datetime.timedelta(days=days)).isoformat()
        self.cli('add', 'bad', '4', '7', '--at', at(2), '--did', 'they ask first')   # written before an older one: order is by time
        self.cli('add', 'bad', '15', '30', '--at', at(3))
        self.cli('add', 'bad', '3', '20', '--at', at(1.2))   # the best first number, beside a bad second one
        self.cli('add', 'bad', '4', '9', '--at', at(1))
        got = lambda: json.loads(self.cli('climbs', '--json'))[0]
        e = got()
        self.assertEqual((e['start']['value'], e['now']['value'], e['days_met'], e['state']), (15, 4, 0, 'climbing'), 'yesterday nine of ten were over their goal')
        self.cli('add', 'bad', '4', '8', '--at', at(1))   # the same moment again: corrected, and both lines stay in the file
        e = got()
        self.assertEqual((e['days_met'], e['state'], e['last']['before'], e['last']['after'], [g['best']['value'] for g in e['goals']]), (2, 'goal', 15, 4, [4, 7]), 'the best is one moment, the one that met most goals')
        self.assertIn('NO NEW NUMBER', self.cli('climbs'))
        self.cli('add', 'bad', '1', '1', '--at', at(1)), self.cli('add', 'bad', 'none', '--at', at(1))
        self.assertEqual(got()['now']['value'], 3, 'a number taken back is gone')
        self.cli('act', 'bad', 'Read the table', '--who', 'me')
        with mock.patch.dict(os.environ, HILLCLIMB_CLIMBS=os.path.join(self.at, 'climbs')):   # a timer has no record at hand
            self.cli('act', 'bad', 'Read the table', '--who', 'me', atlas=self.d)
        self.assertEqual(got()['next']['plain'], 'Read the table')
        with open(os.path.join(self.at, 'climbs', 'climbs.json'), encoding='utf-8') as f:
            self.assertEqual(json.load(f), [got()], 'what a page reads is what the program says')
        with open(os.path.join(self.at, 'atlas.json'), encoding='utf-8') as f:
            meta = json.load(f)
        os.rename(os.path.join(self.at, 'climbs'), os.path.join(self.d, 'secret-place'))
        with open(os.path.join(self.at, 'atlas.json'), 'w', encoding='utf-8') as f:
            json.dump(dict(meta, climbs='../secret-place'), f)
        self.assertEqual(got()['id'], 'bad')
        self.cli('page'), self.cli('export', os.path.join(self.d, 'out'))
        other = self.stranger('attic', 900)
        self.cli('merge', self.at, atlas=other)
        for top in (os.path.join(self.d, 'out'), other, self.at):
            for folder, _, files in os.walk(top):
                for name in files:
                    if (top, name) != (self.at, 'atlas.json'):
                        with open(os.path.join(folder, name), 'rb') as f:
                            text = f.read().lower()
                        self.assertFalse(b'secret' in text or b'they ask first' in text, '%s carries a climb' % name)

    def test_two_atlases_stand_side_by_side(self):
        self.stranger()
        other = self.stranger('attic', 900)
        out = os.path.join(self.d, 'out')
        self.cli('export', out, atlas=other)
        self.cli('merge', out)
        self.cli('merge', out)   # again: the copy is replaced, nothing doubles
        a = record.open_atlas(self.at)
        self.assertEqual({r['id'].split('/')[0] for r in a.rows['runs'].values()}, {'garage', 'attic'})
        ours = next(b for b in engine.best(a) if b['card']['id'] == 'garage/one')
        self.assertEqual(max(r['value'] for r in ours['runs']), 60, 'their speed is not our best')
        self.assertEqual([r['id'] for r in engine.next_(a, record.today())['rows']], ['garage/l-1'], 'their open work is not ours')
        self.assertEqual(engine.best(a)[0]['card']['id'], 'garage/one', 'our card stands first')
        with open(os.path.join(out, 'levers.jsonl'), 'a') as f:
            f.write(json.dumps({'id': 'garage/l-1', 'when': '2026-01-01', 'what': 'x', 'goal': 'speed', 'means': 'engine', 'state': 'kept'}) + '\n')
        self.assertIn('must begin with attic/', self.cli('merge', out, rc=2))
        with open(os.path.join(out, 'atlas.json'), 'w') as f:
            json.dump({'name': 'attic', 'schema': 1, 'reader': 'x.py'}, f)
        self.assertIn('export', self.cli('merge', out, rc=2))

    def test_a_proof_is_a_page_not_a_script(self):
        self.stranger()
        self.assertIn('proof', self.cli('record', 'levers', 'what=x', 'goal=speed', 'means=engine', 'state=open', 'proof=[{"text": "a", "href": "javascript:alert(1)"}]', rc=2))

    def test_a_number_that_cannot_be_held_does_not_lead(self):
        self.stranger()
        self.cli('record', 'runs', 'card=garage/one', 'job=one chat', 'agents=8', 'value=500', 'unit=tok/s', 'limit=two minutes', 'proof=my log')
        self.assertEqual(engine.best(record.open_atlas(self.at))[0]['heads'][0]['value'], 60)

    def test_what_fits_is_measured_or_says_how_it_was_worked_out(self):
        self.cli('init', self.at)
        said = self.cli('fits', '--card', '20x1000', '--file', '10')
        v, low, high = map(float, re.search(r'about ([\d.]+) tok/s, likely between ([\d.]+) and ([\d.]+)', said).groups())
        self.assertTrue(low < v < high <= 100, 'worked out from its size, never more than the memory hands over')
        self.assertIn('Nothing like it is measured', self.cli('fits', '--card', '20x1000', '--file', '24', '--memory', '64'), 'how a part beside the card goes is known only for files of the list')
        public = {'RTX 4060': (35, 45, 52), 'Apple M4 24 GB': (21,)}   # Llama 3.1 8B Q4_K_M, 4.92 GB, as people posted it by 2026-12-26: a stranger looks this up first
        for card, seen in public.items():
            low, high = map(float, re.search(r'likely between ([\d.]+) and ([\d.]+)', self.cli('fits', '--card', card, '--file', '4.92', '--memory', '24')).groups())
            self.assertTrue(all(low <= v <= high for v in seen), (card, low, high))
        self.assertIn('No file of this model fits', self.cli('fits', '--card', '20x1000', '--file', '90', '--memory', '32'))
        self.cli('record', 'cards', 'name=One', 'gb=20', 'gb_s=1000')
        self.cli('record', 'cards', 'name=Two', 'gb=20', 'gb_s=500')
        self.cli('record', 'models', 'name=My model')
        for name, gb in (('small', 5), ('large', 10)):
            self.cli('record', 'packs', 'id=garage/' + name, 'model=garage/m-my-model', 'name=' + name, 'gb=%d' % gb)
        self.cli('record', 'runs', 'card=One', 'job=one chat', 'agents=1', 'value=60', 'unit=tok/s', 'pack=garage/large', 'proof=my log')
        self.cli('record', 'runs', 'card=One', 'job=one chat', 'agents=4', 'value=150', 'unit=tok/s', 'pack=garage/large', 'proof=my log')
        a = record.open_atlas(self.at)
        ask = lambda kind: {f['pack']['id'].split('/')[1]: f for f in fits.answers(a, 'garage/m-my-model', next(c for c in fits.cards(a) if c['kind'] == kind), fits.memories(a)[0])['answers']}
        one, two = ask('one'), ask('two')
        self.assertEqual((one['large']['how'], one['large']['value'], one['large']['crowd']['value']), ('measured', 60, 150))
        self.assertEqual((one['small']['how'], round(one['small']['value'])), ('file', 120), 'half the bytes for a word: twice the words')
        self.assertEqual((two['large']['how'], round(two['large']['value']), two['large']['crowd']), ('place', 30, None), 'half the memory speed: half the words, and nobody measured several')
        self.assertIn('too few to say', fits.trust(a, 'place'))
        self.cli('record', 'leads', 'what=New-8B', 'url=https://example.org/new', 'like=garage/m-my-model')
        a = record.open_atlas(self.at)
        self.assertEqual([(x['name'], x['pack'], x['value']) for x in fits.leads(a, next(c for c in fits.cards(a) if c['kind'] == 'one'))], [('New-8B', 'large', 60)], 'measured with the file of the model it is like')
        self.assertEqual(fits.leads(a, next(c for c in fits.cards(a) if c['kind'] == 'two')), [], 'nothing measured there: no number')
        a.floor = {'value': 50, 'unit': 'tok/s'}
        self.assertEqual([ask('one')['large'][k] and ask('one')['large'][k]['value'] for k in ('crowd', 'thin')], [None, 150], 'four chats at 37 each, under the 50 one needs: it carries no several')

    def test_what_so_many_chats_get_is_read_off_the_runs_around_them(self):
        self.cli('init', self.at)
        self.cli('record', 'cards', 'name=One', 'gb=20', 'gb_s=1000')
        self.cli('record', 'cards', 'name=Two', 'gb=20', 'gb_s=500')
        self.cli('record', 'models', 'name=Qwen3-8B', 'id=garage/m-small')
        self.cli('record', 'packs', 'id=garage/eight', 'model=garage/m-small', 'name=eight', 'gb=8')
        for n, v in ((1, 60), (4, 150)):
            self.cli('record', 'runs', 'card=One', 'job=one chat', 'agents=%d' % n, 'value=%d' % v, 'unit=tok/s', 'pack=garage/eight', 'proof=my log')
        fit = lambda *more, card='One': self.cli('fits', '--card', card, '--model', 'Qwen3-8B', '--memory', '64', *more)
        self.assertIn('2 at once: about 100 tok/s, 50 each', fit('--agents', '2'))
        self.assertIn('4 at once: measured, 150 tok/s, 37.5 each', fit('--agents', '4'))
        self.assertIn('8 at once: not measured here, and outside of what was', fit('--agents', '8'))
        self.assertNotIn('Measured.', fit('--agents', '4', '--context', '100000'), 'chats that long push the file off the card: what was measured there lay whole on it')
        self.assertIn('One and Two', fit(card='Two, One'), 'what is read most lies on the faster one')
        meta = json.load(open(os.path.join(self.at, 'atlas.json'), encoding='utf-8'))
        with open(os.path.join(self.at, 'atlas.json'), 'w', encoding='utf-8') as f:
            json.dump(dict(meta, tools=[{'at': 'fits', 'does': 'Our own sum', 'line': './sum.sh'}]), f)
        self.assertIn('Our own sum: ./sum.sh', fit())
        self.cli('export', os.path.join(self.d, 'out'))
        self.assertNotIn('sum.sh', open(os.path.join(self.d, 'out', 'atlas.json'), encoding='utf-8').read(), 'a tool of this house stays here')

    def test_which_card_and_which_model_and_which_way(self):
        self.cli('init', self.at)
        self.cli('record', 'cards', 'name=One', 'gb=20', 'gb_s=1000', 'usd=300')
        self.cli('record', 'cards', 'name=Two', 'gb=20', 'gb_s=500', 'usd=90')
        self.cli('record', 'models', 'name=My model')
        for name, gb in (('small', 5), ('large', 10)):
            self.cli('record', 'packs', 'id=garage/' + name, 'model=garage/m-my-model', 'name=' + name, 'gb=%d' % gb)
        self.cli('record', 'runs', 'card=One', 'job=one chat', 'agents=1', 'value=60', 'unit=tok/s', 'pack=garage/large', 'proof=my log')
        a = record.open_atlas(self.at)
        rows = {x['card']['kind']: x for x in fits.across(a, 'garage/m-my-model', fits.memories(a)[0])}
        self.assertEqual((rows['one']['f']['value'], rows['one']['each']), (60, 5), 'the measured file stands for a card, not a faster one nobody ran')
        self.assertEqual((round(rows['two']['f']['value']), round(rows['two']['each'], 2)), (60, 1.5), 'nothing measured: the fastest worked out')
        g = fits.grid(a, 'garage/m-my-model')
        i = [c['kind'] for c in fits.cards(a)].index('one')
        self.assertEqual(g['answers'][g['g'][i][0][0][2]]['value'], 60, 'the page shows the same one')
        self.assertIn('$300, $5 for a token a second', self.cli('fits', '--model', 'My model'))
        for what, v in (('Fast', 90), ('Slow', 4), ('Middle', 30)):
            self.cli('record', 'leads', 'what=' + what, 'url=https://example.org/' + what, 'value=%d' % v, 'unit=tok/s')
        a = record.open_atlas(self.at)
        a.floor = {'value': 20, 'unit': 'tok/s'}
        self.assertEqual([(r['what'], [s['word'] for s in r['stops']]) for r in engine.wanted(a)], [('Fast', []), ('Middle', []), ('Slow', ['too slow'])])
        self.cli('record', 'runs', 'card=One', 'job=a long prompt', 'value=1.4', 'unit=x', 'better=less', 'what=two computers', 'against=one', 'proof=my log')
        self.assertEqual([r['value'] for r in engine.pairs(record.open_atlas(self.at))], [1.4])

    def test_a_sum_over_chats_nobody_can_work_at_does_not_lead(self):
        self.stranger()
        with open(os.path.join(self.at, 'atlas.json'), encoding='utf-8') as f:
            meta = json.load(f)
        run = lambda v, n, *more: self.cli('record', 'runs', 'card=garage/one', 'job=one chat', 'agents=%d' % n, 'value=%d' % v, 'unit=tok/s', 'proof=my log', *more)
        run(300, 8, 'slowest=30')
        run(350, 32)                    # 11 each, whatever the slowest got
        run(400, 10, 'slowest=5')
        lead = lambda: engine.best(record.open_atlas(self.at))[0]['heads'][0]
        self.assertEqual(lead()['value'], 400, 'no floor is asked')
        with open(os.path.join(self.at, 'atlas.json'), 'w', encoding='utf-8') as f:
            json.dump(dict(meta, floor={'value': 20, 'unit': 'tok/s'}), f)
        self.assertEqual(lead()['value'], 300)
        a = record.open_atlas(self.at)
        self.assertEqual([a.rows['runs'][i]['value'] for i in engine.climb(a, engine.best(a)[0], '2030-01-01')['steps']], [300])
        run(320, 9)                     # 36 each, and nobody wrote down the slowest: it leads, and says so
        a = record.open_atlas(self.at)
        self.assertIn('not in the record', engine.but(a, lead())[1])
        self.assertEqual(lead()['value'], 320)

    def test_every_recipe_stands_once_under_the_one_it_came_from(self):
        rows = [dict(id=i, parents=p) for i, p in (('a', []), ('b', ['a']), ('c', ['a']), ('d', ['c']), ('e', ['b', 'd']), ('x', ['y']), ('y', ['x']), ('lost', ['nobody']))]
        got = engine.descent(rows)
        self.assertEqual(sorted(r['id'] for r, _ in got), sorted(r['id'] for r in rows))
        self.assertEqual([(r['id'], far) for r, far in got][:5], [('a', 0), ('b', 1), ('c', 0), ('d', 0), ('e', 0)])
