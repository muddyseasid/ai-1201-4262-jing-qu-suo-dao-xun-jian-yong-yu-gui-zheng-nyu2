import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from liftlex.desk import LiftDesk


DATA = json.loads((Path(__file__).resolve().parents[1] / 'sample_data' / 'field_inspection_cards.json').read_text(encoding='utf-8'))


class TestThreadClueContinuity(TestCase):
    def setUp(self):
        self.root = TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.desk = LiftDesk(Path(self.root.name) / 'thread.sqlite3')
        self.desk.publish(DATA['seed'])
        self.facts = dict(DATA['demand']['facts'])

    def request(self, query, at, thread='inspection-sheet-1', **fact_overrides):
        facts = dict(self.facts)
        facts.update(fact_overrides)
        return {
            'query': query,
            'at': at,
            'actor': 'operator',
            'scope': 'desk',
            'limit': 5,
            'facts': facts,
            'thread': thread,
        }

    def test_reading_followup_reuses_last_fault_clues(self):
        first = self.desk.lookup(self.request(DATA['demand']['query'], 20000))
        self.assertEqual({'replacement-a', 'replacement-b'}, {item['ref'] for item in first['result']})

        followup = self.desk.lookup(self.request('补读数 maximum_wear=7', 20001))
        continuity = followup['context']['thread_continuity']

        self.assertEqual(continuity['decision'], 'reuse_previous_clues')
        self.assertEqual(continuity['reason'], 'reading_update')
        self.assertIn('磨耗', continuity['inherited_clues'])
        self.assertIn('托索', continuity['inherited_clues'])
        refs = {item['ref'] for item in followup['result']}
        self.assertIn('replacement-a', refs)
        self.assertIn('replacement-b', refs)
        for item in followup['result']:
            self.assertIn('磨耗', item['inherited_clues'])

        with self.desk.journal.transaction() as db:
            row = db.execute('SELECT clue FROM lookups WHERE id=2').fetchone()
        self.assertIn('磨耗', row['clue'])

    def test_explicit_switch_does_not_carry_old_clues(self):
        self.desk.lookup(self.request('上站 托索 磨耗', 20000))
        switched = self.desk.lookup(
            self.request('明确转查另一处 东跨 轴承 振动', 20001, tower_codes=['upper-span'])
        )
        continuity = switched['context']['thread_continuity']

        self.assertEqual(continuity['decision'], 'switch_topic')
        self.assertEqual(continuity['reason'], 'explicit_topic_switch')
        self.assertEqual(continuity['inherited_clues'], [])
        refs = {item['ref'] for item in switched['result']}
        self.assertNotIn('replacement-a', refs)
        self.assertNotIn('托索', continuity['effective_clues'])
        self.assertNotIn('磨耗', continuity['effective_clues'])

    def test_utterance_after_query_clock_is_not_recalled(self):
        thread = 'recheck-sheet'
        self.desk.lookup(self.request('上站 托索 磨耗', 20010, thread=thread))
        recheck = self.desk.lookup(self.request('补读数', 20005, thread=thread))
        continuity = recheck['context']['thread_continuity']

        self.assertEqual(continuity['decision'], 'clock_cutoff')
        self.assertEqual(continuity['reason'], 'future_history_excluded')
        self.assertEqual(continuity['inherited_clues'], [])
        self.assertIsNone(continuity['source']['at'])
        self.assertEqual(continuity['excluded_future_utterances'], 1)
        self.assertNotIn('replacement-a', {item['ref'] for item in recheck['result']})

    def test_thread_history_survives_reopening(self):
        self.desk.lookup(self.request('上站 托索 磨耗', 20000))
        reopened = LiftDesk(Path(self.root.name) / 'thread.sqlite3')
        followup = reopened.lookup(self.request('补读数', 20001))
        continuity = followup['context']['thread_continuity']
        self.assertEqual(continuity['decision'], 'reuse_previous_clues')
        self.assertIn('磨耗', continuity['inherited_clues'])

    def test_future_utterance_does_not_replace_eligible_older_clue(self):
        thread = 'mixed-clock-sheet'
        self.desk.lookup(self.request('上站 托索 磨耗', 20000, thread=thread))
        self.desk.lookup(self.request('又响了', 20010, thread=thread))
        current = self.desk.lookup(self.request('补读数', 20005, thread=thread))
        continuity = current['context']['thread_continuity']

        self.assertEqual(continuity['decision'], 'reuse_previous_clues')
        self.assertEqual(continuity['reason'], 'reading_update')
        self.assertIn('磨耗', continuity['inherited_clues'])
        self.assertEqual(continuity['source']['at'], 20000)
        self.assertEqual(continuity['excluded_future_utterances'], 1)

    def test_ambiguous_sound_continues_only_with_compatible_previous_topic(self):
        vibration_first = self.desk.lookup(self.request('轴承 振动', 20000, thread='vibration-sheet'))
        self.assertTrue(vibration_first['result'])
        sound = self.desk.lookup(self.request('又响了', 20001, thread='vibration-sheet'))
        sound_continuity = sound['context']['thread_continuity']
        self.assertTrue(sound_continuity['reuse_previous_clues'])
        self.assertIn('振动', sound_continuity['inherited_clues'])

        wear_first = self.desk.lookup(self.request('上站 托索 磨耗', 20000, thread='wear-sheet'))
        self.assertTrue(wear_first['result'])
        unrelated_sound = self.desk.lookup(self.request('又响了', 20001, thread='wear-sheet'))
        unrelated = unrelated_sound['context']['thread_continuity']
        self.assertFalse(unrelated['reuse_previous_clues'])
        self.assertEqual(unrelated['reason'], 'incompatible_new_symptom')
