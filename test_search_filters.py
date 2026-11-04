"""Direction and loudness filters in search: python -m unittest test_search_filters

Idea from the parallel version (soundscope_parallel/sound_events.py search filters); loudness here
is relative to the sounds searched, since the raw recording level is uncalibrated. No network.
"""
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import sound_memory as sm
import soundscope

NOW = time.mktime((2026, 11, 4, 15, 42, 10, 0, 0, -1))


def rec(rid, azimuth, elevation=0.0, dbfs=-85.0, snr=8.0, label=None, quality='candidate', ago=60.0):
    return {'id': rid, 'epoch': NOW - ago, 'duration_s': 0.4,
            'where': {'azimuth_deg': azimuth, 'elevation_deg': elevation, 'quality': quality,
                      'words': sm.direction_words(azimuth, elevation), 'pixel': None, 'distance_m': None},
            'loudness': {'snr_db': snr, 'words': sm.loudness_words(snr), 'rms_dbfs': dbfs},
            'acoustic': {'character': 'mixed sound'},
            'sound': {'label': label, 'confidence': 0.9 if label else None, 'source': 'muse-spark' if label else None},
            'speech': None, 'near': None, 'source': None, 'alerts': []}


RECORDS = [rec('left-phone', -40, dbfs=-75, label='phone ringing', ago=50),
           rec('right-phone', 35, dbfs=-88, label='phone ringing', ago=40),
           rec('ahead-clap', 3, dbfs=-80, label='hand clap', ago=30),
           rec('far-left-knock', -75, dbfs=-90, label='door knock', ago=20),
           rec('above-beep', 10, elevation=30, dbfs=-84, label='smoke alarm beep', ago=10),
           rec('weak-left', -50, dbfs=-70, label='phone ringing', quality='weak', ago=5)]


class ParseFilters(unittest.TestCase):
    def test_plain_words_become_filters_and_leave_the_rest(self):
        cases = {'when did the phone ring on the left?': ({'side': 'left'}, 'phone ring'),
                 'loud sounds to my right': ({'side': 'right', 'loudness': 'loud'}, 'sounds'),
                 'anything quiet from the far left': ({'side': 'far left', 'loudness': 'quiet'}, 'anything'),
                 'what was straight ahead': ({'side': 'ahead'}, 'what was'),
                 'beeps above': ({'side': 'above'}, 'beeps'),
                 'loudest clap today': ({'order': 'loudest'}, 'clap today'),
                 'sounds above -80 dBFS': ({'min_dbfs': -80.0}, 'sounds'),
                 'knocks under 10 dB': ({'max_db': 10.0}, 'knocks'),
                 'left-hand side noises': ({'side': 'left'}, 'side noises')}
        for question, (filters, rest) in cases.items():
            got, left = sm.query_filters(question)
            self.assertEqual(got, filters, question)
            for word in rest.split():
                self.assertIn(word, left, question)

    def test_right_now_is_not_a_direction(self):
        for question in ('what was that right now', 'all right, who talked', 'that is right'):
            self.assertNotIn('side', sm.query_filters(question)[0], question)

    def test_numbers_are_read_before_directions(self):
        got, _ = sm.query_filters('anything below -85 dbfs')
        self.assertEqual(got, {'max_dbfs': -85.0})


class ApplyFilters(unittest.TestCase):
    def ids(self, records):
        return [r['id'] for r in records]

    def test_sides_match_the_spoken_direction_words(self):
        self.assertEqual(set(self.ids(sm.apply_filters(RECORDS, {'side': 'left'}))), {'left-phone', 'far-left-knock'})
        self.assertEqual(self.ids(sm.apply_filters(RECORDS, {'side': 'far left'})), ['far-left-knock'])
        self.assertEqual(set(self.ids(sm.apply_filters(RECORDS, {'side': 'right'}))), {'right-phone', 'above-beep'})
        self.assertEqual(set(self.ids(sm.apply_filters(RECORDS, {'side': 'ahead'}))), {'ahead-clap', 'above-beep'})
        self.assertEqual(self.ids(sm.apply_filters(RECORDS, {'side': 'above'})), ['above-beep'])

    def test_weak_directions_never_match_a_side(self):
        self.assertNotIn('weak-left', self.ids(sm.apply_filters(RECORDS, {'side': 'left'})))
        self.assertIn('weak-left', self.ids(sm.apply_filters(RECORDS, {'loudness': 'loud'})))

    def test_loud_and_quiet_are_relative_to_the_sounds_searched(self):
        # Six sounds between -90 and -70 dBFS: the loudest and quietest two (a third each).
        self.assertEqual(set(self.ids(sm.apply_filters(RECORDS, {'loudness': 'loud'}))), {'weak-left', 'left-phone'})
        self.assertEqual(set(self.ids(sm.apply_filters(RECORDS, {'loudness': 'quiet'}))),
                         {'far-left-knock', 'right-phone'})
        self.assertEqual(self.ids(sm.apply_filters(RECORDS, {'order': 'loudest'}))[:2], ['weak-left', 'left-phone'])
        self.assertEqual(self.ids(sm.apply_filters(RECORDS, {'min_dbfs': -80}))[:3],
                         ['left-phone', 'ahead-clap', 'weak-left'])

    def test_old_records_without_raw_level_use_level_over_the_room(self):
        old = [dict(r, loudness={'snr_db': snr, 'words': sm.loudness_words(snr)})
               for r, snr in zip(RECORDS[:3], (20.0, 4.0, 9.0))]
        self.assertEqual(self.ids(sm.apply_filters(old, {'loudness': 'loud'})), ['left-phone'])
        self.assertEqual(self.ids(sm.apply_filters(old, {'min_db': 8})), ['left-phone', 'ahead-clap'])


class SearchWithFilters(unittest.TestCase):
    def test_local_search_never_returns_the_wrong_side(self):
        found = sm.local_search('when did the phone ring on the left?', RECORDS, now=NOW)
        self.assertEqual([r['id'] for r in found], ['left-phone'])
        found = sm.local_search('loud sounds in the last 10 minutes', RECORDS, now=NOW)
        self.assertEqual({r['id'] for r in found}, {'weak-left', 'left-phone'})
        found = sm.local_search('loudest sound', RECORDS, now=NOW)
        self.assertEqual(found[0]['id'], 'weak-left')

    def test_muse_spark_only_sees_sounds_that_pass_and_none_is_asked_when_nothing_passes(self):
        meta = SimpleNamespace(answer_query=mock.Mock(return_value={'matches': ['right-phone'],
                                                                     'answer': 'The phone rang on your right.'}))
        result = sm.search('did a phone ring on the right?', RECORDS, meta, now=NOW)
        table = meta.answer_query.call_args.args[1]
        self.assertIn('right-phone', table)
        self.assertNotIn('left-phone', table)
        self.assertEqual([r['id'] for r in result['matches']], ['right-phone'])
        meta.answer_query.reset_mock()
        result = sm.search('anything behind me', RECORDS, meta, now=NOW)
        meta.answer_query.assert_not_called()  # nothing behind: no Meta request at all
        self.assertIn('behind', result['answer'])
        self.assertEqual(result['matches'], [])

    def test_local_answer_says_which_filters_it_used(self):
        result = sm.search('phone on the left', RECORDS, None, now=NOW)
        self.assertEqual([r['id'] for r in result['matches']], ['left-phone'])
        self.assertIn('filtered: on the left', result['answer'])

    def test_command_line_flags(self):
        args = soundscope.argparse.Namespace(side='right', loudness='quiet', min_dbfs=None, min_db=None)
        self.assertEqual(soundscope.search_filters(args), {'side': 'right', 'loudness': 'quiet'})
        result = sm.search('phone', RECORDS, None, now=NOW, filters=soundscope.search_filters(args))
        self.assertEqual([r['id'] for r in result['matches']], ['right-phone'])


if __name__ == '__main__':
    unittest.main()
