"""Rewind (video memory), naming talkers and sounds, and the new viewer layout: python -m unittest test_rewind

Hardware-free: synthetic frames, temporary folders, no network.
"""
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import aim
import scope
import scope_ui
import sound_memory as sm
import video_memory as vm
from test_modes import sm_wav


def frame_with(value, w=320, h=180):
    f = np.zeros((h, w, 3), np.uint8)
    f[:] = value
    return f


class VideoMemoryTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.video = vm.VideoMemory(self.dir.name, fps=4, width=160, keep_s=30, pre_s=2, post_s=3, max_clips=3)

    def fill(self, t0, t1):
        t = t0
        while t <= t1:
            self.video.add(t, frame_with(int(t * 10) % 255))
            t += 0.05

    def test_keeps_frames_at_the_set_rate_and_window(self):
        self.fill(100.0, 140.0)
        times = [f[0] for f in self.video.frames]
        self.assertLessEqual(times[-1] - times[0], 30.0 + 1e-6)          # keep_s
        self.assertTrue(all(b - a >= 0.25 - 1e-6 for a, b in zip(times, times[1:])))  # 4 fps
        self.assertEqual(self.video.frames[0][2], 0.5)                    # 320 -> 160 wide

    def test_clip_is_saved_once_its_window_has_passed_and_loads_back(self):
        self.fill(100.0, 110.0)
        self.video.mark('ev-1', 105.0)
        self.assertEqual(self.video.flush(now=107.0), [])                 # 2 s after: too early
        self.assertEqual(self.video.flush(now=108.5), ['ev-1'])
        clip = vm.Clip.load(self.video.path('ev-1'))
        self.assertGreaterEqual(clip.times[0], 103.0)
        self.assertLessEqual(clip.times[-1], 108.0)
        self.assertAlmostEqual(clip.onset_offset, 105.0 - clip.start, places=3)
        image, when = clip.frame_at(clip.onset_offset)
        self.assertEqual(image.shape[:2], (90, 160))
        self.assertLessEqual(when, 105.0)

    def test_a_recent_sound_rewinds_from_the_live_buffer_before_it_is_saved(self):
        self.fill(100.0, 106.0)
        self.video.mark('ev-2', 105.0)
        clip = self.video.clip('ev-2', onset=105.0)
        self.assertIsNotNone(clip)
        self.assertFalse(self.video.path('ev-2').exists())
        self.assertIsNone(self.video.clip('ev-unknown'))

    def test_only_the_newest_clips_are_kept(self):
        self.fill(100.0, 130.0)
        for i in range(5):
            self.video.mark(f'ev-{i}', 102.0 + i * 4)
            self.video.flush(now=200.0)
            time.sleep(0.02)  # distinct modification times
        self.assertEqual(len(list(self.video.folder.glob('*.sclip'))), 3)

    def test_stop_saves_pending_clips(self):
        self.fill(100.0, 104.0)
        self.video.mark('ev-9', 103.5)
        self.video.stop()
        self.assertTrue(self.video.path('ev-9').exists())


class Naming(unittest.TestCase):
    def test_parse_naming(self):
        self.assertEqual(sm.parse_naming('Speaker 1 is Keith'), ('speaker', 'Speaker 1', 'Keith'))
        self.assertEqual(sm.parse_naming('call speaker two Mom'), ('speaker', 'Speaker 2', 'Mom'))
        self.assertEqual(sm.parse_naming('person1 = Ana'), ('speaker', 'Speaker 1', 'Ana'))
        self.assertEqual(sm.parse_naming('that was my kettle'), ('sound', None, 'my kettle'))
        self.assertEqual(sm.parse_naming('the doorbell.'), ('sound', None, 'doorbell'))
        self.assertEqual(sm.parse_naming('speaker is broken'), ('sound', None, 'speaker is broken'))

    def test_speaker_names_match_however_they_are_said(self):
        self.assertEqual(sm.speaker_key('Speaker 1'), sm.speaker_key('speaker one'))
        self.assertEqual(sm.speaker_key('person1'), 'speaker 1')
        speakers = sm.SpeakerMap()
        speakers.name_for(-30.0, now=0)
        self.assertEqual(speakers.rename('speaker one', 'Keith'), 'Speaker 1')
        self.assertEqual(speakers.name_for(-28.0, now=1), 'Keith')     # later captions from there
        self.assertIsNone(speakers.rename('Speaker 7', 'Nobody'))

    def test_rename_and_relabel_change_the_memory(self):
        with tempfile.TemporaryDirectory() as folder:
            memory = sm.Memory(folder)
            rec = memory.add({'id': 'ev-a', 'epoch': time.time(), 'where': {}, 'sound': {'label': 'speech'},
                              'speech': {'text': 'dinner is ready', 'speaker': 'Speaker 1',
                                         'turns': [{'name': 'Speaker 1', 'text': 'dinner is ready'},
                                                   {'name': 'Speaker 2', 'text': 'coming'}]}})
            self.assertEqual(sm.rename_speaker(memory, 'speaker 1', 'Keith'), 1)
            speech = memory.get(rec['id'])['speech']
            self.assertEqual(speech['speaker'], 'Keith')
            self.assertEqual([t['name'] for t in speech['turns']], ['Keith', 'Speaker 2'])
            self.assertIn('keith', sm.record_text(memory.get(rec['id'])))   # "did Keith say anything?"
            sm.relabel(memory, rec['id'], 'my kettle')
            self.assertEqual(sm.what_it_was(memory.get(rec['id'])), 'my kettle')
            reloaded = sm.Memory(folder)                                    # patches survive a restart
            self.assertEqual(reloaded.get(rec['id'])['sound']['source'], 'you')

    def test_loud_sounds_are_kept_even_with_a_less_sure_direction(self):
        self.assertTrue(sm.worth_remembering({'z': 9.7, 'snr_db': 22.4}))   # the hum, Nov 4
        self.assertFalse(sm.worth_remembering({'z': 9.0, 'snr_db': -3.1}))  # a blip under the room
        self.assertFalse(sm.worth_remembering({'z': 4.0, 'snr_db': 30.0}))  # loud but unlocatable


class ViewerRewind(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        patches = [mock.patch.object(sm, 'MEMORY_DIR', aim.Path(self.dir.name)),
                   mock.patch.object(sm, 'REFERENCES_DIR', aim.Path(self.dir.name) / 'refs'),
                   mock.patch.object(scope, 'beep')]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.cfg = aim.load_config(profile='tripod')
        self.session = scope.Session(SimpleNamespace(memory=True), self.cfg, {'note': ''})
        self.addCleanup(self.session.close)

    def record(self):
        fix = {'direction': aim.camera_to_array([0.3, 0, 1.0], self.cfg), 'z': 30.0, 'snr_db': 18.0, 'seconds': 0.4}
        view = {'spot': (60, 40), 'point': np.array([0.3, 0.0, 1.0]), 'measured': True,
                'quality': {'state': 'candidate'}}
        return self.session.record({'kind': 'sound', 'fix': fix, 'event_id': 1, 'observed_at': time.monotonic(),
                                    'wav': sm_wav()}, view, frame_with(90))

    def test_every_remembered_sound_gets_a_clip_and_a_search_rewinds_to_it(self):
        now = time.time()
        for k in range(30):
            self.session.video.add(now - 3 + k * 0.13, frame_with(k * 8))
        rec = self.record()
        self.assertIn(rec['id'], self.session.video.pending)
        self.session.ask({'action': 'search', 'question': 'what happened in the last minute'}, '')
        matches, answer = self.session.replay_request
        self.assertEqual(matches[0]['id'], rec['id'])
        replay = scope.start_replay(self.session, matches, answer, now=10.0)
        self.assertIsNotNone(replay)
        image, offset = replay.frame(10.5, (180, 320, 3))
        self.assertEqual(image.shape, (180, 320, 3))
        info = replay.info(offset)
        self.assertEqual(info['id'], rec['id'])
        self.assertEqual(info['pixel'], [60, 40])
        self.assertIn('right', info['where'])

    def test_naming_a_sound_relabels_it_and_teaches_your_examples(self):
        rec = self.record()
        reply = self.session.name('that was my kettle')
        self.assertIn('my kettle', reply)
        self.assertEqual(sm.what_it_was(self.session.memory.get(rec['id'])), 'my kettle')
        self.assertIn('my kettle', self.session.references.labels())        # similar sounds: free label

    def test_naming_a_talker_updates_captions(self):
        rec = self.record()
        self.session.speakers.name_for(15.0)
        self.session.memory.update(rec['id'], {'speech': {'text': 'hi', 'speaker': 'Speaker 1',
                                                          'turns': [{'name': 'Speaker 1', 'text': 'hi'}]}})
        reply = self.session.name('Speaker 1 is Keith')
        self.assertIn('Keith', reply)
        self.assertEqual(self.session.memory.get(rec['id'])['speech']['speaker'], 'Keith')
        self.assertEqual(self.session.speakers.summary()[0][0], 'Keith')

    def test_voice_naming_commands(self):
        rec = self.record()
        self.assertIn('doorbell', self.session.ask({'action': 'label', 'sound': 'doorbell'}, 'that was the doorbell'))
        self.assertEqual(sm.what_it_was(self.session.memory.get(rec['id'])), 'doorbell')
        self.session.speakers.name_for(0.0)
        self.assertIn('Mom', self.session.ask({'action': 'name_speaker', 'speaker': 'Speaker 1', 'name': 'Mom'}, ''))

    def test_recent_list_is_newest_first(self):
        first, second = self.record(), self.record()
        items = self.session.recent_items()
        self.assertEqual([i['id'] for i in items[:2]], [second['id'], first['id']])
        self.assertGreater(items[0]['azimuth'], 0)


class Layout(unittest.TestCase):
    def test_clicking_a_recent_row_maps_back_to_it(self):
        frame = frame_with(60, 1280, 720)
        for viewport in (None, (1600, 900), (1280, 720)):
            layout = scope_ui._layout(frame.shape, viewport)
            s = layout.scale
            for i in range(3):
                y = round(scope_ui.RECENT_TOP * s) + round((40 + i * scope_ui.RECENT_ROW) * s) + round(20 * s)
                x = layout.sidebar_x + layout.sidebar_width // 2
                self.assertEqual(scope_ui.recent_row_at(x, y, frame.shape, viewport, count=5), i)
            self.assertIsNone(scope_ui.recent_row_at(5, 5, frame.shape, viewport, count=5))
            self.assertIsNone(scope_ui.recent_row_at(x, round(scope_ui.RECENT_TOP * s) + round(60 * s), frame.shape,
                                                     viewport, count=0))

    def test_rewind_and_typing_render_without_touching_the_frame(self):
        frame = frame_with(70, 640, 360)
        before = frame.copy()
        replay = {'id': 'a', 'title': 'phone ringing', 'when': '9:41:12 PM', 'ago': '3 min ago', 'where': 'to the right',
                  'distance_m': 1.2, 'pixel': (400, 200), 'outline': [[[380, 180], [420, 180], [420, 220]]],
                  'speech': None, 'answer': 'Your phone rang at 9:41 PM, to your right.', 'offset': 3.5,
                  'duration': 8.0, 'onset': 3.0, 'index': 0, 'count': 2, 'azimuth': 20.0}
        recent = [{'id': 'a', 'label': 'phone ringing', 'when': '9:41 PM', 'where': 'to the right', 'azimuth': 20.0}]
        with mock.patch.object(scope_ui, '_text', wraps=scope_ui._text) as text:
            out = scope_ui.render(frame, None, None, '', now=10, replay=replay, recent=recent, viewport_size=(1280, 720))
        labels = [str(c.args[1]) for c in text.call_args_list]
        for expected in ('REWIND', 'phone ringing', 'Your phone rang at 9:41 PM, to your right.', 'the sound', 'Rewinding'):
            self.assertIn(expected, labels)
        self.assertEqual(out.shape, (720, 1280, 3))
        np.testing.assert_array_equal(frame, before)
        typing = scope_ui.render(frame, None, None, '', now=10, entry={'mode': 'ask', 'text': 'when did my phone'})
        self.assertEqual(typing.dtype, np.uint8)


if __name__ == '__main__':
    unittest.main()
