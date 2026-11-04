"""Nearest-frame pairing: python -m unittest test_frame_pairing

Each finished sound pairs with the camera frame nearest its onset (and the one nearest its end for
the "after" crop) within 150 ms, or keeps acoustic evidence only; the idea comes from the parallel
version's retain_completed (soundscope_parallel/test_scope_evidence.py). No sensors or API calls.
"""
import queue
import tempfile
import time
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

import aim
import scope
import sound_memory as sm
from test_modes import sm_wav


def frame_of(value, shape=(240, 320)):
    return np.full((*shape, 3), value, np.uint8)


def jpeg_mean(data):
    return float(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE).mean())


class History(unittest.TestCase):
    def filled(self, start=10.0, stop=20.0, step=1 / 30):
        history = scope.FrameHistory()
        t = start
        while t <= stop:
            history.add(t, frame_of(int(t * 10) % 256), None, None)
            t += step
        return history

    def test_nearest_frame_only_within_150_ms(self):
        history = scope.FrameHistory()
        for t in (10.0, 10.12, 10.24):
            history.add(t, frame_of(int(t * 100) % 256))
        self.assertEqual(history.nearest(10.13)[0], 10.12)
        self.assertEqual(history.nearest(10.38)[0], 10.24)       # 140 ms away: still paired
        self.assertIsNone(history.nearest(10.40))                # 160 ms away: no frame
        self.assertEqual(history.nearest(10.23, not_after=True)[0], 10.12)
        for bad in (None, float('nan'), float('inf'), 'soon'):
            self.assertIsNone(history.nearest(bad))

    def test_history_is_bounded_and_spaced(self):
        history = self.filled()
        times = [f[0] for f in history.frames]
        self.assertLessEqual(times[-1] - times[0], history.keep_s)
        self.assertTrue(all(b - a >= history.spacing_s - 1e-9 for a, b in zip(times, times[1:])))
        self.assertLessEqual(len(history.frames), 16)

    def test_long_sound_keeps_its_onset_frame_until_the_final_report(self):
        history = scope.FrameHistory()
        onset, t, pinned = 12.0, 10.0, False
        while t <= 20.7:  # an 8 s sound: the final report comes 8.6 s after its onset
            history.add(t, frame_of(int(t * 10) % 256))
            if not pinned and t >= onset + 0.2:  # its first running update
                history.pin({'event_id': 5, 'onset_at': onset, 'observed_at': t})
                pinned = True
            t += 1 / 30
        pair = history.pair({'event_id': 5, 'onset_at': onset, 'observed_at': onset + 8.0})
        self.assertAlmostEqual(pair['onset'][0], onset, delta=0.06)
        self.assertLess(pair['before'][0], onset - scope.BEFORE_S + 1e-9)
        self.assertAlmostEqual(pair['before'][0], onset - scope.BEFORE_S, delta=0.11)
        self.assertAlmostEqual(pair['after'][0], onset + 8.0, delta=0.06)
        self.assertNotIn(5, history.pinned)  # used once, then released

    def test_short_sound_pairs_from_history_at_its_final_report(self):
        history = self.filled(10.0, 11.0)
        pair = history.pair({'event_id': 1, 'onset_at': 10.3, 'observed_at': 10.45})
        self.assertAlmostEqual(pair['onset'][0], 10.3, delta=0.06)
        self.assertAlmostEqual(pair['after'][0], 10.45, delta=0.06)

    def test_camera_stall_leaves_the_sound_without_a_picture(self):
        history = self.filled(10.0, 11.0)
        pair = history.pair({'event_id': 2, 'onset_at': 13.0, 'observed_at': 13.2})  # no frames since 11.0
        self.assertEqual(pair, {'onset': None, 'before': None, 'after': None})

    def test_pins_are_bounded(self):
        history = self.filled(10.0, 11.0)
        for eid in range(40):
            history.pin({'event_id': eid, 'onset_at': 10.5})
        self.assertEqual(len(history.pinned), history.max_pinned)


class SessionPairing(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        folder = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.stack.enter_context(mock.patch.object(sm, 'MEMORY_DIR', aim.Path(folder)))
        self.stack.enter_context(mock.patch.object(sm, 'REFERENCES_DIR', aim.Path(folder) / 'refs'))
        self.stack.enter_context(mock.patch('builtins.print'))
        self.addCleanup(self.stack.close)
        self.cfg = aim.load_config(profile='tripod')
        self.fix = {'direction': aim.camera_to_array([0.0, 0, 1.0], self.cfg), 'z': 30.0, 'snr_db': 18.0,
                    'seconds': 0.4, 'coherence': 0.3}

    def test_before_and_after_crops_come_from_their_own_frames(self):
        enricher = self.stack.enter_context(mock.patch.object(scope, 'Enricher'))
        self.stack.enter_context(mock.patch.object(scope, 'Meta'))
        session = scope.Session(SimpleNamespace(memory=True, context=True), self.cfg, {'note': ''})
        view = {'spot': (160, 120), 'point': np.array([0.0, 0.0, 1.2]), 'measured': True,
                'quality': {'state': 'candidate'}}
        report = {'kind': 'sound', 'fix': self.fix, 'event_id': 1, 'observed_at': 10.0, 'wav': sm_wav()}
        session.record(report, view, frame_of(140), before=frame_of(250), after=frame_of(40))
        task = enricher.return_value.submit.call_args.args[0]
        self.assertLess(abs(jpeg_mean(task['crop_jpeg']) - 40), 15)       # as the sound ended
        self.assertLess(abs(jpeg_mean(task['crop_before']) - 250), 15)    # just before it began
        session.close()

    def test_unpaired_sound_keeps_direction_but_no_picture_or_range(self):
        session = scope.Session(SimpleNamespace(memory=True), self.cfg, {'note': ''})
        report = {'kind': 'sound', 'fix': self.fix, 'event_id': 1, 'observed_at': 10.0, 'wav': sm_wav()}
        view = scope.acoustic_view(report)
        self.assertIn('150 ms', view['quality']['reason'])
        rec = session.record(report, view, None)
        self.assertIsNone(rec['where']['pixel'])
        self.assertIsNone(rec['where']['distance_m'])
        self.assertEqual(rec['where']['words'], 'straight ahead')
        self.assertEqual(rec['where']['quality'], 'candidate')
        session.close()


class LiveLoopPairing(unittest.TestCase):
    """The real viewer loop with a fake camera, mic worker and window."""

    def run_viewer(self, camera_reads, reports_list):
        frame0 = frame_of(80, (24, 32))
        depth0 = np.full((24, 32), 1000, np.float32)
        k = {'fx': 30., 'fy': 30., 'cx': 16., 'cy': 12.}
        reports = queue.Queue()
        for item in [{'kind': 'ready'}] + reports_list:
            reports.put(item)
        reports.close = mock.Mock()
        process = mock.Mock(pid=123)
        process.is_alive.return_value = True
        camera = mock.Mock()
        camera.read.side_effect = [(frame0, depth0, k)] + [
            None if read is None else (read, depth0, k) for read in camera_reads]
        view = {'spot': (16, 12), 'point': np.array([0., 0., 1.]), 'measured': True,
                'quality': {'state': 'candidate', 'reason': 'Synthetic region.'}}
        args = SimpleNamespace(target=None, no_heatmap=False, diagnostics=False, record=None,
                               seconds=None, reach=False, memory=True)
        cfg = aim.load_config(profile='tripod')
        keys = iter([0] * (len(camera_reads) - 1) + [ord('q')])
        with tempfile.TemporaryDirectory() as folder, ExitStack() as patches:
            patches.enter_context(mock.patch.object(sm, 'MEMORY_DIR', aim.Path(folder)))
            patches.enter_context(mock.patch.object(sm, 'REFERENCES_DIR', aim.Path(folder) / 'refs'))
            patches.enter_context(mock.patch('multiprocessing.Queue', return_value=reports))
            patches.enter_context(mock.patch('multiprocessing.Event', return_value=mock.Mock()))
            patches.enter_context(mock.patch('multiprocessing.Process', return_value=process))
            patches.enter_context(mock.patch('camera.Gemini', return_value=camera))
            patches.enter_context(mock.patch.object(scope, 'Localizer', return_value=mock.Mock()))
            make_view = patches.enter_context(mock.patch.object(scope, 'make_view', return_value=view))
            for name in ('namedWindow', 'resizeWindow', 'setMouseCallback', 'imshow', 'destroyAllWindows'):
                patches.enter_context(mock.patch.object(scope.cv2, name))
            patches.enter_context(mock.patch.object(scope.cv2, 'waitKey', side_effect=lambda _: next(keys)))
            patches.enter_context(mock.patch.object(scope.cv2, 'getWindowProperty', return_value=1))
            patches.enter_context(mock.patch('builtins.print'))
            scope.run(args, cfg)
            records = sm.Memory().recent(10)
        return records, make_view

    def test_finished_sound_uses_the_frame_paired_with_its_onset(self):
        now = time.monotonic()
        sound = {'kind': 'sound', 'event_id': 1, 'onset_at': now, 'observed_at': now + 0.05, 'wav': sm_wav(),
                 'fix': {'direction': np.array([1., 0., 0.]), 'z': 25., 'coherence': .3, 'snr_db': 10.,
                         'seconds': 0.3}}
        paired = frame_of(200, (24, 32))
        records, make_view = self.run_viewer([paired], [sound])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['where']['pixel'], [16, 12])
        final_calls = [c for c in make_view.call_args_list if c.args[0] is sound and c.args[1]]
        self.assertTrue(final_calls)

    def test_camera_hiccup_does_not_lose_a_finished_sound(self):
        now = time.monotonic()
        sound = {'kind': 'sound', 'event_id': 1, 'onset_at': now - 3.0, 'observed_at': now - 2.8, 'wav': sm_wav(),
                 'fix': {'direction': np.array([1., 0., 0.]), 'z': 25., 'coherence': .3, 'snr_db': 10.,
                         'seconds': 0.3}}
        records, _ = self.run_viewer([None], [sound])
        self.assertEqual(len(records), 1)               # saved even though no frame came
        self.assertIsNone(records[0]['where']['pixel'])  # but with no guessed picture


if __name__ == '__main__':
    unittest.main()
