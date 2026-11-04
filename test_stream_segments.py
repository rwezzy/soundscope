"""Event cap, final evidence and sample-accurate clips: python -m unittest test_stream_segments

Ported from the parallel version (soundscope_parallel/test_stream_segments.py) and adapted: the cap
is 8 s, the minimum-statistics floor stays on by default, and a long sound keeps its whole evidence
unless its last second clearly moved. No audio devices, cameras, robot or API calls.
"""
import contextlib
import io
import unittest
import wave
from unittest import mock

import numpy as np

import arm_follow
from doa import FS, HOP, MIC_XYZ, N_FFT, Localizer, Tracker

NO_MIN_STATS = 1000.0  # min_window_s that never fills: a perfectly steady test sound stays a sound


class CheapLocalizer:
    """Deterministic acoustic evidence for long streaming lifecycle tests."""
    pairs = np.zeros((1, 2), int)
    band = np.ones(N_FFT // 2 + 1, bool)
    noise = np.ones(N_FFT // 2 + 1)

    def power(self, x): return np.full(N_FFT // 2 + 1, abs(float(x)))
    def weights(self, power, past): return np.ones_like(power), past
    def evidence(self, x, w):
        return np.full((1, N_FFT // 2 + 1), float(x[0]), complex), np.ones(N_FFT // 2 + 1), np.ones(N_FFT // 2 + 1)
    def peak(self, c, w, w2): return {'direction': np.array([1., 0., 0.]), 'coherence': 1., 'z': 20.}


def plane(direction, gain, rng=None):
    """One frame's spectrum (mics, bins) of a source from direction; random phases if rng is given."""
    freqs = np.fft.rfftfreq(N_FFT, 1 / FS)
    if rng is not None:
        return gain * np.exp(2j * np.pi * rng.random((len(MIC_XYZ), len(freqs))))
    return gain * np.exp(2j * np.pi * (MIC_XYZ @ direction)[:, None] * freqs[None] / 343.)


def envelope(index):
    # Perfectly static spectra are deliberately suppressed by the echo/fan rejection weighting.
    return 1.2 + .6 * np.sin(index * .7)


class SegmentTrackerTests(unittest.TestCase):
    def test_continuous_sound_is_reported_in_capped_parts(self):
        tracker = Tracker(CheapLocalizer(), min_window_s=NO_MIN_STATS)
        ends = []
        for index in range(1600):
            out = tracker.push(np.array(1e12))
            self.assertLessEqual(len(tracker.window), tracker.final_window_frames)
            self.assertLessEqual(len(tracker.ratios), tracker.max_event_frames)
            self.assertLessEqual(len(tracker.recent), 4)
            if out and out[0] == 'end':
                ends.append((index, out[1]))
                self.assertEqual(tracker.quiet, 0, 'the cap must not invent silence')
                self.assertEqual(out[1]['final_reason'], 'segment_limit')
                self.assertLessEqual(out[1]['segment_seconds'], 8.0)
        self.assertGreaterEqual(len(ends), 3)
        self.assertTrue(all(b[0] - a[0] == tracker.max_event_frames for a, b in zip(ends, ends[1:])))
        # Consecutive parts tile the stream: each starts where the previous one ended.
        for (_, a), (_, b) in zip(ends, ends[1:]):
            self.assertEqual(b['start_sample'], a['end_sample'] + HOP - N_FFT)

    def test_steady_sound_still_ends_by_itself_before_the_cap(self):
        """The minimum-statistics floor (kept from soundscope-v2) absorbs a steady hum first."""
        loc = Localizer()
        loc.noise = np.ones(N_FFT // 2 + 1)
        tracker = Tracker(loc, threshold_db=1.5)  # the live setting (arm_config.toml [listen])
        ends = []
        for index in range(tracker.max_event_frames + 200):
            out = tracker.push(plane(np.array([1., 0., 0.]), 100 * envelope(index)))
            if out and out[0] == 'end':
                ends.append(out[1])
        self.assertTrue(ends)
        self.assertEqual(ends[0]['final_reason'], 'quiet')
        self.assertLess(ends[0]['segment_seconds'], 6.0)

    def test_final_direction_follows_a_source_that_moved(self):
        loc = Localizer()
        loc.noise = np.ones(N_FFT // 2 + 1)
        tracker = Tracker(loc, max_event_s=3.0, min_window_s=NO_MIN_STATS)
        final = None
        # 2 s on +X, then about 1 s on +Y: the whole sound's evidence favours +X, its last second +Y.
        for index in range(tracker.max_event_frames):
            direction = np.array([1., 0., 0.]) if index < 124 else np.array([0., 1., 0.])
            out = tracker.push(plane(direction, 100 * envelope(index)))
            if out and out[0] == 'end':
                final = out[1]
        self.assertIsNotNone(final)
        self.assertGreater(float(np.dot(final['direction'], [0, 1, 0])), .99)
        self.assertGreater(final['evidence_start_sample'], HOP * 120)
        self.assertEqual(final['start_sample'], 0)
        self.assertTrue(final['final_evidence'].startswith('last 1 s'))

    def test_a_source_that_stayed_put_keeps_its_whole_evidence(self):
        loc = Localizer()
        loc.noise = np.ones(N_FFT // 2 + 1)
        tracker = Tracker(loc, max_event_s=3.0, min_window_s=NO_MIN_STATS)
        final = None
        for index in range(tracker.max_event_frames):
            out = tracker.push(plane(np.array([1., 0., 0.]), 100 * envelope(index)))
            if out and out[0] == 'end':
                final = out[1]
        self.assertGreater(float(np.dot(final['direction'], [1, 0, 0])), .99)
        self.assertEqual(final['final_evidence'], 'whole sound')
        self.assertEqual(final['evidence_start_sample'], final['start_sample'])

    def test_a_vague_last_second_does_not_override_a_clear_sound(self):
        loc = Localizer()
        loc.noise = np.ones(N_FFT // 2 + 1)
        tracker = Tracker(loc, max_event_s=3.0, min_window_s=NO_MIN_STATS)
        rng = np.random.default_rng(7)
        final = None
        for index in range(tracker.max_event_frames):  # a clear 2 s from +X, then diffuse noise
            X = (plane(np.array([1., 0., 0.]), 100 * envelope(index)) if index < 124
                 else plane(None, 4 * envelope(index), rng))
            out = tracker.push(X)
            if out and out[0] == 'end':
                final = out[1]
        self.assertIsNotNone(final)
        self.assertGreater(float(np.dot(final['direction'], [1, 0, 0])), .99)
        self.assertEqual(final['final_evidence'], 'whole sound')

    def test_short_transient_retains_onset_and_waits_for_quiet(self):
        tracker = Tracker(CheapLocalizer(), threshold_db=10, gap_s=.05)
        tracker.push(np.array(0.))
        tracker.push(np.array(0.))
        tracker.push(np.array(1e3))
        outputs = []
        for _ in range(100):
            out = tracker.push(np.array(0.))
            if out and out[0] == 'end':
                outputs.append(out[1])
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0]['final_reason'], 'quiet')
        self.assertEqual(outputs[0]['start_sample'], 0)  # the pre-detection frames count
        # The loud 3rd frame lifts the smoothed level to ~250; it stays over 10 for 11 more frames.
        self.assertEqual(outputs[0]['end_sample'], 14 * HOP)
        self.assertEqual(outputs[0]['evidence_start_sample'], 0)

    def test_too_short_settings_are_refused(self):
        with self.assertRaises(ValueError):
            Tracker(CheapLocalizer(), max_event_s=0.01)
        with self.assertRaises(ValueError):
            Tracker(CheapLocalizer(), final_window_s=0.01)


class ClipRangeTests(unittest.TestCase):
    def test_ring_wrap_and_callback_pending_are_explicit_sample_ranges(self):
        listener = arm_follow.Listener(lambda _: None, keep_s=.032)
        values = np.arange(800, dtype=np.float32)
        listener._keep(np.repeat(values[:, None], 6, axis=1))
        clip, start, end = listener._sample_range(450, 650)
        self.assertEqual((start, end), (450, 650))
        np.testing.assert_array_equal(clip[:, 0], values[450:650])
        clip, start, end = listener._sample_range(0, 650)
        self.assertEqual((start, end), (288, 650))
        self.assertEqual(len(listener.buf), 512)

    def run_listener(self, reason, first=60, last=100, total_hops=190, block=1000):
        """Stream samples whose value is their own index through the real Listener loop."""
        events, listener = [], None
        gap = 31
        end_at = last if reason == 'segment_limit' else last + gap

        def post(event):
            events.append(event)
            if event['kind'] in ('sound', 'error'):
                listener.stop_event.set()

        class Loc:
            def calibrate(self, _): pass
            def stft(self, frame): return [int(round(float(frame[-1, 0]))) + 1]  # samples processed

        class Script:
            def __init__(self, _loc, **_settings): self.quiet, self.gap = gap, gap
            def push(self, processed):
                k = processed // HOP
                self.quiet = 0 if first <= k <= last else self.quiet + 1
                if k == end_at:
                    return 'end', {'seconds': (last - first + 1) * HOP / FS, 'direction': np.array([1., 0., 0.]),
                                   'start_sample': first * HOP - N_FFT, 'end_sample': last * HOP,
                                   'evidence_start_sample': (last - 60) * HOP - N_FFT, 'evidence_end_sample': last * HOP,
                                   'final_reason': reason, 'segment_seconds': (last - first + 1) * HOP / FS}
                return None

        raw = np.repeat(np.arange(total_hops * HOP, dtype=np.float32)[:, None], 6, axis=1)
        bounds = list(range(block, len(raw), block)) + [len(raw)]

        class Stream:
            def __init__(self, callback, **_): self.callback = callback
            def __enter__(self):
                start = 0
                for stop in bounds:  # callback blocks are NOT aligned with the processing hop
                    self.callback(raw[start:stop], stop - start, None, None)
                    start = stop
                return self
            def __exit__(self, *_): pass

        listener = arm_follow.Listener(post, queue_blocks=len(bounds) + 1)  # every block is queued up front
        with mock.patch.object(arm_follow, 'find_array', return_value=0), \
                mock.patch.object(arm_follow, 'raw_channels', return_value=[2, 3, 4, 5]), \
                mock.patch.object(arm_follow, 'Localizer', Loc), \
                mock.patch.object(arm_follow, 'Tracker', Script), \
                mock.patch.object(arm_follow, 'record', return_value=np.zeros((512, 6), np.int32)), \
                mock.patch.object(arm_follow.sd, 'InputStream', Stream), \
                mock.patch.object(listener, '_capture_time', side_effect=[100 + b / FS for b in bounds]), \
                contextlib.redirect_stdout(io.StringIO()):
            listener.run()
        self.assertIsNone(listener.error)
        return next(e for e in events if e['kind'] == 'sound'), first, last, end_at

    @staticmethod
    def samples(wav_data):
        with wave.open(io.BytesIO(wav_data), 'rb') as wav:
            return np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2').astype(float)

    def test_clip_is_cut_by_sample_index_with_attack_and_decay(self):
        event, first, last, _ = self.run_listener('quiet')
        start, end = first * HOP - N_FFT, last * HOP
        want_start = start - int(arm_follow.CLIP_BEFORE_S * FS)
        want_end = end + int(arm_follow.CLIP_AFTER_S * FS)
        self.assertAlmostEqual(event['observed_at'], 100 + end / FS)
        self.assertAlmostEqual(event['sound_ended_at'], event['observed_at'])
        self.assertAlmostEqual(event['sound_started_at'], 100 + start / FS)
        self.assertAlmostEqual(event['clip_start_at'], 100 + want_start / FS)
        self.assertAlmostEqual(event['clip_end_at'], 100 + want_end / FS)
        self.assertAlmostEqual(event['clip_seconds'], (want_end - want_start) / FS)
        self.assertAlmostEqual(event['evidence_ended_at'], event['observed_at'])
        self.assertTrue(event['audio_complete'])
        self.assertEqual(event['final_reason'], 'quiet')
        x = self.samples(event['wav'])  # value == stream index, peak-normalized to 0.7
        self.assertEqual(len(x), want_end - want_start)
        self.assertAlmostEqual(x[0] / x[-1], want_start / (want_end - 1), places=3)
        self.assertEqual(len(self.samples(event['speech_wav'])), want_end - want_start)
        self.assertGreater(event['level']['rms_dbfs'], 80)  # raw level, measured before normalizing

    def test_capped_part_has_no_fictional_tail(self):
        event, _, last, _ = self.run_listener('segment_limit')
        self.assertEqual(event['final_reason'], 'segment_limit')
        self.assertAlmostEqual(event['clip_end_at'], 100 + last * HOP / FS)  # nothing after the cut
        self.assertTrue(event['audio_complete'])

    def test_clip_never_reaches_past_the_ring_buffer(self):
        event, first, last, _ = self.run_listener('quiet', first=40, last=1000, total_hops=1100, block=1024)
        self.assertLessEqual(event['clip_seconds'], arm_follow.CLIP_MAX_S + 1e-9)
        self.assertAlmostEqual(event['clip_end_at'], 100 + (last * HOP + int(arm_follow.CLIP_AFTER_S * FS)) / FS)


if __name__ == '__main__':
    unittest.main()
