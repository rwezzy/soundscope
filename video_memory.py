"""Video memory: the last few minutes of camera frames, and a short clip kept for every remembered sound.

A search can then rewind to the moment a sound happened ("when did my phone ring?"): the viewer
plays the clip from a few seconds before the sound to a few seconds after, with the spot the
microphones picked highlighted. Clips stay on this computer (recordings/clips/, git-ignored).

A clip file (<record id>.sclip) is one JSON header line followed by the JPEG frames back to back;
frames are stored as captured, so saving never re-encodes video.
"""
import bisect
import collections
import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np


class Clip:
    """A sound's video: JPEG frames with their wall-clock capture times."""

    def __init__(self, record_id, onset, scale, times, jpegs):
        if not times or len(times) != len(jpegs):
            raise ValueError('a clip needs at least one frame and one time per frame')
        self.record_id, self.onset, self.scale = record_id, float(onset), float(scale)
        self.times, self.jpegs = [float(t) for t in times], list(jpegs)
        self._cache = (None, None)

    @property
    def start(self):
        return self.times[0]

    @property
    def duration(self):
        return max(1e-3, self.times[-1] - self.times[0])

    @property
    def onset_offset(self):
        """Seconds from the clip's first frame to the sound's onset."""
        return min(max(0.0, self.onset - self.start), self.duration)

    def index_at(self, offset):
        return max(0, bisect.bisect_right(self.times, self.start + offset) - 1)

    def frame_at(self, offset):
        """(BGR frame, wall time) shown `offset` seconds into the clip."""
        i = self.index_at(offset)
        if self._cache[0] != i:
            image = cv2.imdecode(np.frombuffer(self.jpegs[i], np.uint8), cv2.IMREAD_COLOR)
            self._cache = (i, image)
        return self._cache[1], self.times[i]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        header = {'id': self.record_id, 'onset': self.onset, 'scale': self.scale,
                  'times': [round(t, 3) for t in self.times], 'sizes': [len(b) for b in self.jpegs]}
        tmp = path.with_suffix('.tmp')
        with open(tmp, 'wb') as fh:
            fh.write(json.dumps(header).encode() + b'\n')
            for jpeg in self.jpegs:
                fh.write(jpeg)
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path):
        data = Path(path).read_bytes()
        head, _, body = data.partition(b'\n')
        header = json.loads(head)
        jpegs, at = [], 0
        for size in header['sizes']:
            jpegs.append(body[at:at + size])
            at += size
        return cls(header['id'], header['onset'], header['scale'], header['times'], jpegs)


class VideoMemory:
    """Rolling JPEG buffer of the camera, plus one saved clip per remembered sound.

    add() keeps a frame at most `fps` times a second for `keep_s` seconds. mark() asks for a clip of
    a sound: once its last second has been captured (`post_s` after the onset), a background
    thread saves `pre_s` before to `post_s` after the onset. The newest `max_clips` clips are kept.
    """

    def __init__(self, folder, fps=8.0, width=800, quality=72, keep_s=240.0, pre_s=3.0, post_s=5.0,
                 max_clips=200, clock=time.time):
        self.folder = Path(folder)
        self.fps, self.width, self.quality = fps, width, quality
        self.keep_s, self.pre_s, self.post_s, self.max_clips = keep_s, pre_s, post_s, max_clips
        self.clock = clock
        self.frames = collections.deque()   # (wall time, jpeg bytes, scale)
        self.pending = {}                   # record id -> onset wall time
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None

    def add(self, now, frame):
        """Keep this frame if it is time for the next one. Returns True when kept."""
        with self.lock:
            if self.frames and now - self.frames[-1][0] < 1.0 / self.fps - 1e-6:
                return False
        scale = min(1.0, self.width / frame.shape[1])
        small = (cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)),
                            interpolation=cv2.INTER_AREA) if scale < 1 else frame)
        ok, buf = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return False
        with self.lock:
            self.frames.append((now, buf.tobytes(), scale))
            while self.frames and now - self.frames[0][0] > self.keep_s:
                self.frames.popleft()
        return True

    def mark(self, record_id, onset):
        with self.lock:
            self.pending[record_id] = float(onset)

    def _slice(self, t0, t1):
        return [f for f in self.frames if t0 <= f[0] <= t1]

    def flush(self, now=None, force=False):
        """Save the clips whose window has passed (all pending ones with force). Returns saved ids."""
        now = self.clock() if now is None else now
        with self.lock:
            ready = [(rid, t) for rid, t in self.pending.items() if force or now >= t + self.post_s]
            for rid, _ in ready:
                del self.pending[rid]
            jobs = [(rid, t, self._slice(t - self.pre_s, t + self.post_s)) for rid, t in ready]
        saved = []
        for rid, onset, frames in jobs:
            if not frames:
                continue
            Clip(rid, onset, frames[0][2], [f[0] for f in frames], [f[1] for f in frames]).save(self.path(rid))
            saved.append(rid)
        if saved:
            self._prune()
        return saved

    def path(self, record_id):
        return self.folder / f'{record_id}.sclip'

    def _prune(self):
        clips = sorted(self.folder.glob('*.sclip'), key=lambda p: p.stat().st_mtime)
        for old in clips[:max(0, len(clips) - self.max_clips)]:
            try:
                old.unlink()
            except OSError:
                pass

    def clip(self, record_id, onset=None):
        """The sound's Clip: its saved file, or (for a sound too recent to be saved) the live buffer."""
        path = self.path(record_id)
        if path.exists():
            try:
                return Clip.load(path)
            except (OSError, ValueError, KeyError):
                pass
        if onset is None:
            return None
        with self.lock:
            frames = self._slice(onset - self.pre_s, onset + self.post_s)
        if not frames:
            return None
        return Clip(record_id, onset, frames[0][2], [f[0] for f in frames], [f[1] for f in frames])

    def start(self):
        """Save clips in the background, every half second."""
        def loop():
            while not self.stop_event.wait(0.5):
                try:
                    self.flush()
                except OSError as exc:
                    print(f'Video memory warning: {exc}', flush=True)
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()
        return self

    def stop(self):
        """Save every pending clip with the frames there are, and stop the background thread."""
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        try:
            self.flush(force=True)
        except OSError as exc:
            print(f'Video memory warning: {exc}', flush=True)
