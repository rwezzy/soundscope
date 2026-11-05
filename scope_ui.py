"""Hardware-free OpenCV dashboard for SoundScope.

The camera is native resolution by default, or uniformly fitted when a viewport
is supplied. Mouse coordinates must pass through ``canvas_to_frame`` with the
same viewport; ``camera_rect`` describes the image bounds excluding letterbox.
Acoustic support is a region of agreement, never an object identification or a
confidence percentage.  Depth describes a candidate visible surface only.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
import os
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# All colors are BGR. A restrained palette keeps camera detail readable.
BG = (18, 15, 12)
PANEL = (29, 25, 21)
PANEL2 = (40, 34, 29)
LINE = (57, 49, 41)
TEXT = (240, 235, 228)
MUTED = (154, 143, 127)
DIM = (104, 96, 86)
CYAN = (220, 207, 75)
AMBER = (91, 187, 244)
GRAY = (143, 137, 126)
ALERT = (80, 80, 240)
DEFAULT_EXPIRY = 1.2


@dataclass(frozen=True)
class _Layout:
    scale: float
    main_width: int
    width: int
    height: int
    camera: tuple
    sidebar_x: int
    sidebar_width: int
    camera_area_height: int
    note_y: int
    note_height: int
    compact: bool


def _layout(frame_shape, viewport_size=None):
    h, w = (int(n) for n in frame_shape[:2])
    if h <= 0 or w <= 0:
        raise ValueError('frame must have positive width and height')
    if viewport_size is not None:
        width, height = (int(n) for n in viewport_size)
        if width < 320 or height < 240:
            raise ValueError('viewport_size must be at least 320 x 240 pixels')
        s = min(1.25, width / 1000.0, height / 754.0)
        px = lambda value: int(round(value * s))
        main_width = width - px(384)
        note_y = height - px(158)
        area_height = note_y - px(16) - px(128)
        factor = min(main_width / w, area_height / h)
        fitted_w, fitted_h = max(1, int(round(w * factor))), max(1, int(round(h * factor)))
        camera = (px(24) + (main_width - fitted_w) // 2,
                  px(128) + (area_height - fitted_h) // 2, fitted_w, fitted_h)
        return _Layout(s, main_width, width, height, camera,
                       main_width + px(48), px(312), area_height, note_y, px(72), True)
    s = max(1.0, min(1.5, w / 1280.0))
    px = lambda value: int(round(value * s))
    main_width = max(w, px(520))
    return _Layout(s, main_width, main_width + px(384), max(px(754), h + px(348)),
                   (px(24) + (main_width - w) // 2, px(128), w, h),
                   main_width + px(48), px(312), h, px(128) + h + px(24), px(94), False)


def camera_rect(frame_shape, viewport_size=None):
    """Return displayed camera (x, y, width, height), excluding all letterboxing.

    Pass the same ``viewport_size=(width, height)`` used by ``render``. Without a
    viewport the camera is native resolution; with one it is uniformly fitted.
    """
    return _layout(frame_shape, viewport_size).camera


def canvas_to_frame(x, y, frame_shape, viewport_size=None):
    """Map a canvas point to an integer camera pixel, or None outside the image."""
    left, top, width, height = camera_rect(frame_shape, viewport_size)
    if left <= x < left + width and top <= y < top + height:
        return (min(frame_shape[1] - 1, int((x - left) * frame_shape[1] / width)),
                min(frame_shape[0] - 1, int((y - top) * frame_shape[0] / height)))
    return None


def camera_rgb_crop(canvas, frame_shape, viewport_size=None):
    """Copy the displayed camera viewport as RGB, useful for previews and QA."""
    x, y, w, h = camera_rect(frame_shape, viewport_size)
    return cv2.cvtColor(canvas[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)


def _number(value, default=None):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (ValueError, TypeError, OverflowError):
        return default


def _clean(value):
    return str(value).replace('\r', ' ').replace('\n', ' ')


# Text is drawn with a real typeface (Segoe UI on Windows, DejaVu elsewhere) through PIL, cached
# per string; OpenCV's Hershey font is only a fallback when no font file is found.
_FONT_DIRS = (os.path.join(os.environ.get('WINDIR', r'C:\Windows'), 'Fonts'), '/usr/share/fonts/truetype/dejavu',
              '/Library/Fonts', '/System/Library/Fonts/Supplemental')
_FACES = {False: ('segoeui.ttf', 'DejaVuSans.ttf', 'Arial.ttf', 'arial.ttf'),
          True: ('seguisb.ttf', 'DejaVuSans-Bold.ttf', 'Arial Bold.ttf', 'arialbd.ttf')}


@lru_cache(maxsize=64)
def _font(px, bold):
    for name in _FACES[bool(bold)]:
        for folder in _FONT_DIRS:
            path = os.path.join(folder, name)
            if os.path.exists(path):
                try:
                    return ImageFont.truetype(path, px)
                except OSError:
                    continue
    return None


def _px(scale):
    return max(8, int(round(scale * 32)))


@lru_cache(maxsize=2048)
def _glyphs(text, px, bold):
    """An anti-aliased coverage mask of the text and the row of its baseline."""
    font = _font(px, bold)
    ascent, descent = font.getmetrics()
    width = int(math.ceil(font.getlength(text))) + 4
    image = Image.new('L', (max(1, width), ascent + descent + 4), 0)
    ImageDraw.Draw(image).text((2, 2), text, font=font, fill=255)
    return np.asarray(image), ascent + 2


def _width(text, scale, bold=False):
    text = _clean(text)
    font = _font(_px(scale), bold)
    if font is None:
        return cv2.getTextSize(text.encode('ascii', 'replace').decode('ascii'), cv2.FONT_HERSHEY_SIMPLEX,
                               scale, 2 if bold else 1)[0][0]
    return int(math.ceil(font.getlength(text)))


def _text(img, text, x, y, scale=0.5, color=TEXT, thickness=1):
    """Draw text with its baseline at y (like cv2.putText). thickness >= 2 means semibold."""
    text = _clean(text)
    if not text:
        return
    bold = thickness >= 2
    font = _font(_px(scale), bold)
    if font is None:
        cv2.putText(img, text.encode('ascii', 'replace').decode('ascii'), (int(x), int(y)),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
        return
    mask, base = _glyphs(text, _px(scale), bold)
    x0, y0 = int(x) - 2, int(y) - base
    h, w = mask.shape
    ix0, iy0, ix1, iy1 = max(0, x0), max(0, y0), min(img.shape[1], x0 + w), min(img.shape[0], y0 + h)
    if ix1 <= ix0 or iy1 <= iy0:
        return
    a = mask[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0].astype(np.float32)[..., None] / 255.0
    roi = img[iy0:iy1, ix0:ix1]
    roi[:] = (roi * (1 - a) + np.asarray(color, np.float32) * a + 0.5).astype(np.uint8)


def _fit(text, width, scale, bold=False):
    text = _clean(text)
    if _width(text, scale, bold) <= width:
        return text
    lo, hi = 0, len(text)
    while lo < hi:  # longest prefix that fits with an ellipsis
        mid = (lo + hi + 1) // 2
        if _width(text[:mid].rstrip() + '\u2026', scale, bold) <= width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + '\u2026' if lo else ''


def _wrap(text, width, scale, limit=3):
    words = _clean(text).split()
    lines, line = [], ''
    for word in words:
        proposed = f'{line} {word}'.strip()
        if line and _width(proposed, scale) > width:
            lines.append(line)
            line = word
        else:
            line = proposed
    if line:
        lines.append(line)
    if len(lines) > limit:
        lines = lines[:limit]
        lines[-1] = _fit(lines[-1] + ' \u2026\u2026', width, scale)
    return [_fit(line, width, scale) for line in lines]


def _round_rect(img, rect, color, radius=10, thickness=-1):
    x, y, w, h = map(int, rect)
    r = max(1, min(int(radius), w // 2, h // 2))
    if thickness != -1:
        cv2.rectangle(img, (x + r, y), (x + w - r, y), color, thickness, cv2.LINE_AA)
        cv2.rectangle(img, (x + r, y + h), (x + w - r, y + h), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x, y + r), (x, y + h - r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x + w, y + r), (x + w, y + h - r), color, thickness, cv2.LINE_AA)
        for center, angle in (((x + r, y + r), 180), ((x + w - r, y + r), 270),
                              ((x + w - r, y + h - r), 0), ((x + r, y + h - r), 90)):
            cv2.ellipse(img, center, (r, r), 0, angle, angle + 90, color, thickness, cv2.LINE_AA)
        return
    cv2.rectangle(img, (x + r, y), (x + w - r, y + h), color, -1)
    cv2.rectangle(img, (x, y + r), (x + w, y + h - r), color, -1)
    for cx, cy in ((x + r, y + r), (x + w - r, y + r), (x + r, y + h - r), (x + w - r, y + h - r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


def _state(view, now):
    if not view:
        return 'LISTENING', 'Make a sound in the camera field.', None, DEFAULT_EXPIRY
    timestamp = _number(view.get('time'), now)
    age = max(0.0, now - timestamp)
    expiry = max(0.0, _number(view.get('expires_after'), DEFAULT_EXPIRY))
    if view.get('hold'):  # a found target stays until the next command
        expiry = max(expiry, age + 1.0)
    if age > expiry:
        return 'STALE', 'Last estimate expired. Waiting for a fresh sound.', age, expiry
    quality = view.get('quality') or {}
    state = str(quality.get('state', '')).upper()
    if state not in ('CANDIDATE', 'AMBIGUOUS', 'WEAK'):
        state = 'AMBIGUOUS' if any(k in view for k in ('scores', 'spot', 'off_screen')) else 'WEAK'
    defaults = {
        'CANDIDATE': 'A region agrees with the acoustic evidence.',
        'AMBIGUOUS': 'Several positions fit. The source is unresolved.',
        'WEAK': 'Too little acoustic evidence to place the sound.',
    }
    if view.get('rejected'):
        return 'WEAK', 'The sound did not match the requested target.', age, expiry
    return state, quality.get('reason') or defaults[state], age, expiry


def _support(view, shape):
    """Relative score strength and support, without assuming calibrated confidence."""
    scores = view.get('scores')
    try:
        scores = np.asarray(scores, dtype=np.float32)
    except (ValueError, TypeError):
        return None, None
    if scores.ndim != 2 or not scores.size or not np.isfinite(scores).any():
        return None, None
    valid = np.isfinite(scores)
    floor, peak = float(np.min(scores[valid])), float(np.max(scores[valid]))
    spread = peak - floor
    relative = np.zeros(scores.shape, np.float32)
    nonflat = spread > max(1e-9, 1e-6 * max(abs(floor), abs(peak)))
    if nonflat:
        relative[valid] = np.clip((scores[valid] - floor) / spread, 0, 1)
    mask = view.get('support_mask')
    if mask is not None:
        mask = np.asarray(mask)
        mask = mask.astype(bool) & valid if mask.shape == scores.shape else None
    if mask is None:
        mask = (relative >= 0.8) & valid if nonflat else np.zeros(scores.shape, bool)
    h, w = shape[:2]
    support = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    strength = cv2.resize(relative, (w, h), interpolation=cv2.INTER_LINEAR)
    if not valid.all():
        strength *= cv2.resize(valid.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    return strength, support


@lru_cache(maxsize=2)
def _heat_tables(weak):
    """Premultiplied BGR heat and camera retention, computed at 256 levels.

    OpenCV applies these tiny tables with native byte operations. Computing the
    same color/alpha expressions on full-frame NumPy RGB arrays dominated the
    live loop; byte blending preserves the gradient within rounding precision.
    """
    level = np.linspace(0, 1, 256, dtype=np.float32)
    alpha = (0.40 if weak else 0.44) * level ** 1.2
    blend = np.clip((level - 0.25) / 0.75, 0, 1)[:, None]
    color = np.asarray(CYAN, np.float32) * (1 - blend) + np.asarray(AMBER, np.float32) * blend
    retention = np.rint((1 - alpha) * 255).astype(np.uint8)
    contribution = np.rint(color * alpha[:, None]).astype(np.uint8).reshape(256, 1, 3)
    return retention, contribution


def _brackets(img, bounds, color, scale):
    x, y, w, h = bounds
    pad = int(round(7 * scale))
    x0, x1 = max(2, x - pad), min(img.shape[1] - 3, x + w + pad)
    y0, y1 = max(2, y - pad), min(img.shape[0] - 3, y + h + pad)
    length = max(4, min(int(19 * scale), (x1 - x0) // 3, (y1 - y0) // 3))
    for cx, cy, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(img, (cx, cy), (cx + dx * length, cy), color, 2, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * length), color, 2, cv2.LINE_AA)


def _camera_overlay(image, view, state, heatmap, diagnostics, scale):
    if state in ('STALE', 'LISTENING'):
        return
    color = CYAN if state == 'CANDIDATE' else AMBER
    strength, support = _support(view, image.shape)
    # Display the actual graded score field even if quality gates reject a lock.
    # The support mask controls candidate contours, never visibility of evidence.
    # A zero/flat/invalid field has no heat; nonflat values are relative SRP, not
    # probability. Strongest heat retains at least 56% of the camera image.
    if heatmap and strength is not None and cv2.minMaxLoc(strength)[1] > 0:
        retention_table, heat_table = _heat_tables(state == 'WEAK')
        level = cv2.convertScaleAbs(strength, alpha=255)
        retention = cv2.cvtColor(cv2.LUT(level, retention_table), cv2.COLOR_GRAY2BGR)
        heat = cv2.applyColorMap(level, heat_table)
        cv2.multiply(image, retention, scale=1 / 255.0, dst=image)
        cv2.add(image, heat, dst=image)
    # Weak or semantically rejected estimates can show evidence, never a precise
    # point, direction arrow, support boundary, or depth-object outline.
    if state not in ('CANDIDATE', 'AMBIGUOUS'):
        return
    offscreen = view.get('off_screen')
    if offscreen:
        try:
            edge, _ = offscreen
            h, w = image.shape[:2]
            inset = min(int(28 * scale), w // 4, h // 4)
            tips = {'left': (inset, h // 2), 'right': (w - inset - 1, h // 2),
                    'above': (w // 2, inset), 'below': (w // 2, h - inset - 1)}
            tip = tips.get(edge)
            if tip:
                tail = (tip[0] + (w // 2 - tip[0]) // 4, tip[1] + (h // 2 - tip[1]) // 4)
                cv2.arrowedLine(image, tail, tip, color, max(1, int(2 * scale)), cv2.LINE_AA, tipLength=0.3)
        except (TypeError, ValueError):
            pass
        return
    if support is None or not np.any(support):
        return
    contours, _ = cv2.findContours(support, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= 4]
    lines = image.copy()
    cv2.drawContours(lines, contours, -1, color, max(1, int(scale)), cv2.LINE_AA)
    cv2.addWeighted(lines, 0.7, image, 0.3, 0, dst=image)
    # Brackets enclose the entire acoustic support, not a supposedly exact spot.
    # Broad/multiple regions retain their actual uncertainty contours.
    if state == 'CANDIDATE' and np.mean(support) < 0.35 and len(contours) == 1:
        _brackets(image, cv2.boundingRect(contours[0]), color, scale)
    if diagnostics and view.get('contour') is not None:
        try:
            contour = np.asarray(view['contour'], np.int32).reshape(-1, 1, 2)
            cv2.drawContours(image, [contour], -1, GRAY, 1, cv2.LINE_AA)
        except (ValueError, TypeError):
            pass


def _sam_outline(image, view, scale):
    """SAM 3.1's outline of the object at the acoustic spot (a point prompt, never a search)."""
    polygons = view.get('sam_outline') or ()
    for poly in polygons:
        try:
            pts = np.asarray(poly, np.int32).reshape(-1, 1, 2)
        except (ValueError, TypeError):
            continue
        glow = image.copy()
        cv2.polylines(glow, [pts], True, CYAN, max(2, int(4 * scale)), cv2.LINE_AA)
        cv2.addWeighted(glow, 0.45, image, 0.55, 0, dst=image)
        cv2.polylines(image, [pts], True, TEXT, max(1, int(scale)), cv2.LINE_AA)


def _alert_banner(image, text):
    """A wide red bar across the top of the picture, readable from across a room."""
    h, w = image.shape[:2]
    bar = max(40, h // 9)
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (w - 1, bar), ALERT, -1)
    cv2.addWeighted(overlay, 0.9, image, 0.1, 0, dst=image)
    size = 0.6 * bar / 48
    text = _fit(text, w - 32, size, True)
    _text(image, text, (w - _width(text, size, True)) // 2, int(bar * 0.68), size, (255, 255, 255), 2)


def _captions(image, captions, scale):
    """Caption bubbles near the pixel each sound came from (bottom center when off screen)."""
    h, w = image.shape[:2]
    placed = []  # boxes already drawn: a new caption moves up (or down) until it covers none
    for cap in captions or ():
        text = _clean(cap.get('text', ''))[:160]
        if not text:
            continue
        size = 0.48 * max(0.6, scale)
        lines = _wrap(text, int(w * 0.5), size, 2)
        line_h = int(23 * max(0.6, scale))
        box_w = max(_width(line, size) for line in lines) + int(26 * max(0.6, scale))
        box_h = line_h * len(lines) + int(12 * max(0.6, scale))
        pixel = cap.get('pixel')
        if pixel is not None:
            u, v = int(pixel[0]), int(pixel[1])
            x, y = u - box_w // 2, v - box_h - int(30 * scale)
        else:
            x, y = (w - box_w) // 2, h - box_h - 12
        x, y = int(np.clip(x, 4, max(4, w - box_w - 4))), int(np.clip(y, 4, max(4, h - box_h - 4)))
        for _ in range(12):
            hit = next((b for b in placed if x < b[0] + b[2] + 6 and b[0] < x + box_w + 6
                        and y < b[1] + b[3] + 6 and b[1] < y + box_h + 6), None)
            if hit is None:
                break
            y = hit[1] - box_h - 6 if hit[1] - box_h - 6 >= 4 else hit[1] + hit[3] + 6
            y = int(np.clip(y, 4, max(4, h - box_h - 4)))
        placed.append((x, y, box_w, box_h))
        overlay = image.copy()
        _round_rect(overlay, (x, y, box_w, box_h), PANEL, 9)
        cv2.addWeighted(overlay, 0.86, image, 0.14, 0, dst=image)
        accent = {'speech': CYAN, 'alert': ALERT, 'recall': TEXT}.get(cap.get('kind'), AMBER)
        cv2.line(image, (x + 4, y + 6), (x + 4, y + box_h - 6), accent, 2, cv2.LINE_AA)
        for i, line in enumerate(lines):
            _text(image, line, x + int(14 * max(0.6, scale)), y + int(8 * max(0.6, scale)) + line_h * (i + 1) - 6,
                  size, TEXT)
        if pixel is not None:
            cv2.circle(image, (int(np.clip(pixel[0], 0, w - 1)), int(np.clip(pixel[1], 0, h - 1))), 3, accent, -1,
                       cv2.LINE_AA)


def _sparkline(img, view, rect, color):
    """A real horizontal profile of the relative score map, not decorative audio."""
    strength, _ = _support(view, (24, max(2, rect[2])))
    if strength is None:
        return
    x, y, w, h = rect
    profile = strength.max(axis=0)
    pts = np.column_stack((np.arange(len(profile)) + x, y + h - profile * h)).astype(np.int32)
    cv2.line(img, (x, y + h), (x + w, y + h), LINE, 1)
    cv2.polylines(img, [pts], False, color, 1, cv2.LINE_AA)


def _side_words(azimuth):
    """Plain direction words for a camera azimuth (+ = right)."""
    if azimuth is None:
        return ''
    a = float(azimuth)
    if abs(a) < 10:
        return 'straight ahead'
    side = 'right' if a > 0 else 'left'
    if abs(a) > 100:
        return f'behind you, {side}'
    return f"{'slightly ' if abs(a) < 28 else ''}to the {side}"


def _view_azimuth(view):
    """Azimuth (degrees, + = right) of the spot a live view picked, or None."""
    off = view.get('off_screen')
    if off:
        try:
            edge, angle = off
            angle = abs(float(angle))
            return -angle if edge == 'left' else angle if edge == 'right' else None
        except (TypeError, ValueError):
            return None
    try:
        p = np.asarray(view.get('point'), float)
        if p.shape == (3,) and np.isfinite(p).all() and p[2] > 0:
            return math.degrees(math.atan2(p[0], p[2]))
    except (TypeError, ValueError):
        pass
    return None


def _compass(img, center, r, recent_az, live_az, live_color):
    """Top-down dial: the camera at the center looking up, its field of view, recent sounds (dots,
    newest brightest) and the live sound (arrow). Shows sounds beside or behind the picture too."""
    cx, cy = center
    overlay = img.copy()
    cv2.ellipse(overlay, (cx, cy), (r, r), -90, -43, 43, PANEL2, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, dst=img)
    cv2.circle(img, (cx, cy), r, LINE, 1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), max(2, r // 2), LINE, 1, cv2.LINE_AA)
    k = max(3, r // 9)
    cv2.fillConvexPoly(img, np.array([[cx, cy - k - 2], [cx - k, cy + k], [cx + k, cy + k]], np.int32), MUTED,
                       cv2.LINE_AA)
    for i, az in enumerate(recent_az):
        if az is None:
            continue
        a = math.radians(float(az))
        shade = max(0.25, 1 - i * 0.17)
        col = tuple(int(c * shade + b * (1 - shade)) for c, b in zip(TEXT, PANEL))
        cv2.circle(img, (int(cx + r * 0.8 * math.sin(a)), int(cy - r * 0.8 * math.cos(a))), max(2, r // 14), col, -1,
                   cv2.LINE_AA)
    if live_az is not None:
        a = math.radians(float(live_az))
        tip = (int(cx + r * 0.95 * math.sin(a)), int(cy - r * 0.95 * math.cos(a)))
        cv2.arrowedLine(img, (cx, cy), tip, live_color, max(2, r // 18), cv2.LINE_AA, tipLength=0.25)


def _pill(img, text, cx, top, scale, color=TEXT, fill=PANEL):
    tw = _width(text, scale, True)
    pad = int(12 * scale / 0.45)
    hh = int(28 * scale / 0.45)
    x = int(np.clip(cx - (tw + 2 * pad) // 2, 4, max(4, img.shape[1] - tw - 2 * pad - 4)))
    top = int(np.clip(top, 4, max(4, img.shape[0] - hh - 4)))
    overlay = img.copy()
    _round_rect(overlay, (x, top, tw + 2 * pad, hh), fill, hh // 2)
    cv2.addWeighted(overlay, 0.88, img, 0.12, 0, dst=img)
    _text(img, text, x + pad, top + int(hh * 0.7), scale, color, 2)


def _replay_overlay(image, info, scale):
    """Rewind: banner, the spot (and SAM's outline) once the sound starts, and a timeline scrubber."""
    h, w = image.shape[:2]
    sc = max(0.6, scale)
    band = min(h // 3, int(78 * sc))
    grad = np.linspace(0.8, 0.0, band, dtype=np.float32)[:, None, None]
    image[:band] = (image[:band].astype(np.float32) * (1 - grad) + np.asarray(BG, np.float32) * grad).astype(np.uint8)
    x = int(18 * sc)
    chip_w = _width('REWIND', 0.4 * sc, True) + int(46 * sc)
    _round_rect(image, (x, int(16 * sc), chip_w, int(30 * sc)), AMBER, int(8 * sc))
    ty, s6 = int(31 * sc), max(3, int(6 * sc))
    for j in range(2):
        ox = x + int(10 * sc) + j * int(9 * sc)
        cv2.fillConvexPoly(image, np.array([[ox, ty], [ox + s6 + 2, ty - s6], [ox + s6 + 2, ty + s6]], np.int32), BG,
                           cv2.LINE_AA)
    _text(image, 'REWIND', x + int(33 * sc), int(37 * sc), 0.4 * sc, BG, 2)
    tx = x + chip_w + int(14 * sc)
    _text(image, _fit(info.get('title') or 'Sound', w * 0.5, 0.62 * sc, True), tx, int(39 * sc), 0.62 * sc, TEXT, 2)
    meta = '  ·  '.join(str(b) for b in (info.get('when'), info.get('ago'), info.get('where')) if b)
    _text(image, _fit(meta, w * 0.62, 0.4 * sc), tx, int(63 * sc), 0.4 * sc, MUTED)
    if (info.get('count') or 1) > 1:
        nav = f"{(info.get('index') or 0) + 1} / {info['count']}   Tab: next"
        _text(image, nav, w - _width(nav, 0.38 * sc) - int(18 * sc), int(37 * sc), 0.38 * sc, MUTED)
    offset, onset = float(info.get('offset') or 0.0), float(info.get('onset') or 0.0)
    since = offset - onset
    pixel = info.get('pixel')
    if pixel is not None:
        try:
            u, v = int(pixel[0]), int(pixel[1])
        except (TypeError, ValueError, IndexError):
            u = v = None
        if u is not None:
            half = int(46 * sc)
            if since >= -0.1:
                if info.get('outline'):
                    _sam_outline(image, {'sam_outline': info['outline']}, scale)
                _brackets(image, (u - half, v - half, 2 * half, 2 * half), CYAN, sc)
                if since < 1.4:
                    k = max(0.0, since) / 1.4
                    cv2.circle(image, (u, v), int(half * (0.7 + 1.9 * k)), CYAN, max(1, int(4 * sc * (1 - k))),
                               cv2.LINE_AA)
                label = str(info.get('title') or 'sound')
                if info.get('distance_m'):
                    label += f"  ·  {float(info['distance_m']):.1f} m"
                pill_h = int(28 * 0.44 * sc / 0.45)
                top = v + half + int(12 * sc)
                if top + pill_h > h - int(60 * sc):  # near the bottom: above the spot, clear of the timeline
                    top = v - half - int(12 * sc) - pill_h
                _pill(image, _fit(label, w * 0.6, 0.44 * sc, True), u, top, 0.44 * sc, CYAN)
            else:
                cv2.circle(image, (u, v), half, DIM, 1, cv2.LINE_AA)
    if info.get('speech') and since >= 0:
        _captions(image, [{'text': info['speech'], 'pixel': pixel, 'kind': 'speech'}], scale)
    yb = h - int(24 * sc)
    x0, x1 = int(24 * sc), w - int(24 * sc)
    dur = max(1e-3, float(info.get('duration') or 1.0))
    thick = max(2, int(3 * sc))
    cv2.line(image, (x0, yb), (x1, yb), LINE, thick, cv2.LINE_AA)
    head = x0 + int((x1 - x0) * min(1.0, max(0.0, offset / dur)))
    cv2.line(image, (x0, yb), (head, yb), TEXT, thick, cv2.LINE_AA)
    mark = x0 + int((x1 - x0) * min(1.0, max(0.0, onset / dur)))
    cv2.line(image, (mark, yb - int(10 * sc)), (mark, yb + int(10 * sc)), AMBER, thick, cv2.LINE_AA)
    _text(image, 'the sound', mark - _width('the sound', 0.36 * sc) // 2, yb - int(15 * sc), 0.36 * sc, AMBER)
    cv2.circle(image, (head, yb), int(6 * sc), TEXT, -1, cv2.LINE_AA)


def _ask_bar(out, rect, s, entry, message, now, calibration_active):
    """The question line: a text field while typing (/ or N), otherwise the latest answer or note."""
    x, y, w, h = rect
    p = lambda value: int(round(value * s))
    mid = y + h // 2
    if entry is not None:
        _round_rect(out, rect, PANEL2, p(12))
        _round_rect(out, rect, CYAN, p(12), 1)
        tag = 'ASK' if entry.get('mode') == 'ask' else 'NAME'
        tw = _width(tag, 0.36 * s, True) + p(20)
        _round_rect(out, (x + p(14), mid - p(13), tw, p(26)), CYAN, p(6))
        _text(out, tag, x + p(24), mid + p(5), 0.36 * s, BG, 2)
        tx = x + p(28) + tw
        typed = _clean(entry.get('text') or '')
        room = w - (tx - x) - p(130)
        if typed:
            shown = typed
            while shown and _width(shown, 0.5 * s) > room:
                shown = shown[1:]
            _text(out, shown, tx, mid + p(7), 0.5 * s, TEXT)
            cursor = tx + _width(shown, 0.5 * s) + p(3)
        else:
            hint = 'when did my phone ring?' if entry.get('mode') == 'ask' else 'my kettle   or   Speaker 1 is Keith'
            _text(out, hint, tx, mid + p(7), 0.5 * s, DIM)
            cursor = tx
        if int(now * 2) % 2 == 0:
            cv2.line(out, (cursor, mid - p(12)), (cursor, mid + p(10)), CYAN, max(1, p(2)))
        keys = 'Enter  ·  Esc'
        _text(out, keys, x + w - p(16) - _width(keys, 0.36 * s), mid + p(5), 0.36 * s, MUTED)
        return
    _round_rect(out, rect, PANEL, p(12))
    hint = '' if calibration_active else '/  ask    V  speak'
    hint_w = _width(hint, 0.36 * s) + p(24) if hint else 0
    if calibration_active:
        _text(out, 'CALIBRATION', x + p(16), y + p(22), 0.34 * s, AMBER, 2)
    lines = _wrap(message, w - p(32) - hint_w, 0.46 * s, 2)
    first = y + (p(44) if calibration_active else (h - (len(lines) - 1) * p(21)) // 2 + p(6))
    for i, line in enumerate(lines):
        _text(out, line, x + p(16), first + i * p(21), 0.46 * s, TEXT)
    if hint:
        _text(out, hint, x + w - p(16) - _width(hint, 0.36 * s), mid + p(5), 0.36 * s, DIM)


RECENT_TOP, RECENT_ROW, RECENT_ROWS = 300, 44, 5


def recent_row_at(x, y, frame_shape, viewport_size=None, count=RECENT_ROWS):
    """Index of the 'Recent sounds' row under a click, or None (same layout as render)."""
    try:
        layout = _layout(frame_shape, viewport_size)
    except (ValueError, TypeError):
        return None
    s = layout.scale
    p = lambda value: int(round(value * s))
    for i in range(min(int(count), RECENT_ROWS)):
        ry = p(RECENT_TOP) + p(40 + i * RECENT_ROW)
        if layout.sidebar_x + p(8) <= x <= layout.sidebar_x + layout.sidebar_width - p(8) and ry <= y <= ry + p(40):
            return i
    return None


def render(frame, view, target, note, *, now=None, fps=None, depth_coverage=None,
           heatmap=True, diagnostics=False, paused=False, calibration_active=False,
           viewport_size=None, status=None, captions=(), outlines=(), alert=None,
           recent=(), replay=None, entry=None, talkers=(), answer=None):
    """Return a BGR dashboard without modifying ``frame`` or ``view``.

    ``now`` and ``view['time']`` use the same monotonic clock. Both final and live
    estimates expire after ``expires_after`` seconds (default 1.2). A caller that
    pauses a snapshot may pass its frozen monotonic time. ``depth_coverage`` is a
    measured fraction in [0, 1]. No fields are interpreted as confidence.
    ``viewport_size=(width, height)`` produces exactly that canvas size and fits
    the camera without stretching. Use this same size for mouse mapping helpers.
    ``status`` is a one-line mode text (voice command, budget); ``captions`` are bubbles
    ({'text', 'pixel' or None, 'kind'}) placed at the pixel each sound came from.
    ``recent``: the last sounds ({'id', 'label', 'when', 'where', 'azimuth', 'alert', 'yours'}),
    newest first. ``replay``: a rewind in progress (Replay.info in scope.py); ``frame`` is then the
    clip frame. ``entry``: {'mode': 'ask'|'name', 'text'} while typing. ``talkers``: (name,
    where, when) per talker.
    """
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError('frame must be a uint8 BGR image with three channels')
    view = view or {}
    now = _number(now, time.monotonic())
    state, reason, age, expiry = _state(view, now)
    layout = _layout(frame.shape, viewport_size)
    s = layout.scale
    p = lambda value: int(round(value * s))
    out = np.empty((layout.height, layout.width, 3), np.uint8)
    out[:] = BG
    color = CYAN if state == 'CANDIDATE' else AMBER if state in ('AMBIGUOUS', 'WEAK') else GRAY
    x, y, w, h = layout.camera
    sx, sw = layout.sidebar_x, layout.sidebar_width
    recent = list(recent or ())
    fix = view.get('fix') or {}
    fresh = state not in ('STALE', 'LISTENING')

    # Brand and status.
    for i, size in enumerate((10, 22, 32, 19, 9)):
        xx = p(26 + i * 6)
        cv2.line(out, (xx, p(38 - size / 2)), (xx, p(38 + size / 2)), CYAN, max(1, p(2)), cv2.LINE_AA)
    _text(out, 'SoundScope', p(70), p(45), 0.8 * s, TEXT, 2)
    _text(out, 'See where sound comes from', p(71), p(66), 0.34 * s, MUTED)
    badge = 'REWIND' if replay else 'PAUSED' if paused else 'LIVE'
    badge_color = AMBER if (replay or paused) else CYAN
    bw = _width(badge, 0.4 * s, True) + p(42)
    bx = layout.width - p(24) - bw
    _round_rect(out, (bx, p(24), bw, p(32)), PANEL, p(16))
    cv2.circle(out, (bx + p(17), p(40)), p(4), badge_color, -1, cv2.LINE_AA)
    _text(out, badge, bx + p(29), p(46), 0.4 * s, badge_color, 2)
    cv2.line(out, (p(24), p(78)), (layout.width - p(24), p(78)), LINE, 1)

    # The card includes letterboxing, while camera_rect names only actual pixels.
    _round_rect(out, (p(16), p(92), layout.main_width + p(16), layout.camera_area_height + p(44)), PANEL, p(12))
    _text(out, 'Rewind' if replay else 'Live view', p(28), p(116), 0.38 * s, MUTED, 2)
    mode = ('Calibration' if calibration_active else '' if replay else 'Heat map off' if not heatmap
            else 'Heat map: weak evidence' if state == 'WEAK' else 'Heat map: relative evidence')
    if mode:
        _text(out, mode, p(24) + layout.main_width - _width(mode, 0.34 * s) - p(6), p(116), 0.34 * s,
              AMBER if calibration_active else DIM)
    camera = frame.copy()
    overlay_scale = frame.shape[1] / 1280.0 * 1.4
    if replay:
        _replay_overlay(camera, replay, overlay_scale)
    else:
        _camera_overlay(camera, view, state, heatmap, diagnostics, s)
        if state not in ('STALE', 'LISTENING'):
            _sam_outline(camera, view, s)
        if outlines:  # SAM outlines of sound sources, kept a few seconds after their sound
            _sam_outline(camera, {'sam_outline': outlines}, s)
        _captions(camera, captions, overlay_scale)
    if alert:
        _alert_banner(camera, alert)
    if (w, h) != (frame.shape[1], frame.shape[0]):
        interpolation = cv2.INTER_AREA if w < frame.shape[1] else cv2.INTER_LINEAR
        camera = cv2.resize(camera, (w, h), interpolation=interpolation)
    out[y:y + h, x:x + w] = camera
    cv2.rectangle(out, (x - 1, y - 1), (x + w, y + h), LINE, 1)

    # Ask bar: typed questions and names, answers and notes. Long messages never cover the scene.
    note_y = layout.note_y
    message = ((replay or {}).get('answer') or note) if replay else (note or (
        'Play a sound, then click its source in the camera field.' if calibration_active
        else 'Listening. Make a sound, or press / to ask about one.'))
    _ask_bar(out, (p(16), note_y, layout.main_width + p(16), layout.note_height), s, entry, message, now,
             calibration_active)

    # Now: what is happening, where (compass), and the surface distance (never called a source distance).
    _round_rect(out, (sx, p(92), sw, p(196)), PANEL, p(12))
    _text(out, 'NOW', sx + p(18), p(116), 0.34 * s, MUTED, 2)
    if replay:
        head, head_color = 'Rewinding', AMBER
    elif state in ('LISTENING', 'STALE'):
        head, head_color = 'Listening', TEXT
    elif state == 'CANDIDATE':
        head, head_color = 'Sound located', CYAN
    elif state == 'AMBIGUOUS':
        head, head_color = 'Sound, spot unsure', AMBER
    else:
        head, head_color = 'Faint sound', AMBER
    _text(out, head, sx + p(18), p(146), 0.58 * s, head_color, 2)
    live_az = None if (replay or state in ('STALE', 'LISTENING', 'WEAK')) else _view_azimuth(view)
    detail = []
    if replay:
        detail = [str(b) for b in (replay.get('when'), replay.get('where')) if b]
    else:
        if live_az is not None:
            detail.append(_side_words(live_az))
        snr = _number(fix.get('snr_db')) if fresh else None
        if snr is not None:
            detail.append(f'{snr:+.0f} dB over the room')
        if state == 'STALE' and age is not None:
            detail.append(f'last sound {age:.0f} s ago')
    for i, line in enumerate(_wrap('  ·  '.join(detail) if detail else reason, sw - p(150), 0.38 * s, 2)):
        _text(out, line, sx + p(18), p(170 + i * 18), 0.38 * s, MUTED)
    distance = None
    if not replay and fresh and state in ('CANDIDATE', 'AMBIGUOUS') and view.get('measured') and not view.get('off_screen'):
        try:
            point = np.asarray(view.get('point'), dtype=float)
            if point.shape == (3,) and np.isfinite(point).all() and point[2] > 0:
                distance = float(np.linalg.norm(point))
        except (ValueError, TypeError):
            pass
    if replay and replay.get('distance_m'):
        distance = _number(replay.get('distance_m'))
    _text(out, 'Surface at the spot', sx + p(18), p(226), 0.36 * s, MUTED)
    _text(out, f'{distance:.2f} m' if distance is not None else '--', sx + p(18), p(253), 0.56 * s,
          TEXT if distance is not None else DIM, 2)
    _text(out, 'Visible surface, not source distance.', sx + p(18), p(275), 0.31 * s, DIM)
    _compass(out, (sx + sw - p(66), p(198)), p(48), [it.get('azimuth') for it in recent],
             live_az if not replay else _number((replay or {}).get('azimuth')), color if not replay else AMBER)

    # Recent sounds: click one to rewind to it.
    top = p(RECENT_TOP)
    card_h = p(52 + RECENT_ROWS * RECENT_ROW)
    _round_rect(out, (sx, top, sw, card_h), PANEL, p(12))
    _text(out, 'RECENT SOUNDS', sx + p(18), top + p(24), 0.34 * s, MUTED, 2)
    if recent:
        tip = 'click to rewind'
        _text(out, tip, sx + sw - p(18) - _width(tip, 0.3 * s), top + p(24), 0.3 * s, DIM)
    else:
        _text(out, 'Nothing yet. Make a sound.', sx + p(18), top + p(66), 0.4 * s, DIM)
    for i, item in enumerate(recent[:RECENT_ROWS]):
        ry = top + p(40 + i * RECENT_ROW)
        if replay is not None and replay.get('id') == item.get('id'):
            _round_rect(out, (sx + p(8), ry, sw - p(16), p(40)), PANEL2, p(8))
        dot = ALERT if item.get('alert') else AMBER if item.get('yours') else CYAN
        cv2.circle(out, (sx + p(21), ry + p(14)), max(2, p(4)), dot, -1, cv2.LINE_AA)
        _text(out, _fit(item.get('label') or 'a sound', sw - p(86), 0.4 * s, True), sx + p(33), ry + p(18),
              0.4 * s, TEXT, 2)
        sub = '  ·  '.join(str(b) for b in (item.get('when'), item.get('where')) if b)
        _text(out, _fit(sub, sw - p(86), 0.32 * s), sx + p(33), ry + p(35), 0.32 * s, MUTED)
        az = _number(item.get('azimuth'))
        if az is not None:
            c = (sx + sw - p(30), ry + p(20))
            a = math.radians(az)
            tip_xy = (int(c[0] + p(11) * math.sin(a)), int(c[1] - p(11) * math.cos(a)))
            cv2.circle(out, c, p(14), LINE, 1, cv2.LINE_AA)
            cv2.arrowedLine(out, c, tip_xy, MUTED, max(1, p(2)), cv2.LINE_AA, tipLength=0.35)

    # Talkers (named by direction; press N to give one a real name).
    t_top = top + card_h + p(12)
    t_bottom = layout.height - p(56) - p(12)
    if t_bottom - t_top >= p(64):
        _round_rect(out, (sx, t_top, sw, t_bottom - t_top), PANEL, p(12))
        _text(out, 'TALKERS', sx + p(18), t_top + p(24), 0.34 * s, MUTED, 2)
        rows = max(0, (t_bottom - t_top - p(36)) // p(22))
        if talkers:
            for i, talker in enumerate(list(talkers)[:rows]):
                try:
                    name, where = talker[0], talker[1]
                except (TypeError, IndexError):
                    continue
                _text(out, _fit(f'{name}', sw * 0.45, 0.4 * s, True), sx + p(18), t_top + p(50 + i * 22), 0.4 * s,
                      TEXT, 2)
                _text(out, _fit(str(where), sw * 0.45, 0.34 * s), sx + int(sw * 0.52), t_top + p(50 + i * 22),
                      0.34 * s, MUTED)
        elif rows:
            _text(out, 'N, then "Speaker 1 is Keith"', sx + p(18), t_top + p(50), 0.34 * s, DIM)

    # Target / watch / budget line.
    lower_y = layout.height - p(67) if layout.compact else max(note_y + p(94), p(662)) + p(22)
    line = ''
    if target:
        verdict = view.get('verdict') or {}
        heard = verdict.get('heard')
        line = f'Target: {target}  ·  ' + (str(heard) if heard else 'waiting for a sound check')
    if status:
        line = (line + '   ·   ' if line else '') + str(status)
    if line and lower_y < layout.height - p(61):
        _text(out, _fit(line, layout.main_width, 0.34 * s), p(24), lower_y, 0.34 * s,
              CYAN if view.get('hold') else MUTED)

    footer_y = layout.height - p(56)
    cv2.line(out, (p(24), footer_y), (layout.width - p(24), footer_y), LINE, 1)
    hints = ([('ENTER', 'apply'), ('ESC', 'cancel'), ('C', 'restart'), ('H', 'heatmap'), ('S', 'snapshot'), ('Q', 'quit')]
             if calibration_active else
             [('/', 'ask'), ('V', 'voice'), ('R', 'rewind'), ('N', 'name'), ('Esc', 'live'), ('C', 'calibrate'),
              ('H', 'heat map'), ('F', 'full screen'), ('Q', 'quit')])
    cursor = p(24)
    for key, action in hints:
        key_width = _width(key, 0.32 * s, True) + p(14)
        if cursor + key_width + _width(action, 0.34 * s) > layout.width - p(110):
            break
        _round_rect(out, (cursor, footer_y + p(17), key_width, p(22)), PANEL2, p(5))
        _text(out, key, cursor + p(7), footer_y + p(33), 0.32 * s, TEXT, 2)
        cursor += key_width + p(7)
        _text(out, action, cursor, footer_y + p(33), 0.34 * s, MUTED)
        cursor += _width(action, 0.34 * s) + p(18)
    fps_value = _number(fps)
    if fps_value is not None and layout.width - cursor > p(90):
        label = f'{max(0, fps_value):.0f} fps'
        _text(out, label, layout.width - p(24) - _width(label, 0.34 * s), footer_y + p(33), 0.34 * s, DIM)

    if diagnostics:
        coherence = _number(fix.get('coherence')) if fresh else None
        snr = _number(fix.get('snr_db')) if fresh else None
        z = _number(fix.get('z')) if fresh else None
        peak = _number((view.get('quality') or {}).get('peak_score')) if fresh else None
        depth = _number(depth_coverage)
        info = ['DIAGNOSTICS', f'z {z:.1f}' if z is not None else 'z --',
                f'coherence {coherence:.2f}' if coherence is not None else 'coherence --',
                f'SNR {snr:+.1f} dB' if snr is not None else 'SNR --',
                f'SRP {peak:.3f}' if peak is not None else 'SRP --',
                f'depth coverage {np.clip(depth, 0, 1) * 100:.0f}%' if depth is not None else 'depth coverage --',
                'gray outline = depth surface']
        _text(out, _fit('  |  '.join(info), layout.main_width - p(12), 0.29 * s), p(30), note_y - p(6), 0.29 * s, CYAN)
        if fresh:
            _sparkline(out, view, (sx + p(18), p(282), sw - p(150), p(6)), color)
    return out
