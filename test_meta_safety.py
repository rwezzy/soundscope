"""Reply cache, one attempt per call and reply validation, inside the dollar budget. No network.

  python -m unittest test_meta_safety
Ideas and several cases from the parallel version (soundscope_parallel/test_semantic_meta.py).
"""
import io
import json
import os
import tempfile
import unittest
from unittest import mock
from urllib import error

import numpy as np

import meta_api
from meta_api import Budget, BudgetError, Meta, MetaError, ReplyCache, check_polygons, check_reply
from test_meta_api import FakeMeta, chat_reply, clip


def label(**changes):
    reply = {'label': 'hand clap', 'category': 'clap or knock', 'description': 'sharp onset',
             'confidence': 0.8, 'watch': []}
    reply.update(changes)
    return chat_reply(reply)


class ReplyCacheTests(unittest.TestCase):
    def test_identical_request_is_free_and_survives_a_restart(self):
        meta = FakeMeta([label()])
        wav = clip()
        first = meta.classify_sound(wav, {'onsets': 1})
        spent = meta.budget.summary()['session_usd']
        self.assertGreater(spent, 0)
        again = meta.classify_sound(wav, {'onsets': 1})          # no reply left: must come from the cache
        self.assertEqual(again, first)
        self.assertEqual(len(meta.sent), 1)
        self.assertEqual(meta.budget.summary()['session_usd'], spent)
        self.assertEqual(meta.cache.hits, 1)
        # A new program run (same recordings folder) still has it, even with no budget left.
        later = FakeMeta([], session_usd=0.0)
        later.budget.path, later.cache = meta.budget.path, ReplyCache(meta.cache.path)
        self.assertEqual(later.classify_sound(wav, {'onsets': 1})['label'], 'hand clap')
        self.assertEqual(later.sent, [])

    def test_different_inputs_are_different_requests(self):
        meta = FakeMeta([label(), label(label='door knock')])
        self.assertEqual(meta.classify_sound(clip(1.0))['label'], 'hand clap')
        self.assertEqual(meta.classify_sound(clip(2.0))['label'], 'door knock')
        self.assertEqual(len(meta.sent), 2)

    def test_transcripts_and_outlines_are_cached_too(self):
        meta = FakeMeta([{'transcript': 'find my keys', 'turns': None}])
        wav = clip()
        self.assertEqual(meta.transcribe(wav), 'find my keys')
        self.assertEqual(meta.transcribe(wav), 'find my keys')
        self.assertEqual(len(meta.sent), 1)
        self.assertEqual(meta.budget.summary()['calls_session'], {'transcribe': 1})
        stream = mock.MagicMock()
        stream.__enter__.return_value = [b'data: {"type": "response.output_text.delta", "delta": "mask"}\n',
                                         b'\n', b'data: {"type": "response.completed"}\n', b'\n']
        polygon = np.array([[5, 5], [40, 5], [40, 30]])
        with mock.patch.object(meta, '_open', return_value=stream) as opener, \
                mock.patch.object(meta_api, 'sam_polygons', return_value=[polygon]):
            first = meta.segment_at(b'jpeg', 64, 48, 20, 10)
            again = meta.segment_at(b'jpeg', 64, 48, 20, 10)
        opener.assert_called_once()
        np.testing.assert_array_equal(again[0], first[0])
        self.assertEqual(meta.budget.summary()['calls_session'], {'transcribe': 1, 'outline': 1})

    def test_cache_keeps_replies_only_never_audio_pictures_or_key(self):
        meta = FakeMeta([chat_reply({'sound': 'mug set down', 'sound_confidence': 0.7, 'object': 'a mug',
                                     'action': 'set down', 'consistent': 'yes', 'near': 'a laptop',
                                     'surface': 'desk', 'watch': [], 'summary': 'A mug was set down.'})])
        wav, jpeg = clip(), b'\xff\xd8 private-picture-bytes \xff\xd9'
        meta.source_check(wav, jpeg, jpeg)
        data = meta.cache.path.read_bytes()
        self.assertIn(b'mug set down', data)
        for secret in (wav[44:2000], b'private-picture-bytes', b'test-key'):
            self.assertNotIn(secret, data)

    def test_cache_is_bounded(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = ReplyCache(os.path.join(folder, 'c.sqlite3'), keep=3)
            for i in range(10):
                cache.put(f'k{i}', 'identify', {'i': i})
            self.assertIsNone(cache.get('k0'))
            self.assertEqual(cache.get('k9'), {'i': 9})

    def test_a_broken_cache_file_just_misses(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'c.sqlite3')
            with open(path, 'wb') as f:
                f.write(b'this is not a database' * 100)
            cache = ReplyCache(path)
            self.assertIsNone(cache.get('k'))
            cache.put('k', 'identify', {'x': 1})  # no exception

    def test_constructing_meta_writes_nothing(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {'MODEL_API_KEY': 'k'}):
            Meta(Budget(path=os.path.join(folder, 'u.json')))
            self.assertEqual(os.listdir(folder), [])


class OneAttempt(unittest.TestCase):
    def test_failures_are_not_retried_or_cached(self):
        meta = FakeMeta([MetaError('Meta API answered HTTP 503'), label()])
        with self.assertRaises(MetaError):
            meta.classify_sound(clip())
        self.assertEqual(len(meta.sent), 1)                   # exactly one attempt
        self.assertEqual(meta.budget.summary()['session_usd'], 0.0)  # an HTTP error is not billed
        self.assertEqual(meta.classify_sound(clip())['label'], 'hand clap')  # the next call is a new attempt
        self.assertEqual(len(meta.sent), 2)

    def test_timeout_after_sending_is_charged_its_worst_case(self):
        meta = FakeMeta([MetaError('no reply', maybe_billed=True)])
        with self.assertRaises(MetaError):
            meta.parse_command('find my keys')
        self.assertGreater(meta.budget.summary()['session_usd'], 0.0)
        self.assertEqual(meta.budget.summary()['calls_session'], {'command': 1})

    def test_http_layer_makes_one_attempt_and_never_follows_redirects(self):
        with mock.patch.dict(os.environ, {'MODEL_API_KEY': 'k'}):
            meta = Meta(Budget(path=os.path.join(tempfile.mkdtemp(), 'u.json')), cache=False)
        cases = [(TimeoutError('timed out'), True), (ConnectionResetError('reset'), True),
                 (error.URLError('dns failed'), False),
                 (error.HTTPError('u', 500, 'boom', {}, io.BytesIO(b'{}')), False),
                 (error.HTTPError('u', 302, 'moved', {}, io.BytesIO(b'')), False)]
        for exc, billed in cases:
            with mock.patch.object(meta_api._OPENER, 'open', side_effect=exc) as opener:
                with self.assertRaises(MetaError) as caught:
                    meta._post('/chat/completions', b'{"private": "request contents"}')
                opener.assert_called_once()
                self.assertEqual(caught.exception.maybe_billed, billed, exc)
                self.assertIn('no retry', str(caught.exception))
                self.assertNotIn('private', str(caught.exception))
        self.assertTrue(any(isinstance(h, meta_api._NoRedirect) for h in meta_api._OPENER.handlers))
        self.assertIsNone(meta_api._NoRedirect().redirect_request(None, None, 302, 'moved', {}, 'http://x'))

    def test_budget_refusal_still_sends_nothing(self):
        meta = FakeMeta([], session_usd=0.0001)
        with self.assertRaises(BudgetError):
            meta.classify_sound(clip())
        self.assertEqual(meta.sent, [])


class Validation(unittest.TestCase):
    def test_every_field_is_checked_and_bad_replies_are_billed_but_not_cached(self):
        bad_replies = [label(extra='field'),                         # unexpected field
                       label(category='banjo'),                      # not in the enum
                       label(confidence='high'),                     # wrong type
                       label(confidence=True),                       # a bool is not a number
                       label(watch=['ok', 3]),                       # list item of the wrong type
                       label(description='x' * (meta_api.MAX_TEXT + 1)),  # runaway text
                       chat_reply({'label': 'hand clap'})]           # missing fields
        for bad in bad_replies:
            meta = FakeMeta([bad, label()])
            with self.assertRaises(MetaError):
                meta.classify_sound(clip())
            self.assertGreater(meta.budget.summary()['session_usd'], 0.0)  # it was answered, so billed
            self.assertEqual(meta.classify_sound(clip())['label'], 'hand clap')  # not served from cache
            self.assertEqual(len(meta.sent), 2)

    def test_non_finite_numbers_are_rejected(self):
        bad = {'choices': [{'finish_reason': 'stop', 'message': {'content':
               '{"label": "clap", "category": "other", "description": "", "confidence": NaN, "watch": []}'}}],
               'usage': {'prompt_tokens': 10, 'completion_tokens': 10}}
        meta = FakeMeta([bad])
        with self.assertRaises(MetaError):
            meta.classify_sound(clip())

    def test_transcripts_must_be_text(self):
        for bad in ({'turns': []}, {'transcript': 7}, {'transcript': 'hi', 'turns': 'A: hi'}, ['hi']):
            meta = FakeMeta([bad])
            with self.assertRaises(MetaError):
                meta.transcribe(clip())

    def test_errors_name_the_field_not_the_content(self):
        with self.assertRaises(MetaError) as caught:
            check_reply({'answer': 'private words', 'matches': 'id1'}, meta_api.SEARCH_SCHEMA)
        self.assertIn('matches', str(caught.exception))
        self.assertNotIn('private words', str(caught.exception))

    def test_schema_checker_basics(self):
        schema = {'type': 'object', 'additionalProperties': False, 'required': ['n'],
                  'properties': {'n': {'type': 'number', 'minimum': 0, 'maximum': 1},
                                 'xs': {'type': ['array', 'null'], 'maxItems': 2, 'items': {'type': 'integer'}}}}
        self.assertEqual(check_reply({'n': 0.5, 'xs': [1, 2]}, schema), {'n': 0.5, 'xs': [1, 2]})
        self.assertEqual(check_reply({'n': 1.3}, schema, clamp=True), {'n': 1})
        self.assertIsNone(check_reply({'n': 0, 'xs': None}, schema)['xs'])
        for bad in ({'n': 1.3}, {'n': 0, 'xs': [1, 2, 3]}, {'n': 0, 'xs': [1.5]}, {}, {'n': 0, 'y': 1}, []):
            with self.assertRaises(MetaError):
                check_reply(bad, schema)

    def test_sam_outlines_must_fit_the_picture(self):
        ok = check_polygons([np.array([[1, 1], [10, 1], [10, 10]])], 100, 80)
        self.assertEqual(ok[0].dtype, np.int32)
        for bad in ([np.array([[1, 1], [10, 1]])],                     # not a polygon
                    [np.array([[1, 1], [500, 1], [10, 10]])],          # outside a 100 px wide picture
                    [np.array([[1, 1], [np.nan, 1], [10, 10]])]):
            with self.assertRaises(MetaError):
                check_polygons(bad, 100, 80)


if __name__ == '__main__':
    unittest.main()
