"""Run from terminal/: python -m unittest discover -s tests/terminal -p test_deterministic_audit.py"""
import contextlib
import io
import unittest
from unittest.mock import patch

from tools import bench_deterministic as bench

from serve.server_parts.core import request_stats, request_timings
from tools.bench_deterministic import validate


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.stats = dict(prompt_ms=20, decode_ms=30, generated=2, target_rows=4, draft_rows=3,
                          bad_logits=0, experts_streamed=23, experts_host_us=420)
        self.resp = dict(choices=[dict(finish_reason='stop', message={'content': 'inf'})],
                         timings=dict(request_timings(10, 2, self.stats), token_sha256='test'))

    def test_full_suite_by_default(self):
        with patch('sys.argv', ['bench']), patch.object(bench.urllib.request, 'urlopen') as health, \
                patch.object(bench, 'post_chat', return_value=dict(self.resp, _wall_s=0.05)) as post, \
                contextlib.redirect_stdout(io.StringIO()):
            health.return_value.__enter__.return_value.status = 200
            self.assertEqual(bench.main(), 0)
            self.assertEqual(post.call_count, 1 + len(bench.make_suite()))

    def test_empty_selection(self):
        with patch('sys.argv', ['bench', '--only', '']), contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as failure:
            bench.main()
        self.assertEqual(failure.exception.code, 2)

    def test_guard(self):
        self.assertTrue(validate(self.resp, True))
        self.resp['timings']['bad_logits'] = 1
        with self.assertRaises(ValueError):
            validate(self.resp)

    def test_missing(self):
        del self.resp['timings']['draft_rows']
        self.assertIsNone(validate(self.resp))
        with self.assertRaises(ValueError):
            validate(self.resp, True)

    def test_segments(self):
        combined = request_stats([self.stats, self.stats])
        for key in ('target_rows', 'draft_rows', 'experts_streamed', 'experts_host_us'):
            self.assertEqual(combined[key], self.stats[key] * 2)
        self.assertNotIn('target_rows', request_stats([dict(target_rows=-1), self.stats]))

    def test_timing(self):
        self.resp['timings']['prompt_per_second'] = float('nan')
        with self.assertRaises(ValueError):
            validate(self.resp)
