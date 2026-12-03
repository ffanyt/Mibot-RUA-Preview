import json
import os
from pathlib import Path
import tempfile
import unittest

from mibot_rua.runtime import client as c
from mibot_rua.tests.fake_gateway import FakeGateway, completed

KEY = 'sk-test-abcdefghijklmnop'


def config(base_url, **overrides):
    value = dict(c.DEFAULTS, base_url=base_url, api_key=KEY, api_retries=3,
                 api_retry_base_delay_s=1, api_retry_max_delay_s=2)
    value.update(overrides)
    return value


class CredentialAndConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_alias(self, name, value, mode=0o600):
        path = self.root / (name + '.json')
        path.write_text(json.dumps(value))
        path.chmod(mode)
        return path

    def test_alias_must_be_private_regular_file(self):
        self.write_alias('good', {'api_key': KEY})
        self.assertEqual(c.credential_file('good', self.root), (self.root / 'good.json').resolve())
        self.write_alias('open', {'api_key': KEY}, mode=0o644)
        with self.assertRaises(ValueError):
            c.credential_file('open', self.root)
        with self.assertRaises(ValueError):
            c.credential_file('../escape', self.root)
        os.symlink(self.root / 'good.json', self.root / 'link.json')
        with self.assertRaises(ValueError):
            c.credential_file('link', self.root)

    def test_known_keys_are_accepted_and_unknown_keys_rejected(self):
        path = self.write_alias('alias', {'api_key': KEY, 'base_url': 'https://router.example/v1',
                                          'reasoning_effort': 'xhigh', 'api_retries': 1799})
        value = c.load_config(path, credential_path=path, overrides={'api_retries': 2})
        self.assertEqual(value['api_retries'], 2)
        self.assertEqual(value['reasoning_effort'], 'xhigh')
        self.assertNotIn('api_key', c.public_config(value))
        self.assertEqual(c.endpoint(value), 'https://router.example/v1/responses')
        bad = self.write_alias('bad', {'api_key': KEY, 'surprise': 1})
        with self.assertRaises(ValueError):
            c.load_config(bad, credential_path=bad)
        with self.assertRaises(ValueError):
            c.load_config(path, credential_path=path, overrides={'reasoning_effort': 'none'})


class ClientTest(unittest.TestCase):
    def test_retries_429_then_returns_response(self):
        replies = [(429, {'error': 'busy'}, {'Retry-After': '1'}), (200, completed(), None)]
        with FakeGateway(lambda payload: replies.pop(0)) as gateway:
            sleeps, events = [], []
            value = c.ResponsesClient(config(gateway.base_url), retry_observer=events.append,
                                      sleeper=sleeps.append).post({'input': []})
        self.assertEqual(value['status'], 'completed')
        self.assertEqual(sleeps, [1.0])
        self.assertEqual(len(gateway.requests), 2)
        self.assertEqual(gateway.requests[0]['path'], '/v1/responses')
        self.assertEqual([e['event'] for e in events], ['model_request_retry'])

    def test_explicit_request_error_fails_fast_with_redacted_detail(self):
        body = {'error': {'type': 'invalid_request_error', 'code': 'unknown_parameter',
                          'param': 'context_management', 'message': 'bad request for ' + KEY}}
        with FakeGateway(lambda payload: (400, body, None)) as gateway:
            with self.assertRaises(c.ModelAPIError) as raised:
                c.ResponsesClient(config(gateway.base_url), sleeper=lambda s: None).post({'input': []})
        self.assertEqual(len(gateway.requests), 1)
        self.assertEqual(raised.exception.status, 400)
        self.assertEqual(raised.exception.detail['param'], 'context_management')
        self.assertNotIn(KEY, json.dumps(raised.exception.detail))
        self.assertNotIn(KEY, str(raised.exception))

    def test_transient_gateway_400_is_retried_a_bounded_number_of_times(self):
        transient = {'error': {'type': 'upstream_error', 'code': '400', 'message': 'Request failed'}}
        replies = [(400, transient, None), (200, completed(), None)]
        with FakeGateway(lambda payload: replies.pop(0)) as gateway:
            value = c.ResponsesClient(config(gateway.base_url), sleeper=lambda s: None).post({'input': []})
        self.assertEqual(value['status'], 'completed')
        with FakeGateway(lambda payload: (400, transient, None)) as gateway:
            with self.assertRaises(c.ModelAPIError):
                c.ResponsesClient(config(gateway.base_url, api_retries=5),
                                  sleeper=lambda s: None).post({'input': []})
        self.assertEqual(len(gateway.requests), c.ResponsesClient.MAX_BAD_REQUEST_RETRIES + 1)


class ReasoningSummaryTest(unittest.TestCase):
    def test_reasoning_summary_is_optional_and_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.json'
            path.write_text(json.dumps({'model': 'gpt-6-astra'}))
            plain = c.load_config(path, require_key=False)
            self.assertNotIn('reasoning_summary', plain)  # absent: the config and its hash are unchanged
            for value in c.REASONING_SUMMARIES:
                path.write_text(json.dumps({'model': 'gpt-6-astra', 'reasoning_summary': value}))
                self.assertEqual(c.load_config(path, require_key=False)['reasoning_summary'], value)
            path.write_text(json.dumps({'model': 'gpt-6-astra', 'reasoning_summary': None}))
            self.assertEqual(c.config_hash(c.load_config(path, require_key=False)), c.config_hash(plain))
            path.write_text(json.dumps({'model': 'gpt-6-astra', 'reasoning_summary': 'verbose'}))
            with self.assertRaises(ValueError):
                c.load_config(path, require_key=False)


if __name__ == '__main__':
    unittest.main()
