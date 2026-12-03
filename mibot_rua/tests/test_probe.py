import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from contextlib import redirect_stdout

from mibot_rua import probe
from mibot_rua.runtime import client as c
from mibot_rua.tests.fake_gateway import FakeGateway, completed

KEY = 'sk-test-abcdefghijklmnop'


def gateway_without_compaction(payload):
    """Echo reasoning, reject context_management, charge extra input tokens for images."""
    if 'context_management' in payload:
        return 400, {'error': {'type': 'invalid_request_error', 'code': 'unknown_parameter',
                               'param': 'context_management',
                               'message': 'Unknown parameter: context_management'}}, None
    effort = payload['reasoning']['effort']
    has_image = any(part['type'] == 'input_image'
                    for item in payload['input'] for part in item['content'])
    return 200, completed(input_tokens=1250 if has_image else 50,
                          reasoning_tokens={'low': 120, 'xhigh': 2400}.get(effort, 0),
                          reasoning={'effort': effort, 'summary': None}), None


def gateway_with_compaction(payload):
    from mibot_rua.tests.scripted_model import pairing_problem
    problem = pairing_problem(payload['input'])
    if problem:
        return 400, {'error': {'type': 'invalid_request_error', 'message': problem}}, None
    extra = [{'type': 'compaction', 'id': 'cmp_1', 'encrypted_content': 'opaque'}]
    triggered = ('context_management' in payload and
                 payload['context_management'][0]['compact_threshold'] < 10000)
    if triggered and payload.get('tool_choice'):
        body = completed(input_tokens=12000, reasoning={'effort': 'low', 'summary': None})
        body['output'] = [extra[0], {'type': 'reasoning', 'id': 'rs_1', 'summary': [], 'encrypted_content': 'x'},
                          {'type': 'function_call', 'id': 'fc_1', 'call_id': 'call_1', 'name': 'note',
                           'arguments': '{"text": "ok"}'},
                          {'type': 'compaction', 'id': 'cmp_2', 'encrypted_content': 'opaque2'}]
        return 200, body, None
    return 200, completed(input_tokens=12000 if triggered else 50,
                          reasoning={'effort': payload['reasoning']['effort'], 'summary': None},
                          extra_output=extra if triggered else None), None


class PlanTest(unittest.TestCase):
    def test_plan_uses_the_harness_request_settings_and_summaries_drop_bodies(self):
        plan = probe.build_plan('gpt-6-astra')
        self.assertEqual([p['name'] for p in plan],
                         ['baseline', 'reasoning_low', 'reasoning_xhigh', 'compaction_accepted',
                          'compaction_triggered', 'cache_ttl', 'image_absent', 'image_present',
                          'compaction_roundtrip'])
        for p in plan:
            self.assertFalse(p['payload']['store'])
            self.assertEqual(p['payload']['include'], ['reasoning.encrypted_content'])
            summary = json.dumps(probe.summarize_request(p['payload']))
            self.assertNotIn('base64', summary)
            self.assertNotIn(probe.SHORT, summary)

    def test_synthetic_image_is_a_640x480_png(self):
        data = probe.synthetic_png()
        self.assertEqual(data[:8], b'\x89PNG\r\n\x1a\n')
        self.assertEqual(struct.unpack('>II', data[16:24]), (640, 480))

    def test_dry_run_makes_no_network_call_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as root:
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(probe.main(['--dry-run', '--runs-root', root, '--run-id', 'p']), 0)
            self.assertFalse((Path(root) / 'p').exists())
        self.assertFalse(json.loads(out.getvalue())['network_called'])


class FindingsTest(unittest.TestCase):
    def run_plan(self, responder):
        with FakeGateway(responder) as gateway:
            cfg = dict(c.DEFAULTS, base_url=gateway.base_url, api_key=KEY, api_retries=1)
            client = c.ResponsesClient(cfg, sleeper=lambda s: None)
            with redirect_stdout(io.StringIO()):
                results = probe.run_plan(client, probe.build_plan('gpt-6-astra'))
        return results, probe.findings(results)

    def test_gateway_that_drops_compaction(self):
        results, found = self.run_plan(gateway_without_compaction)
        self.assertEqual(found['reasoning'], {'low_reasoning_tokens': 120, 'xhigh_reasoning_tokens': 2400,
                                              'xhigh_echoed_effort': 'xhigh', 'xhigh_error': None})
        self.assertFalse(found['compaction']['accepted'])
        self.assertEqual(found['compaction']['accepted_error']['detail']['param'], 'context_management')
        self.assertIsNone(found['compaction']['compaction_item_observed'])
        self.assertTrue(found['cache_ttl']['accepted'])
        self.assertEqual(found['image']['tokens_per_640x480_high_image'], 1200)
        self.assertNotIn(KEY, json.dumps(results))

    def test_gateway_that_compacts(self):
        _, found = self.run_plan(gateway_with_compaction)
        self.assertTrue(found['compaction']['accepted'])
        self.assertTrue(found['compaction']['compaction_item_observed'])
        self.assertEqual(found['compaction']['triggered_input_tokens'], 12000)
        trip = found['compaction_roundtrip']
        self.assertEqual(trip['first_output_types'], ['compaction', 'reasoning', 'function_call', 'compaction'])
        self.assertTrue(trip['followup_accepted'], trip)
        self.assertEqual(trip['followup_input_types'][:4],
                         ['compaction', 'reasoning', 'function_call', 'function_call_output'])


class MainTest(unittest.TestCase):
    def test_report_is_written_without_the_key(self):
        with tempfile.TemporaryDirectory() as creds, tempfile.TemporaryDirectory() as runs:
            with FakeGateway(gateway_without_compaction) as gateway:
                alias = Path(creds) / 'probe.json'
                alias.write_text(json.dumps({'api_key': KEY, 'base_url': gateway.base_url}))
                alias.chmod(0o600)
                with redirect_stdout(io.StringIO()):
                    code = probe.main(['--key-alias', 'probe', '--credentials-dir', creds,
                                       '--runs-root', runs, '--run-id', 'p1', '--only',
                                       'baseline,reasoning_low,reasoning_xhigh'])
            self.assertEqual(code, 0)
            text = (Path(runs) / 'p1' / 'report.json').read_text()
            self.assertNotIn(KEY, text)
            report = json.loads(text)
            self.assertEqual(report['endpoint_host'], '127.0.0.1')
            self.assertEqual([p['name'] for p in report['probes']],
                             ['baseline', 'reasoning_low', 'reasoning_xhigh'])
            self.assertEqual(report['findings']['reasoning']['xhigh_echoed_effort'], 'xhigh')
            self.assertEqual(gateway.requests[0]['authorization'], 'Bearer ' + KEY)


if __name__ == '__main__':
    unittest.main()
