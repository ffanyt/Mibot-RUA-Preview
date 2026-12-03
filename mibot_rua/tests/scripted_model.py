"""Scripted Responses API replies for offline loop tests."""
from __future__ import annotations

import itertools
import json

_ids = itertools.count(1)


def _next(prefix):
    return f'{prefix}_{next(_ids):05d}'


def call(name, **arguments):
    call_id = _next('call')
    return {'type': 'function_call', 'id': 'fc_' + call_id, 'call_id': call_id, 'name': name,
            'arguments': json.dumps(arguments), 'status': 'completed'}


def end_and_confirm(handoff='done'):
    """A development actor's end decision and, after the readiness review it gets back, the same decision again,
    which confirms it."""
    return [response(call('plan_next_episode', decision='end', layout_id=None, replay_to=None, handoff=handoff))
            for _ in range(2)]


def python(code, timeout_s=60):
    return call('python_exec', code=code, timeout_s=timeout_s)


def reasoning():
    return {'type': 'reasoning', 'id': _next('rs'), 'summary': [], 'encrypted_content': 'opaque-reasoning'}


def message(text):
    return {'type': 'message', 'id': _next('msg'), 'role': 'assistant', 'status': 'completed',
            'content': [{'type': 'output_text', 'text': text, 'annotations': []}]}


def compaction():
    return {'type': 'compaction', 'id': _next('cmp'), 'encrypted_content': 'opaque-compaction'}


def response(*output, input_tokens=1000, cached_tokens=0, status='completed', reason=None):
    body = {'id': _next('resp'), 'object': 'response', 'status': status, 'model': 'gpt-6-astra',
            'output': list(output),
            'usage': {'input_tokens': input_tokens, 'input_tokens_details': {'cached_tokens': cached_tokens},
                      'output_tokens': 20, 'output_tokens_details': {'reasoning_tokens': 10}}}
    if status != 'completed':
        body['incomplete_details'] = {'reason': reason}
    return body


class ScriptedModel:
    """Serve steps in order; a step is a body, (status, body), or callable(payload) returning either."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.payloads = []

    def __call__(self, payload):
        self.payloads.append(payload)
        problem = pairing_problem(payload.get('input') or [])
        if problem:
            return 400, {'error': {'type': 'invalid_request_error', 'message': problem}}, None
        if not self.steps:
            return 500, {'error': {'message': 'script exhausted'}}, None
        step = self.steps.pop(0)
        if callable(step):
            step = step(payload)
        if isinstance(step, tuple):
            return step[0], step[1], None
        return 200, step, None


def outputs_for(payload, call_id):
    """The function_call_output text for call_id in a request payload."""
    for item in payload['input']:
        if item.get('type') == 'function_call_output' and item.get('call_id') == call_id:
            return item['output']
    raise AssertionError(f'no output for {call_id}')


def user_texts(payload):
    texts = []
    for item in payload['input']:
        if item.get('role') == 'user' and isinstance(item.get('content'), list):
            texts.extend(part['text'] for part in item['content'] if part.get('type') == 'input_text')
    return texts


def image_urls(payload):
    return [part['image_url'] for item in payload['input'] if isinstance(item.get('content'), list)
            for part in item['content'] if part.get('type') == 'input_image']


def pairing_problem(items):
    """What the Responses API would reject: an output without its call, or a call without an output."""
    calls, outputs = [], []
    for item in items:
        if item.get('type') == 'function_call':
            calls.append(item['call_id'])
        elif item.get('type') == 'function_call_output':
            if item['call_id'] not in calls:
                return f"No tool call found for function call output with call_id {item['call_id']}."
            outputs.append(item['call_id'])
    missing = [call for call in calls if call not in outputs]
    if missing:
        return f'No tool output found for function call {missing[0]}.'
    return None
