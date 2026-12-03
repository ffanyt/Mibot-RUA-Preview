"""Check which Responses API features an endpoint accepts, using a few small requests:

  reasoning   reasoning.effort is echoed and changes reasoning tokens (low vs xhigh)
  compaction  context_management is accepted, and a low threshold yields a compaction item
  cache_ttl   prompt_cache_options.ttl and prompt_cache_key are accepted
  image       input tokens of one 640x480 image at detail=high
  roundtrip   a forced tool call under a low compaction threshold, then the next request with the
              compaction item, the kept call (cut as the session loop cuts) and its output

Run from the harness root on the machine that holds the credential alias:

  python -m mibot_rua.probe --key-alias ALIAS --dry-run
  python -m mibot_rua.probe --key-alias ALIAS

The report is written to runs/<run-id>/report.json and never contains the key.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import struct
import sys
import time
import zlib

from mibot_rua.freeze import provenance
from mibot_rua.runtime.client import (HARNESS_ROOT, DEFAULTS, ModelAPIError, ResponsesClient,
                               bypass_proxy, config_hash, credential_file, endpoint,
                               load_config, public_config)

SCHEMA = 'mibot_rua_probe/1'
PUZZLE = ('Count the integers n with 1 <= n <= 10000 whose decimal digits sum to 20. '
          'Answer with the number only.')
SHORT = 'Reply with the single word OK.'
PROBE_OVERRIDES = {'api_retries': 2, 'api_retry_total_timeout_s': 900, 'request_timeout_s': 600}


def synthetic_png(width=640, height=480):
    """A deterministic RGB gradient PNG; image token cost depends on size, not content."""
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            rows += bytes((x * 255 // (width - 1), y * 255 // (height - 1), 128))

    def chunk(kind, data):
        body = kind + data
        return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body) & 0xffffffff)

    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) +
            chunk(b'IDAT', zlib.compress(bytes(rows), 9)) + chunk(b'IEND', b''))


def filler_text(lines=400):
    """Plain deterministic text (about 11k tokens) used only to exceed a small compaction threshold."""
    return '\n'.join(f'Line {i}: the robot moved the cup {i % 7} centimetres and checked the '
                     f'wrist camera view number {i % 13} before the next step.'
                     for i in range(1, lines + 1))


def build_plan(model):
    """Return the ordered probe requests. Every request uses the settings the harness uses."""
    def payload(text, effort='low', max_output_tokens=2048, extra=None, image=None):
        content = [{'type': 'input_text', 'text': text}]
        if image is not None:
            content.append({'type': 'input_image', 'detail': 'high',
                            'image_url': 'data:image/png;base64,' + base64.b64encode(image).decode()})
        value = {'model': model, 'store': False, 'include': ['reasoning.encrypted_content'],
                 'reasoning': {'effort': effort}, 'max_output_tokens': max_output_tokens,
                 'input': [{'role': 'user', 'content': content}]}
        value.update(extra or {})
        return value

    image = synthetic_png()
    note_tool = {'type': 'function', 'name': 'note', 'description': 'Record a short note.', 'strict': True,
                 'parameters': {'type': 'object', 'properties': {'text': {'type': 'string'}},
                                'required': ['text'], 'additionalProperties': False}}
    from mibot_rua.runtime.tools import schemas
    # The actor tools ride along, so the same request checks that the gateway accepts their strict schemas.
    roundtrip = payload(filler_text() + '\n\nCall the note tool with the text "ok".', extra={
        'tools': [note_tool] + schemas('actor_dev'), 'tool_choice': {'type': 'function', 'name': 'note'},
        'parallel_tool_calls': False, 'context_management': [{'type': 'compaction', 'compact_threshold': 8000}]})

    def roundtrip_followup(first_payload, response):
        from mibot_rua.runtime.context import cut_at_latest_compaction
        outputs = response.get('output') or []
        items, _ = cut_at_latest_compaction(list(first_payload['input']) + outputs, outputs)
        items += [{'type': 'function_call_output', 'call_id': call['call_id'], 'output': 'noted'}
                  for call in outputs if call.get('type') == 'function_call']
        items.append({'role': 'user', 'content': [{'type': 'input_text', 'text': SHORT}]})
        follow = {key: value for key, value in first_payload.items() if key not in ('input', 'tool_choice')}
        follow['input'] = items
        return follow

    return [
        {'name': 'baseline', 'purpose': 'connectivity and the response fields the gateway returns',
         'payload': payload(SHORT)},
        {'name': 'reasoning_low', 'purpose': 'reasoning tokens at effort=low',
         'payload': payload(PUZZLE, 'low', 16000)},
        {'name': 'reasoning_xhigh', 'purpose': 'reasoning.effort=xhigh is echoed and uses more reasoning tokens',
         'payload': payload(PUZZLE, 'xhigh', 32000)},
        {'name': 'compaction_accepted', 'purpose': 'context_management is accepted',
         'payload': payload(SHORT, extra={'context_management': [
             {'type': 'compaction', 'compact_threshold': 200000}]})},
        {'name': 'compaction_triggered', 'purpose': 'a low threshold returns a compaction output item',
         'payload': payload(filler_text() + '\n\n' + SHORT, extra={'context_management': [
             {'type': 'compaction', 'compact_threshold': 8000}]})},
        {'name': 'cache_ttl', 'purpose': 'prompt_cache_options.ttl and prompt_cache_key are accepted',
         'payload': payload(SHORT, extra={'prompt_cache_options': {'ttl': '30m'},
                                          'prompt_cache_key': 'rua-probe'})},
        {'name': 'image_absent', 'purpose': 'input tokens without an image',
         'payload': payload(SHORT)},
        {'name': 'image_present', 'purpose': 'input tokens with one 640x480 image at detail=high',
         'payload': payload(SHORT, image=image)},
        {'name': 'compaction_roundtrip', 'purpose': 'a tool call under compaction, then its output sent back',
         'payload': roundtrip, 'followup': roundtrip_followup},
    ]


def summarize_request(payload):
    """Request settings without text bodies or image bytes."""
    parts = []
    for item in payload['input']:
        if not isinstance(item.get('content'), list):
            parts.append({'type': item.get('type')})
            continue
        for part in item['content']:
            kind = part.get('type')
            if kind in ('input_text', 'output_text'):
                parts.append({'type': kind, 'characters': len(part.get('text', ''))})
            elif kind == 'input_image':
                parts.append({'type': kind, 'detail': part.get('detail'),
                              'data_url_characters': len(part.get('image_url', ''))})
            else:
                parts.append({'type': kind})
    settings = {k: v for k, v in payload.items() if k not in ('input', 'tools')}
    if payload.get('tools'):
        settings['tools'] = [tool.get('name') for tool in payload['tools']]
    return {**settings, 'input_parts': parts}


def summarize_response(value):
    output = value.get('output') if isinstance(value.get('output'), list) else []
    texts = [part.get('text', '') for item in output if item.get('type') == 'message'
             for part in item.get('content', []) if part.get('type') == 'output_text']
    return {'id': value.get('id'), 'status': value.get('status'), 'model': value.get('model'),
            'reasoning': value.get('reasoning'),
            'context_management': value.get('context_management'),
            'prompt_cache_options': value.get('prompt_cache_options'),
            'incomplete_details': value.get('incomplete_details'),
            'top_level_keys': sorted(value),
            'output_types': [item.get('type') for item in output],
            'output_text': ' '.join(texts)[:200],
            'usage': value.get('usage')}


def run_plan(client, plan, clock=time.monotonic):
    results = []
    for probe in plan:
        started = clock()
        record = {'name': probe['name'], 'purpose': probe['purpose'],
                  'request': summarize_request(probe['payload'])}
        try:
            raw = client.post(probe['payload'])
            record.update(ok=True, response=summarize_response(raw))
            if probe.get('followup'):
                follow = probe['followup'](probe['payload'], raw)
                record['followup_request'] = summarize_request(follow)
                try:
                    record['followup'] = {'ok': True, 'response': summarize_response(client.post(follow))}
                except ModelAPIError as exc:
                    record['followup'] = {'ok': False, 'error': {'message': str(exc), 'status': exc.status,
                                                                 'detail': exc.detail}}
        except ModelAPIError as exc:
            record.update(ok=False, error={'message': str(exc), 'status': exc.status,
                                           'detail': exc.detail, 'attempts': exc.attempts})
        record['elapsed_s'] = round(clock() - started, 3)
        results.append(record)
        print(f"[probe] {probe['name']}: {'ok' if record['ok'] else 'error'}", flush=True)
    return results


def _reasoning_tokens(record):
    usage = (record.get('response') or {}).get('usage') or {}
    return (usage.get('output_tokens_details') or {}).get('reasoning_tokens')


def _input_tokens(record):
    return ((record.get('response') or {}).get('usage') or {}).get('input_tokens')


def findings(results):
    by = {record['name']: record for record in results}

    def error(name):
        record = by.get(name)
        return record.get('error') if record and not record['ok'] else None

    out = {}
    low, high = by.get('reasoning_low'), by.get('reasoning_xhigh')
    if low and high:
        echo = ((high.get('response') or {}).get('reasoning') or {}).get('effort')
        out['reasoning'] = {'low_reasoning_tokens': _reasoning_tokens(low),
                            'xhigh_reasoning_tokens': _reasoning_tokens(high),
                            'xhigh_echoed_effort': echo,
                            'xhigh_error': error('reasoning_xhigh')}
    accepted, triggered = by.get('compaction_accepted'), by.get('compaction_triggered')
    if accepted or triggered:
        out['compaction'] = {
            'accepted': accepted['ok'] if accepted else None,
            'accepted_error': error('compaction_accepted'),
            'compaction_item_observed': ('compaction' in triggered['response']['output_types']
                                         if triggered and triggered['ok'] else None),
            'triggered_input_tokens': _input_tokens(triggered) if triggered else None,
            'triggered_error': error('compaction_triggered')}
    cache = by.get('cache_ttl')
    if cache:
        out['cache_ttl'] = {'accepted': cache['ok'], 'error': error('cache_ttl')}
    trip = by.get('compaction_roundtrip')
    if trip:
        follow = trip.get('followup') or {}
        out['compaction_roundtrip'] = {
            'first_output_types': (trip.get('response') or {}).get('output_types'),
            'first_error': error('compaction_roundtrip'),
            'followup_accepted': follow.get('ok'),
            'followup_status': (follow.get('response') or {}).get('status'),
            'followup_input_types': [part.get('type') for part in
                                     (trip.get('followup_request') or {}).get('input_parts', [])],
            'followup_error': follow.get('error')}
    absent, present = by.get('image_absent'), by.get('image_present')
    if absent and present and absent['ok'] and present['ok']:
        out['image'] = {'input_tokens_without_image': _input_tokens(absent),
                        'input_tokens_with_image': _input_tokens(present),
                        'tokens_per_640x480_high_image': _input_tokens(present) - _input_tokens(absent)}
    return out


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--key-alias', help='credential alias under ~/.config/robodojo/credentials')
    parser.add_argument('--credentials-dir')
    parser.add_argument('--config', help='separate public config; defaults to the alias file')
    parser.add_argument('--model', default=DEFAULTS['model'])
    parser.add_argument('--run-id', default='gateway_probe_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    parser.add_argument('--runs-root', default=str(HARNESS_ROOT / 'runs'))
    parser.add_argument('--only', help='comma-separated probe names')
    parser.add_argument('--dry-run', action='store_true', help='print the plan; no network call')
    args = parser.parse_args(argv)

    plan = build_plan(args.model)
    if args.only:
        wanted = set(args.only.split(','))
        unknown = wanted - {probe['name'] for probe in plan}
        if unknown:
            parser.error('unknown probe names: ' + ', '.join(sorted(unknown)))
        plan = [probe for probe in plan if probe['name'] in wanted]
    output = Path(args.runs_root).expanduser().resolve() / args.run_id

    if args.dry_run:
        print(json.dumps({'run_id': args.run_id, 'output': str(output), 'model': args.model,
                          'network_called': False,
                          'probes': [{'name': p['name'], 'purpose': p['purpose'],
                                      'request': summarize_request(p['payload'])} for p in plan]},
                         indent=2))
        return 0

    if not args.key_alias:
        parser.error('--key-alias is required unless --dry-run')
    alias_path = credential_file(args.key_alias, args.credentials_dir)
    config_path = Path(args.config).expanduser().resolve() if args.config else alias_path
    config = load_config(config_path, credential_path=alias_path, overrides=PROBE_OVERRIDES)
    config['model'] = args.model
    if output.exists():
        parser.error('output already exists: ' + str(output))
    output.mkdir(parents=True)
    host = bypass_proxy(config)
    record = {'schema': SCHEMA, 'run_id': args.run_id, 'started_at': utc_now(),
              'command': [sys.executable, '-m', 'mibot_rua.probe', *(argv if argv is not None else sys.argv[1:])],
              'model': args.model, 'key_alias': args.key_alias, 'endpoint_host': host,
              'endpoint_path': endpoint(config).split(host, 1)[-1],
              'config_path': str(config_path), 'config_hash': config_hash(config),
              'public_config': public_config(config),
              'git': provenance()}
    retries = []
    client = ResponsesClient(config, retry_observer=retries.append)
    record['probes'] = run_plan(client, plan)
    record['retries'] = retries
    record['findings'] = findings(record['probes'])
    record['ended_at'] = utc_now()
    text = json.dumps(record, ensure_ascii=False, indent=2)
    if config['api_key'] and config['api_key'] in text:
        raise RuntimeError('credential appeared in the probe report; refusing to write it')
    (output / 'report.json').write_text(text + '\n')
    print(json.dumps({'report': str(output / 'report.json'), 'findings': record['findings']}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
