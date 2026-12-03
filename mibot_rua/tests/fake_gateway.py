"""A local stand-in for the Responses gateway, for offline tests only."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading


class FakeGateway:
    """Serve scripted replies. `responder(payload) -> (status, body, headers)`."""

    def __init__(self, responder):
        self.requests = []
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                gateway.requests.append({'path': self.path, 'payload': payload,
                                         'authorization': self.headers.get('Authorization')})
                status, body, headers = responder(payload)
                self.send_response(status)
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self):
        return f'http://127.0.0.1:{self.server.server_port}/v1'

    def __enter__(self):
        # Developer machines may export an HTTP proxy; loopback must bypass it.
        self._saved = {name: os.environ.get(name) for name in ('NO_PROXY', 'no_proxy')}
        for name, value in self._saved.items():
            os.environ[name] = ','.join(filter(None, [value, '127.0.0.1']))
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def completed(text='OK', input_tokens=50, reasoning_tokens=0, reasoning=None, extra_output=None):
    output = list(extra_output or [])
    output.append({'type': 'message', 'role': 'assistant',
                   'content': [{'type': 'output_text', 'text': text}]})
    return {'id': 'resp_test', 'object': 'response', 'status': 'completed', 'model': 'gpt-6-astra',
            'reasoning': reasoning, 'output': output,
            'usage': {'input_tokens': input_tokens, 'output_tokens': reasoning_tokens + 5,
                      'output_tokens_details': {'reasoning_tokens': reasoning_tokens},
                      'input_tokens_details': {'cached_tokens': 0}}}
