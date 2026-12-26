"""Unit tests for serve.http_backend (generic external HTTP inference backend)."""
from __future__ import annotations

import io
import json
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import models as registry
from serve.http_backend import ExternalHttpEngine, is_http_config


STUB_SERVER = r"""
import http.server, json, sys

port = int(sys.argv[1])

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/health":
            b = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        else:
            self.send_response(404); self.end_headers()
    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = {"id": "c1", "model": req.get("model"), "choices": [{"delta": {"content": "hi"}}]}
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            out = {"path": self.path, "model": req.get("model"), "temperature": req.get("temperature")}
            b = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _FakeHandler:
    def __init__(self):
        self.status = None
        self.headers = {}
        self.wfile = io.BytesIO()
        self.answer_started = False

    def send_response(self, code):
        self.status = code

    def send_header(self, k, v):
        self.headers[k] = v

    def end_headers(self):
        pass


class _FakeSvc:
    def __init__(self):
        self.status_lock = threading.Lock()
        self.status = {"busy": False}
        self.totals = {"requests": 0}
        self.sampling_defaults = {"temperature": 1.0, "top_p": 0.95}
        self.last_request_at = 0.0


class TestHttpBackend(unittest.TestCase):
    def test_models_describe_http_config(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "strata-dory2-test.json"
            cfg = {
                "model_name": "dory2-test",
                "display_name": "Dory 2.0 Test",
                "protocol": "http",
                "backend": "llama-server",
                "exe": sys.executable,
                "args": ["-m", "/nonexistent/not-gguf.bin", "--ctx-size", "131072"],
                "http": {"base_url": "http://127.0.0.1:8099"},
                "switch_on_request": True,
            }
            p.write_text(json.dumps(cfg))
            self.assertTrue(is_http_config(cfg))
            e = registry.describe(p)
            self.assertIsNotNone(e)
            self.assertEqual(e["id"], "dory2-test")
            self.assertEqual(e["backend"], "llama-server")
            self.assertEqual(e["context"], 131072)
            self.assertEqual(e["status"], "available")

    def test_lifecycle_and_proxy(self):
        port = _free_port()
        with tempfile.TemporaryDirectory() as td:
            stub = Path(td) / "stub.py"
            stub.write_text(STUB_SERVER)
            cfg = {
                "model_name": "stub-model",
                "protocol": "http",
                "backend": "llama-server",
                "exe": sys.executable,
                "args": [str(stub), str(port)],
                "http": {
                    "base_url": f"http://127.0.0.1:{port}",
                    "health_path": "/health",
                    "startup_timeout_s": 10,
                    "upstream_model": "dory-upstream",
                },
                "max_context": 131072,
            }
            eng = ExternalHttpEngine(cfg, lazy=False)
            try:
                self.assertTrue(eng.alive())
                svc = _FakeSvc()

                # Non-streaming OpenAI request
                h1 = _FakeHandler()
                eng.proxy(h1, "openai", {"model": "stub-model", "messages": [{"role": "user", "content": "hi"}]}, svc)
                self.assertEqual(h1.status, 200)
                body = json.loads(h1.wfile.getvalue().decode())
                self.assertEqual(body["path"], "/v1/chat/completions")
                self.assertEqual(body["model"], "dory-upstream")
                self.assertEqual(body["temperature"], 1.0)

                # Streaming OpenAI request
                h2 = _FakeHandler()
                eng.proxy(h2, "openai", {"model": "stub-model", "stream": True, "messages": []}, svc)
                self.assertEqual(h2.status, 200)
                self.assertTrue(h2.answer_started)
                self.assertIn(b"[DONE]", h2.wfile.getvalue())

                # Anthropic passthrough
                h3 = _FakeHandler()
                eng.proxy(h3, "anthropic", {"model": "stub-model", "messages": []}, svc)
                self.assertEqual(h3.status, 200)
                self.assertEqual(json.loads(h3.wfile.getvalue().decode())["path"], "/v1/messages")
                self.assertEqual(svc.totals["requests"], 3)
            finally:
                eng.unload()
            self.assertFalse(eng.alive())


if __name__ == "__main__":
    unittest.main()
