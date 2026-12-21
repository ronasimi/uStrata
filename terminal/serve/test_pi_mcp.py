"""Tests for serve/pi_mcp.py and serve/pi_web.py, including end-to-end McpHub integration."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import threading
import unittest

from serve import mcp, pi_mcp, pi_web


class _TestWebHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path == "/article":
            body = (
                "<!doctype html><html><head><title>Test Article</title>"
                "<style>body{color:red}</style><script>var x=1;</script></head>"
                "<body><h1>Hello World</h1><p>First paragraph with AlphaToken.</p>"
                "<p>Second paragraph with BetaToken.</p></body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/plain":
            body = b"line one\nline two\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


class PiMcpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), _TestWebHandler)
        cls.base_url = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        cls.srv_thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.srv_thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def test_file_tools_and_root_confinement(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            ws = tmp_path / "ws"
            ws.mkdir()
            outside = tmp_path / "secret.txt"
            outside.write_text("top secret", encoding="utf-8")

            ts = pi_mcp.PiToolset(root=ws, allow_outside_root=False)

            # write + read + offset/limit
            r = ts.call("write", {"path": "sub/hello.txt", "content": "a\nb\nc\nd\n"})
            self.assertFalse(r["isError"])
            r = ts.call("read", {"path": "sub/hello.txt", "offset": 2, "limit": 2})
            self.assertFalse(r["isError"])
            self.assertTrue(r["content"][0]["text"].startswith("b\nc\n"))
            self.assertIn("offset=4", r["content"][0]["text"])

            # edit preserves CRLF and enforces uniqueness
            crlf_file = ws / "win.txt"
            crlf_file.write_bytes(b"line1\r\nline2\r\nline3\r\n")
            r = ts.call("edit", {"path": "win.txt", "oldText": "line2", "newText": "LINE_TWO"})
            self.assertFalse(r["isError"])
            self.assertEqual(crlf_file.read_bytes(), b"line1\r\nLINE_TWO\r\nline3\r\n")
            self.assertIn("-line2", r["content"][0]["text"])
            self.assertIn("+LINE_TWO", r["content"][0]["text"])

            # duplicate oldText rejected
            ts.call("write", {"path": "dup.txt", "content": "foo\nfoo\n"})
            r = ts.call("edit", {"path": "dup.txt", "oldText": "foo", "newText": "bar"})
            self.assertTrue(r["isError"])
            self.assertIn("2 occurrences", r["content"][0]["text"])

            # ls, find, grep
            self.assertIn("sub/", ts.call("ls", {})["content"][0]["text"])
            self.assertIn("sub/hello.txt", ts.call("find", {"pattern": "*.txt"})["content"][0]["text"])
            self.assertIn("win.txt:2:LINE_TWO", ts.call("grep", {"pattern": "LINE_TWO"})["content"][0]["text"])

            # confinement blocks escaping root
            r = ts.call("read", {"path": "../secret.txt"})
            self.assertTrue(r["isError"])
            self.assertIn("outside workspace root", r["content"][0]["text"])

            # allow_outside_root permits it
            ts_open = pi_mcp.PiToolset(root=ws, allow_outside_root=True)
            r = ts_open.call("read", {"path": str(outside)})
            self.assertFalse(r["isError"])
            self.assertIn("top secret", r["content"][0]["text"])

    def test_ddg_parser_and_domain_filter(self):
        sample_html = """
        <html><body>
          <div class="result result--ad">
            <a class="result__a" href="https://ads.example.com">Ad Result</a>
          </div>
          <div class="result">
            <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2F">Python Docs</a>
            <a class="result__snippet">Official Python documentation.</a>
          </div>
          <div class="result">
            <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fspam.example.org%2Fpage">Spam Page</a>
            <a class="result__snippet">Some spam snippet.</a>
          </div>
        </body></html>
        """
        parser = pi_web._DuckDuckGoParser()
        parser.feed(sample_html)
        raw = parser.finish()
        self.assertEqual(len(raw), 2)
        self.assertEqual(pi_web._decode_ddg_url(raw[0]["href"]), "https://docs.python.org/3/")

        allowed, blocked = pi_web._parse_domain_filters(["docs.python.org", "-spam.example.org"])
        self.assertTrue(pi_web._url_matches_filters("https://docs.python.org/3/", allowed, blocked))
        self.assertFalse(pi_web._url_matches_filters("https://spam.example.org/page", allowed, blocked))

    def test_fetch_content_and_get_search_content(self):
        wt = pi_web.WebToolset(max_chars=4000)

        out = wt.tool_fetch_content({"url": f"{self.base_url}/article", "mode": "readable"})
        self.assertIn("Test Article", out)
        self.assertIn("Hello World", out)
        self.assertIn("First paragraph with AlphaToken.", out)
        self.assertNotIn("var x=1", out)

        rid = out.splitlines()[0].split("responseId:")[1].strip()
        found = wt.tool_get_search_content({"responseId": rid, "findText": "BetaToken"})
        self.assertIn("BetaToken", found)

        paged = wt.tool_get_search_content({"responseId": rid, "offset": 0, "limit": 20})
        self.assertIn("chars 0-20", paged)

        raw_out = wt.tool_fetch_content({"url": f"{self.base_url}/article", "mode": "raw"})
        self.assertIn("<script>var x=1;</script>", raw_out)

    def test_mcphub_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            script = Path(pi_mcp.__file__).resolve()
            hub = mcp.McpHub(
                {
                    "pi": {
                        "command": sys.executable,
                        "args": [str(script), "--root", td],
                    }
                }
            )
            hub.start(wait=True)
            try:
                status = hub.status()
                self.assertEqual(status["servers"][0]["status"], "ready")
                tool_names = {t["tool"] for t in status["servers"][0]["tools"]}
                self.assertEqual(
                    tool_names,
                    {
                        "read", "write", "edit", "powershell", "grep", "find", "ls",
                        "web_search", "fetch_content", "get_search_content",
                    },
                )

                res = hub.call("pi__write", {"path": "note.txt", "content": "hello from mcp\n"})
                self.assertTrue(res["ok"], res["text"])

                res = hub.call("pi__read", {"path": "note.txt"})
                self.assertTrue(res["ok"])
                self.assertIn("hello from mcp", res["text"])

                res = hub.call("pi__powershell", {"command": "echo hi-shell"})
                self.assertTrue(res["ok"])
                self.assertIn("hi-shell", res["text"])

                res = hub.call("pi__fetch_content", {"url": f"{self.base_url}/plain"})
                self.assertTrue(res["ok"])
                self.assertIn("line one", res["text"])
                rid = res["text"].splitlines()[0].split("responseId:")[1].strip()

                res = hub.call("pi__get_search_content", {"responseId": rid, "findText": "line two"})
                self.assertTrue(res["ok"])
                self.assertIn("line two", res["text"])
            finally:
                hub.close()


if __name__ == "__main__":
    unittest.main()
