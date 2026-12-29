"""serve/http_backend.py - Generic external OpenAI/Anthropic HTTP server backend for uStrata.

Allows any external inference server (llama-server, vLLM, SGLang, ik_llama.cpp, etc.) to participate
in uStrata's single-resident-model switching (Service.switch_model) via a standard strata-<name>.json
config with `"protocol": "http"`.

Example config:
{
    "model_name": "dory2-4b",
    "display_name": "Dory 2.0 4B (Looped GDP, 128K)",
    "protocol": "http",
    "backend": "llama-server",
    "exe": "/home/ron/repos/llama.cpp-dory/build-hip/bin/llama-server",
    "args": ["-m", "/home/ron/.models/dory2/...", "--host", "127.0.0.1", "--port", "8091", ...],
    "http": {
        "base_url": "http://127.0.0.1:8091",
        "health_path": "/health",
        "startup_timeout_s": 180,
        "upstream_model": "dory2-4b",
        "openai_path": "/v1/chat/completions",
        "anthropic_path": "/v1/messages"
    },
    "max_context": 131072,
    "switch_on_request": true,
    "env": {}
}
"""
from __future__ import annotations

import collections
import contextlib
import http.client
import json
import os
import select
import socket
import subprocess
import threading
import time
import uuid
from urllib.parse import urlsplit

try:
    from serve import lifeline as _lifeline
except Exception:  # pragma: no cover - standalone import fallback
    _lifeline = None


class _ProxyCancelled(Exception):
    pass


def is_http_config(cfg: dict) -> bool:
    return isinstance(cfg, dict) and str(cfg.get("protocol") or "").lower() == "http"


def _wait_readable(sock, timeout_s: float, cancel: threading.Event | None) -> None:
    if sock is None:
        return
    deadline = time.monotonic() + timeout_s
    while True:
        if cancel is not None and cancel.is_set():
            raise _ProxyCancelled()
        left = deadline - time.monotonic()
        if left <= 0:
            raise socket.timeout("upstream HTTP backend timed out")
        try:
            r, _, _ = select.select([sock], [], [], min(0.25, left))
        except (OSError, ValueError):
            return
        if r:
            return


class ExternalHttpEngine:
    """Subprocess manager + streaming HTTP proxy for an external OpenAI/Anthropic-compatible server."""

    is_http_proxy = True

    def __init__(self, cfg: dict, env: dict | None = None, *, lazy: bool = False):
        self.cfg = dict(cfg)
        self.env = dict(env) if env is not None else dict(os.environ)
        self.http_cfg = dict(cfg.get("http") or {})
        self.base_url = str(self.http_cfg.get("base_url") or "http://127.0.0.1:8091").rstrip("/")
        parsed = urlsplit(self.base_url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.scheme = parsed.scheme or "http"
        self.health_path = str(self.http_cfg.get("health_path") or "/health")
        self.openai_path = str(self.http_cfg.get("openai_path") or "/v1/chat/completions")
        self.anthropic_path = str(self.http_cfg.get("anthropic_path") or "/v1/messages")
        self.upstream_model = self.http_cfg.get("upstream_model")
        cwd = cfg.get("cwd") or "."
        exe = str(cfg["exe"])
        self.exe = exe if os.path.isabs(exe) else os.path.abspath(os.path.join(cwd, exe))
        self.cwd = os.path.abspath(cwd)
        self.args = [str(a) for a in (cfg.get("args") or [])]

        self.max_context = int(cfg.get("max_context") or _ctx_from_args(self.args) or 32768)
        self.startup_timeout_s = float(self.http_cfg.get("startup_timeout_s") or 180.0)
        # Scale default request timeout for long 128K prefills (~64 tok/s floor -> 2048s at 131072 ctx)
        self.request_timeout_s = float(self.http_cfg.get("request_timeout_s") or max(600.0, self.max_context / 64.0))
        self.parallel = max(1, int(cfg.get("parallel") or 1))
        self.batch = self.parallel if self.parallel > 1 else 1
        self.eos_ids: frozenset[int] = frozenset()
        self.silence_s = 0.0
        self.spawn = (self.exe, list(self.args))
        self.info = {
            "version": str(cfg.get("backend") or "external-http"),
            "vram": {},
            "vram_elastic": False,
        }

        self.proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._req_lock = threading.Lock()
        self._active_reqs = 0
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=60)
        self._reader_thread: threading.Thread | None = None

        if not lazy:
            self.restart()

    def is_alive(self) -> bool:
        p = self.proc
        return p is not None and p.poll() is None

    def alive(self) -> bool:
        return self.is_alive()

    def _drain_stderr(self, pipe) -> None:
        try:
            for raw in iter(pipe.readline, b""):
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line:
                    self._stderr_tail.append(line)
        except Exception:
            pass

    def _tail_text(self) -> str:
        return "\n".join(list(self._stderr_tail)[-15:])

    def _probe_health(self) -> bool:
        conn_cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(self.host, self.port, timeout=2.0)
        try:
            conn.request("GET", self.health_path)
            resp = conn.getresponse()
            resp.read()
            return 200 <= resp.status < 300
        except OSError:
            return False
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def restart(self) -> None:
        with self._lock:
            self._stop_locked()
            self._stderr_tail.clear()
            cmd = [self.exe, *self.args]
            print(f"[strata-http] starting {self.info['version']}: {' '.join(cmd)}", flush=True)
            popen_fn = (
                (lambda a, **kw: _lifeline.popen(a, role="engine", **kw))
                if _lifeline is not None
                else subprocess.Popen
            )
            self.proc = popen_fn(
                cmd,
                cwd=self.cwd,
                env=self.env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            self._reader_thread = threading.Thread(
                target=self._drain_stderr, args=(self.proc.stderr,), daemon=True
            )
            self._reader_thread.start()

            deadline = time.monotonic() + self.startup_timeout_s
            while time.monotonic() < deadline:
                rc = self.proc.poll()
                if rc is not None:
                    tail = self._tail_text()
                    self.proc = None
                    raise RuntimeError(
                        f"external backend exited with code {rc} during startup"
                        + (f":\n{tail}" if tail else "")
                    )
                if self._probe_health():
                    print(f"[strata-http] ready at {self.base_url} (context {self.max_context})", flush=True)
                    return
                time.sleep(0.25)

            tail = self._tail_text()
            self._stop_locked()
            raise RuntimeError(
                f"external backend did not become healthy within {self.startup_timeout_s:g}s"
                + (f":\n{tail}" if tail else "")
            )

    def _stop_locked(self) -> None:
        p = self.proc
        self.proc = None
        if p is None:
            return
        if p.poll() is None:
            try:
                p.terminate()
                p.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                p.kill()
                try:
                    p.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
            except OSError:
                pass
        if p.stderr is not None:
            try:
                p.stderr.close()
            except OSError:
                pass

    def unload(self) -> None:
        with self._lock:
            self._stop_locked()

    def close(self) -> None:
        self.unload()

    @contextlib.contextmanager
    def _slot_guard(self, cancel: threading.Event | None):
        if self.parallel > 1:
            yield
            return
        while True:
            if cancel is not None and cancel.is_set():
                raise _ProxyCancelled()
            if self._req_lock.acquire(timeout=0.1):
                break
        try:
            if cancel is not None and cancel.is_set():
                raise _ProxyCancelled()
            yield
        finally:
            self._req_lock.release()

    def _open_conn(self):
        conn_cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(self.host, self.port, timeout=self.request_timeout_s)
        conn.connect()
        return conn

    def _post_json_once(self, target_path: str, payload: dict, headers: dict, cancel: threading.Event | None) -> tuple[int, str, bytes]:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers = dict(headers, **{"Content-Length": str(len(body_bytes)), "Accept": "application/json"})
        conn = self._open_conn()
        try:
            conn.request("POST", target_path, body=body_bytes, headers=req_headers)
            _wait_readable(conn.sock, self.request_timeout_s, cancel)
            resp = conn.getresponse()
            ctype = resp.getheader("Content-Type") or "application/json"
            chunks = []
            while True:
                if cancel is not None and cancel.is_set():
                    raise _ProxyCancelled()
                part = resp.read1(16384) if hasattr(resp, "read1") else resp.read(16384)
                if not part:
                    break
                chunks.append(part)
            return resp.status, ctype, b"".join(chunks)
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _run_openai_mcp(self, handler, payload: dict, headers: dict, svc, cancel: threading.Event | None) -> None:
        mcp = getattr(svc, "mcp", None)
        mcp.wait(10)
        own_tools = list(payload.get("tools") or [])
        own_names = {
            (t.get("function") or {}).get("name") or t.get("name")
            for t in own_tools
            if isinstance(t, dict)
        }
        own_names.discard(None)
        extra_tpl = mcp.template_tools(exclude=own_names)
        extra_oai = [{"type": "function", "function": t} for t in extra_tpl]
        mcp_names = {t["name"] for t in extra_tpl}
        if not mcp_names:
            self._forward_direct(handler, self.openai_path, payload, headers, cancel)
            return

        want_stream = bool(payload.get("stream"))
        max_rounds = int((getattr(mcp, "settings", None) or {}).get("max_rounds") or 8)
        work = dict(payload)
        work["tools"] = own_tools + extra_oai
        work["stream"] = False
        messages = [dict(m) if isinstance(m, dict) else m for m in (work.get("messages") or [])]
        work["messages"] = messages
        sse_started = False

        def ensure_sse(status_code: int = 200) -> None:
            nonlocal sse_started
            if sse_started:
                return
            handler.send_response(status_code)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Cache-Control", "no-cache")
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.answer_started = True
            sse_started = True

        def emit_sse(obj: dict) -> None:
            ensure_sse(200)
            handler.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n")
            handler.wfile.flush()

        for round_idx in range(max_rounds):
            status, ctype, raw = self._post_json_once(self.openai_path, work, headers, cancel)
            if status < 200 or status >= 300:
                handler.send_response(status)
                handler.send_header("Content-Type", ctype)
                handler.send_header("Content-Length", str(len(raw)))
                handler.end_headers()
                handler.wfile.write(raw)
                handler.wfile.flush()
                return
            parsed = json.loads(raw.decode("utf-8", errors="replace"))
            choices = parsed.get("choices") or []
            msg = (choices[0].get("message") if choices and isinstance(choices[0], dict) else None) or {}
            tcalls = msg.get("tool_calls") or []
            mcp_calls = [
                tc for tc in tcalls
                if isinstance(tc, dict) and ((tc.get("function") or {}).get("name") in mcp_names)
            ]
            if not mcp_calls or round_idx + 1 >= max_rounds:
                if not want_stream:
                    out_bytes = json.dumps(parsed, ensure_ascii=False).encode("utf-8")
                    handler.send_response(200)
                    handler.send_header("Content-Type", "application/json")
                    handler.send_header("Content-Length", str(len(out_bytes)))
                    handler.end_headers()
                    handler.wfile.write(out_bytes)
                    handler.wfile.flush()
                    return
                cid = parsed.get("id") or f"chatcmpl-{uuid.uuid4().hex[:12]}"
                model_id = parsed.get("model") or work.get("model") or ""
                reasoning = msg.get("reasoning_content") or ""
                content = msg.get("content") or ""
                if reasoning:
                    emit_sse({"id": cid, "object": "chat.completion.chunk", "model": model_id,
                              "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": reasoning}, "finish_reason": None}]})
                if content or tcalls:
                    delta = {"role": "assistant"}
                    if content:
                        delta["content"] = content
                    if tcalls:
                        delta["tool_calls"] = tcalls
                    emit_sse({"id": cid, "object": "chat.completion.chunk", "model": model_id,
                              "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
                fin = (choices[0].get("finish_reason") if choices else None) or "stop"
                emit_sse({"id": cid, "object": "chat.completion.chunk", "model": model_id,
                          "choices": [{"index": 0, "delta": {}, "finish_reason": fin}]})
                ensure_sse(200)
                handler.wfile.write(b"data: [DONE]\n\n")
                handler.wfile.flush()
                return

            messages.append(msg)
            cid = parsed.get("id") or f"chatcmpl-{uuid.uuid4().hex[:12]}"
            model_id = parsed.get("model") or work.get("model") or ""
            for tc in tcalls:
                fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
                tname = fn.get("name") or ""
                raw_args = fn.get("arguments") or "{}"
                try:
                    targs = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except ValueError:
                    targs = {}
                call_id = tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"
                if tname in mcp_names:
                    if want_stream:
                        emit_sse({"id": cid, "object": "chat.completion.chunk", "model": model_id,
                                  "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                                  "strata_mcp": {"phase": "call", "name": tname, "arguments": targs}})
                    res = mcp.call(tname, targs, cancel=cancel)
                    if want_stream:
                        emit_sse({"id": cid, "object": "chat.completion.chunk", "model": model_id,
                                  "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                                  "strata_mcp": {"phase": "result", "name": tname, "ok": res.get("ok"),
                                                 "ms": res.get("ms"), "truncated": res.get("truncated")}})
                    messages.append({"role": "tool", "tool_call_id": call_id, "name": tname, "content": res.get("text") or ""})
                else:
                    messages.append({"role": "tool", "tool_call_id": call_id, "name": tname,
                                     "content": f"error: caller tool {tname!r} cannot run inside server MCP loop"})

    def _forward_direct(self, handler, target_path: str, payload: dict, headers: dict, cancel: threading.Event | None) -> None:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers = dict(
            headers,
            **{
                "Content-Length": str(len(body_bytes)),
                "Accept": "text/event-stream" if payload.get("stream") else "application/json",
            },
        )
        conn = self._open_conn()
        try:
            conn.request("POST", target_path, body=body_bytes, headers=req_headers)
            _wait_readable(conn.sock, self.request_timeout_s, cancel)
            resp = conn.getresponse()
            ctype = resp.getheader("Content-Type") or "application/json"
            is_stream = bool(payload.get("stream")) or "text/event-stream" in ctype.lower()

            if is_stream:
                handler.send_response(resp.status)
                handler.send_header("Content-Type", ctype)
                handler.send_header("Cache-Control", "no-cache")
                handler.send_header("Connection", "close")
                handler.end_headers()
                handler.answer_started = True
                while True:
                    if cancel is not None and cancel.is_set():
                        break
                    _wait_readable(conn.sock, self.request_timeout_s, cancel)
                    chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
                    if not chunk:
                        break
                    handler.wfile.write(chunk)
                    handler.wfile.flush()
            else:
                chunks = []
                while True:
                    if cancel is not None and cancel.is_set():
                        raise _ProxyCancelled()
                    part = resp.read1(16384) if hasattr(resp, "read1") else resp.read(16384)
                    if not part:
                        break
                    chunks.append(part)
                data = b"".join(chunks)
                handler.send_response(resp.status)
                handler.send_header("Content-Type", ctype)
                handler.send_header("Content-Length", str(len(data)))
                handler.end_headers()
                handler.wfile.write(data)
                handler.wfile.flush()
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def proxy(self, handler, dialect: str, req: dict, svc, cancel: threading.Event | None = None) -> None:
        """Forward an OpenAI (/v1/chat/completions) or Anthropic (/v1/messages) request to the subprocess."""
        try:
            with self._slot_guard(cancel):
                if not self.is_alive():
                    self.restart()

                target_path = self.anthropic_path if dialect == "anthropic" else self.openai_path
                payload = dict(req)
                want_mcp = payload.pop("strata_mcp", None) is True and dialect == "openai" and getattr(svc, "mcp", None) is not None
                if self.upstream_model:
                    payload["model"] = self.upstream_model

                # Apply config sampling defaults if the caller did not specify them
                defaults = getattr(svc, "sampling_defaults", None) or {}
                for k in ("temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty"):
                    if k not in payload and k in defaults:
                        payload[k] = defaults[k]

                headers = {"Content-Type": "application/json"}
                if dialect == "anthropic":
                    headers["anthropic-version"] = "2023-06-01"

                with svc.status_lock:
                    self._active_reqs += 1
                    svc.status["busy"] = True
                try:
                    if want_mcp:
                        self._run_openai_mcp(handler, payload, headers, svc, cancel)
                    else:
                        self._forward_direct(handler, target_path, payload, headers, cancel)
                finally:
                    with svc.status_lock:
                        self._active_reqs = max(0, self._active_reqs - 1)
                        svc.status["busy"] = self._active_reqs > 0
                        svc.totals["requests"] = int(svc.totals.get("requests") or 0) + 1
                    svc.last_request_at = time.time()
        except (_ProxyCancelled, BrokenPipeError):
            pass


def _ctx_from_args(args: list[str]) -> int | None:
    for flag in ("--ctx-size", "-c", "--max-model-len", "--max-context", "--ctx"):
        if flag in args[:-1]:
            val = args[args.index(flag) + 1]
            if str(val).isdigit():
                return int(val)
    return None
