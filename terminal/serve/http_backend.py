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
import http.client
import json
import os
import subprocess
import threading
import time
from urllib.parse import urlsplit


def is_http_config(cfg: dict) -> bool:
    return isinstance(cfg, dict) and str(cfg.get("protocol") or "").lower() == "http"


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
        self.startup_timeout_s = float(self.http_cfg.get("startup_timeout_s") or 180.0)
        self.request_timeout_s = float(self.http_cfg.get("request_timeout_s") or 600.0)

        cwd = cfg.get("cwd") or "."
        exe = str(cfg["exe"])
        self.exe = exe if os.path.isabs(exe) else os.path.abspath(os.path.join(cwd, exe))
        self.cwd = os.path.abspath(cwd)
        self.args = [str(a) for a in (cfg.get("args") or [])]

        self.max_context = int(cfg.get("max_context") or _ctx_from_args(self.args) or 32768)
        self.batch = 1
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
            self.proc = subprocess.Popen(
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

    def proxy(self, handler, dialect: str, req: dict, svc, cancel: threading.Event | None = None) -> None:
        """Forward an OpenAI (/v1/chat/completions) or Anthropic (/v1/messages) request to the subprocess."""
        if not self.is_alive():
            self.restart()

        target_path = self.anthropic_path if dialect == "anthropic" else self.openai_path
        payload = dict(req)
        payload.pop("strata_mcp", None)
        if self.upstream_model:
            payload["model"] = self.upstream_model

        # Apply config sampling defaults if the caller did not specify them
        defaults = getattr(svc, "sampling_defaults", None) or {}
        for k in ("temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty"):
            if k not in payload and k in defaults:
                payload[k] = defaults[k]

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Content-Length": str(len(body_bytes)),
            "Accept": "text/event-stream" if payload.get("stream") else "application/json",
        }
        if dialect == "anthropic":
            headers["anthropic-version"] = "2023-06-01"

        conn_cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(self.host, self.port, timeout=self.request_timeout_s)

        with svc.status_lock:
            svc.status["busy"] = True
        try:
            conn.request("POST", target_path, body=body_bytes, headers=headers)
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
                    chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
                    if not chunk:
                        break
                    handler.wfile.write(chunk)
                    handler.wfile.flush()
            else:
                data = resp.read()
                handler.send_response(resp.status)
                handler.send_header("Content-Type", ctype)
                handler.send_header("Content-Length", str(len(data)))
                handler.end_headers()
                handler.wfile.write(data)
                handler.wfile.flush()
        except BrokenPipeError:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass
            with svc.status_lock:
                svc.status["busy"] = False
                svc.totals["requests"] = int(svc.totals.get("requests") or 0) + 1
            svc.last_request_at = time.time()


def _ctx_from_args(args: list[str]) -> int | None:
    for flag in ("--ctx-size", "-c", "--max-model-len", "--max-context", "--ctx"):
        if flag in args[:-1]:
            val = args[args.index(flag) + 1]
            if str(val).isdigit():
                return int(val)
    return None
