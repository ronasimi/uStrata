"""serve/pi_mcp.py - pi-equivalent coding tools as a stdlib-only stdio MCP server (Windows/PowerShell first).

Tools exposed (model sees them as `pi__<tool>` when registered under `"pi"` in mcp_servers / --mcp-config):
  - read        Read file contents with optional 1-indexed `offset` and `limit`
  - write       Write (create or overwrite) a file, creating parent directories
  - edit        Exact single-match search-and-replace (preserves CRLF/LF, returns unified diff)
  - powershell  Run a PowerShell command (prefers `pwsh`, falls back to `powershell.exe` on Windows)
  - grep        Search file contents (uses `rg` when available, pure-Python fallback otherwise)
  - find        Find files matching a glob pattern
  - ls          List directory entries

Usage:
    python serve/pi_mcp.py --root C:\\path\\to\\workspace
    python serve/pi_mcp.py --root C:\\path\\to\\workspace --allow-outside-root
"""
from __future__ import annotations

import argparse
import difflib
import fnmatch
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

try:
    from serve.pi_web import WEB_TOOLS, WebError, WebToolset
except ImportError:
    from pi_web import WEB_TOOLS, WebError, WebToolset

PROTOCOL = "2025-06-18"
SERVER_INFO = {"name": "pi-windows", "version": "0.1.0"}

SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
    "target",
}

DEFAULT_MAX_CHARS = 18000
DEFAULT_READ_LIMIT = 2000
DEFAULT_SHELL_TIMEOUT = 60
MAX_SHELL_TIMEOUT = 600
MAX_GREP_FILE_BYTES = 2 * 1024 * 1024

TOOLS = [
    {
        "name": "read",
        "description": (
            "Read the contents of a text file. Output is truncated to the requested line range or character limit. "
            "Use offset (1-indexed line number) and limit to read large files in chunks."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file (relative to workspace root or absolute)."},
                "offset": {"type": "integer", "description": "1-indexed line number to start reading from (default: 1)."},
                "limit": {"type": "integer", "description": "Maximum number of lines to return (default: 2000)."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write",
        "description": (
            "Write content to a file. Creates the file and any missing parent directories if they do not exist, "
            "or overwrites the file if it already exists."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to write."},
                "content": {"type": "string", "description": "Full text content to write to the file."},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "edit",
        "description": (
            "Edit a file by replacing exact text. oldText must match uniquely in the file (include surrounding lines "
            "if needed). Preserves existing CRLF/LF line endings."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to edit."},
                "oldText": {"type": "string", "description": "Exact text to find and replace (must appear exactly once)."},
                "newText": {"type": "string", "description": "Replacement text."},
            },
            "required": ["path", "oldText", "newText"],
        },
    },
    {
        "name": "powershell",
        "description": (
            "Execute a PowerShell command in the workspace and return combined stdout and stderr along with the exit code. "
            "Output is tail-truncated if it exceeds the character limit."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "PowerShell command or script block to execute."},
                "timeout": {
                    "type": "integer",
                    "description": f"Timeout in seconds (default: {DEFAULT_SHELL_TIMEOUT}, max: {MAX_SHELL_TIMEOUT}).",
                },
                "cwd": {"type": "string", "description": "Optional working directory (relative to workspace root or absolute)."},
            },
            "required": ["command"],
        },
    },
    {
        "name": "grep",
        "description": (
            "Search file contents for a regular expression (or literal string) and return matching lines with file paths "
            "and line numbers."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regex pattern (or literal text when literal=true)."},
                "path": {"type": "string", "description": "File or directory to search (default: workspace root)."},
                "glob": {"type": "string", "description": "Optional filename glob filter, e.g. '*.py' or '*.ts'."},
                "ignoreCase": {"type": "boolean", "description": "Case-insensitive search (default: false)."},
                "literal": {"type": "boolean", "description": "Treat pattern as a literal string instead of regex (default: false)."},
                "context": {"type": "integer", "description": "Number of context lines before and after each match (default: 0)."},
                "limit": {"type": "integer", "description": "Maximum number of matching lines to return (default: 100)."},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "find",
        "description": "Find files and directories matching a glob pattern (e.g. '*.py', '**/*.json').",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Glob pattern to match against filenames or relative paths."},
                "path": {"type": "string", "description": "Directory to search in (default: workspace root)."},
                "limit": {"type": "integer", "description": "Maximum number of results to return (default: 200)."},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "ls",
        "description": "List entries in a directory sorted alphabetically (directories end with '/').",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory to list (default: workspace root)."},
                "limit": {"type": "integer", "description": "Maximum number of entries to return (default: 500)."},
            },
        },
    },
    *WEB_TOOLS,
]


class ToolError(RuntimeError):
    pass


def _text_result(text: str, is_error: bool = False) -> dict:
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def _kill_process_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return
        except Exception:
            pass
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            try:
                proc.wait(timeout=1.5)
                return
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                return
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass


class PiToolset:
    def __init__(
        self,
        root: Path,
        allow_outside_root: bool = False,
        max_chars: int = DEFAULT_MAX_CHARS,
        shell_override: str | None = None,
    ):
        self.root = root.resolve()
        self.allow_outside_root = allow_outside_root
        self.max_chars = max(1000, int(max_chars))
        self.shell_override = shell_override
        self.web = WebToolset(max_chars=self.max_chars)

    def resolve_path(self, raw: str | None, default_to_root: bool = False) -> Path:
        if raw is None or str(raw).strip() == "":
            if default_to_root:
                return self.root
            raise ToolError("path is required")
        cleaned = str(raw).strip()
        if cleaned.startswith("@"):
            cleaned = cleaned[1:]
        p = Path(cleaned).expanduser()
        if not p.is_absolute():
            p = self.root / p
        resolved = p.resolve()
        if not self.allow_outside_root:
            try:
                resolved.relative_to(self.root)
            except ValueError:
                raise ToolError(
                    f"path {raw!r} resolves outside workspace root {str(self.root)!r}. "
                    "Start pi_mcp.py with --allow-outside-root to permit external paths."
                ) from None
        return resolved

    def _rel(self, p: Path) -> str:
        try:
            rel = p.relative_to(self.root).as_posix()
            return rel or "."
        except ValueError:
            return str(p)

    # ------------------------------------------------------------------ read
    def tool_read(self, args: dict) -> str:
        path = self.resolve_path(args.get("path"))
        if not path.exists():
            raise ToolError(f"file not found: {self._rel(path)}")
        if path.is_dir():
            raise ToolError(f"{self._rel(path)} is a directory; use ls instead")

        offset = int(args.get("offset") or 1)
        limit = int(args.get("limit") or DEFAULT_READ_LIMIT)
        if offset < 1:
            raise ToolError("offset must be >= 1")
        if limit < 1:
            raise ToolError("limit must be >= 1")

        raw = path.read_bytes()
        if b"\x00" in raw[:8192]:
            raise ToolError(f"{self._rel(path)} appears to be a binary file ({len(raw):,} bytes)")

        text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines = lines[:-1]
        total = len(lines)
        if total == 0:
            return f"[empty file: {self._rel(path)}]"
        if offset > total:
            raise ToolError(f"offset {offset} is beyond end of file ({total} lines)")

        start_idx = offset - 1
        end_idx = min(total, start_idx + limit)

        out_lines: list[str] = []
        used = 0
        truncated_by_chars = False
        for i in range(start_idx, end_idx):
            line = lines[i]
            add = len(line) + 1
            if out_lines and used + add > self.max_chars:
                truncated_by_chars = True
                break
            if not out_lines and len(line) > self.max_chars:
                out_lines.append(line[: self.max_chars])
                truncated_by_chars = True
                break
            out_lines.append(line)
            used += add

        shown_end = start_idx + len(out_lines)
        body = "\n".join(out_lines)
        if shown_end < total or truncated_by_chars:
            reason = "character limit" if truncated_by_chars else "line limit"
            body += (
                f"\n\n[Showing lines {offset}-{shown_end} of {total} ({reason}). "
                f"Use offset={shown_end + 1} to continue.]"
            )
        return body

    # ------------------------------------------------------------------ write
    def tool_write(self, args: dict) -> str:
        path = self.resolve_path(args.get("path"))
        content = args.get("content")
        if not isinstance(content, str):
            raise ToolError("content must be a string")
        if path.exists() and path.is_dir():
            raise ToolError(f"{self._rel(path)} is a directory")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8"))
        line_count = content.count("\n") + (0 if not content or content.endswith("\n") else 1)
        return f"Successfully wrote {len(content.encode('utf-8')):,} bytes ({line_count} lines) to {self._rel(path)}"

    # ------------------------------------------------------------------ edit
    def tool_edit(self, args: dict) -> str:
        path = self.resolve_path(args.get("path"))
        old_text = args.get("oldText")
        new_text = args.get("newText")
        if not isinstance(old_text, str) or old_text == "":
            raise ToolError("oldText must be a non-empty string")
        if not isinstance(new_text, str):
            raise ToolError("newText must be a string")
        if not path.exists():
            raise ToolError(f"file not found: {self._rel(path)}")
        if path.is_dir():
            raise ToolError(f"{self._rel(path)} is a directory")

        raw = path.read_bytes()
        if b"\x00" in raw[:8192]:
            raise ToolError(f"{self._rel(path)} appears to be a binary file")

        has_bom = raw.startswith(b"\xef\xbb\xbf")
        original = (raw[3:] if has_bom else raw).decode("utf-8", errors="strict")
        line_ending = "\r\n" if "\r\n" in original else "\n"

        norm_content = original.replace("\r\n", "\n")
        norm_old = old_text.replace("\r\n", "\n")
        norm_new = new_text.replace("\r\n", "\n")

        count = norm_content.count(norm_old)
        if count == 0:
            raise ToolError(
                f"Could not find exact oldText in {self._rel(path)}. "
                "The text must match exactly including whitespace and indentation."
            )
        if count > 1:
            raise ToolError(
                f"Found {count} occurrences of oldText in {self._rel(path)}. "
                "Include more surrounding context so oldText matches uniquely."
            )
        if norm_old == norm_new:
            raise ToolError("newText is identical to oldText; no changes made")

        updated_norm = norm_content.replace(norm_old, norm_new, 1)
        updated_final = updated_norm.replace("\n", line_ending) if line_ending == "\r\n" else updated_norm
        out_bytes = (b"\xef\xbb\xbf" if has_bom else b"") + updated_final.encode("utf-8")
        path.write_bytes(out_bytes)

        diff = "".join(
            difflib.unified_diff(
                norm_content.splitlines(keepends=True),
                updated_norm.splitlines(keepends=True),
                fromfile=f"a/{self._rel(path)}",
                tofile=f"b/{self._rel(path)}",
                n=3,
            )
        )
        if len(diff) > self.max_chars - 200:
            diff = diff[: self.max_chars - 200] + "\n... [diff truncated]"
        return f"Successfully edited {self._rel(path)}\n\n{diff}".rstrip()

    # ------------------------------------------------------------------ powershell
    def _shell_command(self, command: str) -> list[str]:
        if self.shell_override:
            exe = self.shell_override
            name = Path(exe).name.lower()
            if "pwsh" in name or "powershell" in name:
                preamble = (
                    "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
                    "$OutputEncoding = [System.Text.Encoding]::UTF8; "
                )
                return [exe, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", preamble + command]
            return [exe, "-c", command]

        if os.name == "nt":
            exe = shutil.which("pwsh") or shutil.which("powershell") or "powershell.exe"
            preamble = (
                "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
                "$OutputEncoding = [System.Text.Encoding]::UTF8; "
            )
            return [exe, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", preamble + command]

        pwsh = shutil.which("pwsh")
        if pwsh:
            return [pwsh, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", command]
        bash = shutil.which("bash") or "/bin/sh"
        return [bash, "-c", command]

    def tool_powershell(self, args: dict, cancel_event: threading.Event | None = None) -> str:
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ToolError("command must be a non-empty string")
        timeout = int(args.get("timeout") or DEFAULT_SHELL_TIMEOUT)
        timeout = max(1, min(timeout, MAX_SHELL_TIMEOUT))
        cwd = self.resolve_path(args.get("cwd"), default_to_root=True)
        if not cwd.exists() or not cwd.is_dir():
            raise ToolError(f"cwd is not an existing directory: {self._rel(cwd)}")

        argv = self._shell_command(command)
        extra: dict = {}
        if os.name == "nt":
            extra["creationflags"] = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            )
        else:
            extra["start_new_session"] = True

        try:
            proc = subprocess.Popen(
                argv,
                cwd=str(cwd),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                **extra,
            )
        except OSError as e:
            raise ToolError(f"failed to start shell ({argv[0]}): {e}") from None

        chunks: list[bytes] = []

        def _drain():
            assert proc.stdout is not None
            try:
                while True:
                    block = proc.stdout.read(8192)
                    if not block:
                        break
                    chunks.append(block)
            except OSError:
                pass

        reader = threading.Thread(target=_drain, daemon=True)
        reader.start()

        deadline = time.monotonic() + timeout
        timed_out = False
        cancelled = False
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                _kill_process_tree(proc)
                break
            if time.monotonic() > deadline:
                timed_out = True
                _kill_process_tree(proc)
                break
            time.sleep(0.05)

        reader.join(timeout=2.0)
        output = b"".join(chunks).decode("utf-8", errors="replace").replace("\r\n", "\n")

        if len(output) > self.max_chars:
            omitted = len(output) - self.max_chars
            output = f"[... {omitted:,} leading characters truncated ...]\n" + output[-self.max_chars :]

        if cancelled:
            raise ToolError(f"command cancelled\n{output}".rstrip())
        if timed_out:
            raise ToolError(f"command timed out after {timeout}s\n{output}".rstrip())

        code = proc.returncode
        body = output.rstrip("\n") if output.strip() else "(no output)"
        if code != 0:
            raise ToolError(f"Command exited with code {code}\n{body}")
        return body

    # ------------------------------------------------------------------ grep
    def tool_grep(self, args: dict) -> str:
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or pattern == "":
            raise ToolError("pattern must be a non-empty string")
        target = self.resolve_path(args.get("path"), default_to_root=True)
        if not target.exists():
            raise ToolError(f"path not found: {self._rel(target)}")

        glob_pat = args.get("glob")
        ignore_case = bool(args.get("ignoreCase", False))
        literal = bool(args.get("literal", False))
        context = max(0, min(int(args.get("context") or 0), 10))
        limit = max(1, min(int(args.get("limit") or 100), 1000))

        rg = shutil.which("rg")
        if rg:
            return self._grep_rg(rg, pattern, target, glob_pat, ignore_case, literal, context, limit)
        return self._grep_py(pattern, target, glob_pat, ignore_case, literal, context, limit)

    def _grep_rg(
        self,
        rg: str,
        pattern: str,
        target: Path,
        glob_pat: str | None,
        ignore_case: bool,
        literal: bool,
        context: int,
        limit: int,
    ) -> str:
        cmd = [rg, "--line-number", "--color=never", "--no-heading", "--with-filename"]
        if ignore_case:
            cmd.append("--ignore-case")
        if literal:
            cmd.append("--fixed-strings")
        if context > 0:
            cmd.extend(["-C", str(context)])
        if glob_pat:
            cmd.extend(["--glob", str(glob_pat)])
        cmd.extend(["--", pattern, str(target)])

        extra = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {}
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30, **extra)
        if proc.returncode not in (0, 1):
            raise ToolError(proc.stderr.strip() or f"rg failed with exit code {proc.returncode}")
        if not proc.stdout.strip():
            return "No matches found."

        lines = proc.stdout.splitlines()
        rel_lines = []
        root_str = str(self.root)
        for line in lines:
            if line.startswith(root_str):
                trimmed = line[len(root_str) :].lstrip("\\/")
                rel_lines.append(trimmed.replace("\\", "/", 1) if os.name == "nt" else trimmed)
            else:
                rel_lines.append(line)

        truncated = len(rel_lines) > limit
        shown = rel_lines[:limit]
        out = "\n".join(shown)
        if len(out) > self.max_chars:
            out = out[: self.max_chars] + "\n[... truncated]"
        elif truncated:
            out += f"\n\n[Showing first {limit} lines of {len(rel_lines)} matches. Narrow path/glob or raise limit.]"
        return out

    def _grep_py(
        self,
        pattern: str,
        target: Path,
        glob_pat: str | None,
        ignore_case: bool,
        literal: bool,
        context: int,
        limit: int,
    ) -> str:
        flags = re.IGNORECASE if ignore_case else 0
        try:
            rx = re.compile(re.escape(pattern) if literal else pattern, flags)
        except re.error as e:
            raise ToolError(f"invalid regex pattern: {e}") from None

        files: list[Path] = []
        if target.is_file():
            files = [target]
        else:
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
                for fn in sorted(filenames):
                    if glob_pat and not fnmatch.fnmatch(fn, str(glob_pat)):
                        continue
                    files.append(Path(dirpath) / fn)

        out_lines: list[str] = []
        match_count = 0
        hit_limit = False

        for fp in files:
            try:
                if fp.stat().st_size > MAX_GREP_FILE_BYTES:
                    continue
                raw = fp.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:4096]:
                continue
            lines = raw.decode("utf-8", errors="replace").splitlines()
            rel = self._rel(fp)
            matched_indices = [i for i, ln in enumerate(lines) if rx.search(ln)]
            if not matched_indices:
                continue
            emitted: set[int] = set()
            for idx in matched_indices:
                match_count += 1
                if match_count > limit:
                    hit_limit = True
                    break
                lo = max(0, idx - context)
                hi = min(len(lines) - 1, idx + context)
                for j in range(lo, hi + 1):
                    if j in emitted:
                        continue
                    emitted.add(j)
                    sep = ":" if j == idx else "-"
                    out_lines.append(f"{rel}:{j + 1}{sep}{lines[j]}")
            if hit_limit:
                break

        if not out_lines:
            return "No matches found."
        out = "\n".join(out_lines)
        if len(out) > self.max_chars:
            out = out[: self.max_chars] + "\n[... truncated]"
        elif hit_limit:
            out += f"\n\n[Reached limit of {limit} matches. Narrow path/glob or raise limit.]"
        return out

    # ------------------------------------------------------------------ find
    def tool_find(self, args: dict) -> str:
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or not pattern.strip():
            raise ToolError("pattern must be a non-empty string")
        base = self.resolve_path(args.get("path"), default_to_root=True)
        if not base.exists():
            raise ToolError(f"path not found: {self._rel(base)}")
        if not base.is_dir():
            raise ToolError(f"{self._rel(base)} is not a directory")
        limit = max(1, min(int(args.get("limit") or 200), 2000))

        pat = pattern.strip().replace("\\", "/")
        has_slash = "/" in pat
        matches: list[str] = []
        hit_limit = False

        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            dp = Path(dirpath)
            for name in sorted(filenames):
                fp = dp / name
                rel_from_base = fp.relative_to(base).as_posix()
                matched = (
                    fnmatch.fnmatch(rel_from_base, pat)
                    or (pat.startswith("**/") and fnmatch.fnmatch(rel_from_base, pat[3:]))
                    or (not has_slash and fnmatch.fnmatch(name, pat))
                )
                if matched:
                    matches.append(rel_from_base)
                    if len(matches) >= limit:
                        hit_limit = True
                        break
            if hit_limit:
                break

        if not matches:
            return "No files found matching pattern."
        out = "\n".join(matches)
        if hit_limit:
            out += f"\n\n[Reached limit of {limit} files. Narrow path or pattern.]"
        return out

    # ------------------------------------------------------------------ ls
    def tool_ls(self, args: dict) -> str:
        target = self.resolve_path(args.get("path"), default_to_root=True)
        if not target.exists():
            raise ToolError(f"path not found: {self._rel(target)}")
        if not target.is_dir():
            raise ToolError(f"{self._rel(target)} is not a directory")
        limit = max(1, min(int(args.get("limit") or 500), 5000))

        entries = sorted(target.iterdir(), key=lambda p: p.name.lower())
        shown = entries[:limit]
        lines = [p.name + ("/" if p.is_dir() else "") for p in shown]
        if not lines:
            return "(empty directory)"
        out = "\n".join(lines)
        if len(entries) > limit:
            out += f"\n\n[Showing {limit} of {len(entries)} entries.]"
        return out

    # ------------------------------------------------------------------ dispatch
    def call(self, name: str, args: dict, cancel_event: threading.Event | None = None) -> dict:
        try:
            if name == "read":
                return _text_result(self.tool_read(args))
            if name == "write":
                return _text_result(self.tool_write(args))
            if name == "edit":
                return _text_result(self.tool_edit(args))
            if name == "powershell":
                return _text_result(self.tool_powershell(args, cancel_event=cancel_event))
            if name == "grep":
                return _text_result(self.tool_grep(args))
            if name == "find":
                return _text_result(self.tool_find(args))
            if name == "ls":
                return _text_result(self.tool_ls(args))
            if name == "web_search":
                return _text_result(self.web.tool_web_search(args))
            if name == "fetch_content":
                return _text_result(self.web.tool_fetch_content(args))
            if name == "get_search_content":
                return _text_result(self.web.tool_get_search_content(args))
            return {"_unknown": name}
        except (ToolError, WebError) as e:
            return _text_result(str(e), is_error=True)
        except Exception as e:
            return _text_result(f"{type(e).__name__}: {e}", is_error=True)


def run_stdio(toolset: PiToolset) -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    out_lock = threading.Lock()
    active_lock = threading.Lock()
    active_cancels: dict = {}

    def send(payload: dict) -> None:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with out_lock:
            sys.stdout.write(line)
            sys.stdout.flush()

    def handle_call(msg: dict) -> None:
        rid = msg.get("id")
        params = msg.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "arguments must be an object"}})
            return

        cancel_ev = threading.Event()
        with active_lock:
            active_cancels[rid] = cancel_ev
        try:
            res = toolset.call(str(name or ""), args, cancel_event=cancel_ev)
        finally:
            with active_lock:
                active_cancels.pop(rid, None)

        if cancel_ev.is_set():
            return
        if "_unknown" in res:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": f"unknown tool: {name}"}})
            return
        send({"jsonrpc": "2.0", "id": rid, "result": res})

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict):
            continue

        method = msg.get("method")
        rid = msg.get("id")
        params = msg.get("params") or {}

        if "id" not in msg:
            if method == "notifications/cancelled":
                target_id = params.get("requestId")
                with active_lock:
                    ev = active_cancels.get(target_id)
                if ev is not None:
                    ev.set()
            continue

        if method == "initialize":
            send(
                {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {
                        "protocolVersion": params.get("protocolVersion", PROTOCOL),
                        "capabilities": {"tools": {}},
                        "serverInfo": SERVER_INFO,
                    },
                }
            )
        elif method == "ping":
            send({"jsonrpc": "2.0", "id": rid, "result": {}})
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            threading.Thread(target=handle_call, args=(msg,), daemon=True).start()
        else:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"method not found: {method}"}})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="pi-equivalent coding tools MCP server (stdio, Windows/PowerShell).")
    ap.add_argument(
        "--root",
        default=os.environ.get("PI_MCP_ROOT") or os.getcwd(),
        help="Workspace root directory (default: $PI_MCP_ROOT or current working directory).",
    )
    ap.add_argument(
        "--allow-outside-root",
        action="store_true",
        help="Allow file tools to access paths outside --root.",
    )
    ap.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help=f"Maximum characters per tool response before truncation (default: {DEFAULT_MAX_CHARS}).",
    )
    ap.add_argument(
        "--shell",
        default=None,
        help="Optional explicit shell executable (default: pwsh or powershell.exe on Windows).",
    )
    ns = ap.parse_args(argv)
    toolset = PiToolset(
        root=Path(ns.root),
        allow_outside_root=ns.allow_outside_root,
        max_chars=ns.max_chars,
        shell_override=ns.shell,
    )
    run_stdio(toolset)


if __name__ == "__main__":
    main()
