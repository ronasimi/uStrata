# uStrata Opt-In Local MCP & Web UI Visuals Integration

Everything in this directory is **strictly opt-in** — `serve/server.py` does not enable MCP servers unless you pass `--mcp-config` (or add `"mcp_servers"` to a `strata-*.json` config).

## Included Capabilities

### 1. Native Streamable-HTTP MCP Server (`strata_local_mcp.py`, ~28 MiB RSS, zero Docker)
Listens on `0.0.0.0:8930/mcp` (LAN-only: `127.0.0.0/8`, `192.168.1.0/24`, `::1`) and exposes:
- **Sandboxed `~/workspace` tools:** `read`, `write`, `edit`, `list_dir`, `find`, `grep`, `bash` (all paths strictly jailed inside `RATATOSKR_MCP_WORKSPACE`).
- **Web search & fetch:** `web_search` (keyless DuckDuckGo) and `web_fetch` (SSRF-protected public HTTP/HTTPS text extraction).
- **Offline Wikipedia (via `kiwix-serve`):** `wiki_search` and `wiki_read` querying a local Kiwix `.zim` library (`RATATOSKR_KIWIX_URL`, default `http://127.0.0.1:8931`).
- **Data-driven charts (`matplotlib`):** `make_chart` (`bar`, `barh`, `line`, `area`, `scatter`, `pie`, `hist`) saving high-DPI PNGs to `~/workspace/charts/` and returning inline MCP `image/png` blocks.
- **Google Cast & YouTube Music (`pychromecast`, `ytmusicapi`, `yt-dlp`, `ffmpeg`):** `cast_list`, `cast_status`, `cast_volume`, `cast_playback`, `cast_play_media`, `cast_play_song` — keeps persistent Cast connections and serves remuxed faststart `.m4a` audio on a dedicated media-only port (`8932`, read-only `/media/*`).

### 2. Web UI Inline Visuals (`terminal/serve/web/visuals.js`)
Completely offline using locally vendored Chart.js (`4.4.7`) and Mermaid (`11.4.1`) in `terminal/serve/web/vendor/`:
- ```` ```chart ```` / ```` ```chartjs ```` — interactive Chart.js graphs with light/dark theming and PNG export.
- ```` ```mermaid ```` — diagrams (flowcharts, sequence, gantt, timeline, mindmap, pie, xychart) with `securityLevel: 'strict'` and SVG export.
- ```` ```infographic ```` — structured JSON infographic cards (KPI tiles, progress/comparison bars, highlight sections), HTML-escaped and theme-aware.

## Quick Opt-In Setup

```bash
# 1. Optional venv for matplotlib / pychromecast / ytmusicapi
python3 -m venv ~/.local/share/ratatoskr-mcp-venv
~/.local/share/ratatoskr-mcp-venv/bin/pip install matplotlib pychromecast ytmusicapi

# 2. Copy and enable the systemd user services
cp tools/mcp/strata-mcp.example.json ~/.config/ratatoskr-mcp/strata-mcp.json
cp tools/mcp/strata-local-mcp.service.example ~/.config/systemd/user/ratatoskr-mcp.service
systemctl --user daemon-reload
systemctl --user enable --now ratatoskr-mcp.service

# 3. Pass --mcp-config to serve/server.py
python serve/server.py --engine strata --config strata-qwen4-swift-quasar.json \
  --port 8080 --host 0.0.0.0 --mcp-config ~/.config/ratatoskr-mcp/strata-mcp.json
```
