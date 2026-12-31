# μStrata Inference Monitor (Pi Roam Plugin)

A native Pi Roam v1 plugin (`ron.inference-monitor`) that polls a μStrata-compatible `/metrics` endpoint and renders the same dashboard layout as the μStrata Web UI Monitor tab:

- **Model state card** with 6-badge state strip (`Idle`, `Unloaded`, `Reading`, `Generating`, `Queued`, `Error`), progress bar, and live connection/refresh status.
- **9-card responsive metrics grid** (`Model`, `Speed` decode/prefill with dual sparkline + `min · max`, `GPU load`, `VRAM`, `GPU temp`, `Power`, `PCIe`, `CPU`, `Disk read`) with inline filled-area sparklines.
- **2-column monitor row** with the 270° circular **Context fill** SVG donut gauge (`Cached`, `Reading`, `Answer`, `Free`) + `Experts in VRAM` / `System RAM` / `GPU temperature` bars on the left, and the **Recent requests** table + run totals on the right.
- **Conversation cache** card with parked slot & RAM budget bars and reuse statistics.

## Install in Pi Roam

```sh
pi-roam plugin install /path/to/ustrata/plugins/pi-roam-inference-monitor --yes
```

Configure the endpoint URL (default `http://ratatoskr:8080`) and optional Bearer API key in the thing's **Settings** panel.

## Develop & Test

```sh
npm install --ignore-scripts
npm run format
npm run check
npm test
```
