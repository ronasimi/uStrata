// serve/web/visuals.js - inline Chart.js graphs, Mermaid diagrams, and JSON infographic cards.
//
// Works completely offline using vendored web/vendor/chartjs and web/vendor/mermaid.
// All rendered outputs are theme-aware (light/dark), toggleable between visual and raw code,
// and include one-click PNG/SVG export buttons.
"use strict";
(function (root) {
  const PALETTE = [
    "#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6",
    "#06b6d4", "#ec4899", "#84cc16", "#f97316", "#6366f1",
  ];
  const PALETTE_ALPHA = [
    "rgba(59,130,246,0.28)", "rgba(16,185,129,0.28)", "rgba(245,158,11,0.28)",
    "rgba(239,68,68,0.28)", "rgba(139,92,246,0.28)", "rgba(6,182,212,0.28)",
    "rgba(236,72,153,0.28)", "rgba(132,204,22,0.28)", "rgba(249,115,22,0.28)",
    "rgba(99,102,241,0.28)",
  ];

  const KIND_RE = {
    chart: /^(?:chart|chartjs)$/i,
    mermaid: /^mermaid$/i,
    infographic: /^infographic$/i,
    genui: /^(?:genui|ui|app|widget|html-app)$/i,
  };

  function kindOf(lang) {
    const l = String(lang || "").trim();
    if (KIND_RE.chart.test(l)) return "chart";
    if (KIND_RE.mermaid.test(l)) return "mermaid";
    if (KIND_RE.infographic.test(l)) return "infographic";
    if (KIND_RE.genui.test(l)) return "genui";
    return null;
  }

  function canRender(lang, code) {
    const k = kindOf(lang);
    if (!k) return false;
    const s = String(code || "").trim();
    if (!s) return false;
    if (k === "chart" || k === "infographic") return s.startsWith("{") && s.endsWith("}");
    return true;
  }

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Normalize either full Chart.js config {type, data, options} or shorthand {type, title, labels, datasets}
  function normalizeChartConfig(raw, theme) {
    const cfg = JSON.parse(raw);
    if (!cfg || typeof cfg !== "object") throw new Error("Chart spec must be a JSON object");
    const type = String(cfg.type || "bar").toLowerCase();
    const data = cfg.data && typeof cfg.data === "object"
      ? JSON.parse(JSON.stringify(cfg.data))
      : { labels: Array.isArray(cfg.labels) ? cfg.labels.slice() : [], datasets: Array.isArray(cfg.datasets) ? JSON.parse(JSON.stringify(cfg.datasets)) : [] };

    if (!Array.isArray(data.datasets) || !data.datasets.length) {
      if (Array.isArray(cfg.values)) {
        data.datasets = [{ label: cfg.label || cfg.title || "Value", data: cfg.values }];
      } else {
        throw new Error("Chart spec needs data.datasets or values");
      }
    }

    const isPie = type === "pie" || type === "doughnut" || type === "polararea";
    data.datasets.forEach((ds, i) => {
      if (isPie) {
        if (!ds.backgroundColor) ds.backgroundColor = (ds.data || []).map((_, j) => PALETTE[j % PALETTE.length]);
        if (!ds.borderWidth) ds.borderWidth = 1;
      } else {
        const c = PALETTE[i % PALETTE.length];
        const ca = PALETTE_ALPHA[i % PALETTE_ALPHA.length];
        if (!ds.borderColor) ds.borderColor = c;
        if (!ds.backgroundColor) ds.backgroundColor = type === "line" ? ca : c;
        if (type === "line" && ds.tension == null) ds.tension = 0.25;
        if (ds.borderWidth == null) ds.borderWidth = type === "line" ? 2.5 : 1;
      }
    });

    const dark = !!(theme && theme.dark);
    const ink = (theme && theme.ink) || (dark ? "#e8eaed" : "#221e1f");
    const grid = dark ? "rgba(255,255,255,0.10)" : "rgba(0,0,0,0.08)";
    const userOpts = cfg.options && typeof cfg.options === "object" ? JSON.parse(JSON.stringify(cfg.options)) : {};
    const plugins = userOpts.plugins || {};
    if (cfg.title && !plugins.title) {
      plugins.title = { display: true, text: String(cfg.title), color: ink, font: { size: 14, weight: "600" } };
    } else if (plugins.title && !plugins.title.color) {
      plugins.title.color = ink;
    }
    plugins.legend = Object.assign({ labels: {} }, plugins.legend);
    plugins.legend.labels = Object.assign({ color: ink }, plugins.legend.labels);

    const options = Object.assign({ responsive: true, maintainAspectRatio: false, animation: false }, userOpts, { plugins });
    if (!isPie && type !== "radar") {
      const scales = options.scales || {};
      for (const axis of ["x", "y"]) {
        scales[axis] = Object.assign({}, scales[axis]);
        scales[axis].ticks = Object.assign({ color: ink }, scales[axis].ticks);
        scales[axis].grid = Object.assign({ color: grid }, scales[axis].grid);
        if (scales[axis].title) scales[axis].title = Object.assign({ color: ink }, scales[axis].title);
      }
      options.scales = scales;
    }
    return { type, data, options };
  }

  function renderInfographicHtml(raw) {
    const spec = JSON.parse(raw);
    if (!spec || typeof spec !== "object") throw new Error("Infographic spec must be a JSON object");
    const parts = ['<div class="st-infographic">'];
    if (spec.title || spec.subtitle || spec.badge) {
      parts.push('<div class="st-infographic__head">');
      if (spec.badge) parts.push(`<span class="st-infographic__badge">${esc(spec.badge)}</span>`);
      if (spec.title) parts.push(`<h3 class="st-infographic__title">${esc(spec.title)}</h3>`);
      if (spec.subtitle) parts.push(`<p class="st-infographic__sub">${esc(spec.subtitle)}</p>`);
      parts.push("</div>");
    }
    if (Array.isArray(spec.kpis) && spec.kpis.length) {
      parts.push('<div class="st-infographic__kpis">');
      for (const k of spec.kpis.slice(0, 8)) {
        const tone = /^(good|warn|bad|accent)$/.test(String(k.tone || "")) ? ` st-kpi--${k.tone}` : "";
        parts.push(
          `<div class="st-kpi${tone}">` +
          `<div class="st-kpi__label">${esc(k.label)}</div>` +
          `<div class="st-kpi__val">${esc(k.value)}</div>` +
          (k.delta ? `<div class="st-kpi__delta">${esc(k.delta)}</div>` : "") +
          "</div>"
        );
      }
      parts.push("</div>");
    }
    if (Array.isArray(spec.bars) && spec.bars.length) {
      const nums = spec.bars.map((b) => Number(b.value) || 0);
      const autoMax = Math.max(...nums, 1);
      parts.push('<div class="st-infographic__bars">');
      spec.bars.slice(0, 12).forEach((b, i) => {
        const val = Number(b.value) || 0;
        const max = Number(b.max) > 0 ? Number(b.max) : autoMax;
        const pct = Math.max(2, Math.min(100, (val / max) * 100));
        const color = PALETTE[i % PALETTE.length];
        const disp = b.display != null ? String(b.display) : `${val}${b.unit ? " " + b.unit : ""}`;
        parts.push(
          `<div class="st-bar">` +
          `<div class="st-bar__row"><span class="st-bar__label">${esc(b.label)}</span><span class="st-bar__val">${esc(disp)}</span></div>` +
          `<div class="st-bar__track"><div class="st-bar__fill" style="width:${pct.toFixed(1)}%;background:${color}"></div></div>` +
          "</div>"
        );
      });
      parts.push("</div>");
    }
    if (Array.isArray(spec.sections) && spec.sections.length) {
      parts.push('<div class="st-infographic__sections">');
      for (const sec of spec.sections.slice(0, 6)) {
        parts.push('<div class="st-info-sec">');
        if (sec.heading) parts.push(`<h4 class="st-info-sec__h">${esc(sec.heading)}</h4>`);
        if (Array.isArray(sec.items)) {
          parts.push('<ul class="st-info-sec__list">');
          for (const it of sec.items.slice(0, 10)) parts.push(`<li>${esc(it)}</li>`);
          parts.push("</ul>");
        } else if (sec.body) {
          parts.push(`<p class="st-info-sec__p">${esc(sec.body)}</p>`);
        }
        parts.push("</div>");
      }
      parts.push("</div>");
    }
    if (spec.footer) parts.push(`<div class="st-infographic__foot">${esc(spec.footer)}</div>`);
    parts.push("</div>");
    return parts.join("");
  }

  let _mermaidSeq = 0;
  let _genuiSeq = 0;
  const _charts = new WeakMap();

  function buildGenUiDoc(raw, theme, widgetId) {
    const dark = !!(theme && theme.dark);
    const vars = dark
      ? "--bg:#111317;--surface:#191d24;--surface2:#222834;--ink:#e8eaed;--muted:#9aa3b2;--accent:#60a5fa;--border:rgba(255,255,255,0.12);"
      : "--bg:#ffffff;--surface:#f7f8fa;--surface2:#eef1f6;--ink:#1b1f24;--muted:#5b6472;--accent:#2563eb;--border:rgba(15,23,42,0.12);";
    const shellCss =
      `<style data-strata-genui>:root{${vars}color-scheme:${dark ? "dark" : "light"}}` +
      `*{box-sizing:border-box}html,body{margin:0;padding:12px;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}` +
      `button,input,select,textarea{font:inherit;color:var(--ink);background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:6px 10px}` +
      `button{cursor:pointer;background:var(--surface2);font-weight:500}button:hover{border-color:var(--accent)}` +
      `button.primary{background:var(--accent);color:#fff;border-color:transparent}` +
      `table{border-collapse:collapse;width:100%}th,td{padding:6px 8px;border-bottom:1px solid var(--border);text-align:left}` +
      `.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:12px}` +
      `</style>`;
    const bridgeJs =
      `<script>(function(){const ID=${JSON.stringify(widgetId)};` +
      `function send(t){if(t==null)return;const s=String(t).trim();if(s)window.parent.postMessage({type:"strata-genui-send",id:ID,text:s},"*");}` +
      `window.genui={send:send,id:ID,dark:${dark ? "true" : "false"}};` +
      `document.addEventListener("click",function(e){const el=e.target&&e.target.closest&&e.target.closest("[data-genui-send]");if(el){e.preventDefault();send(el.getAttribute("data-genui-send"));}});` +
      `let lastH=0;function postH(){const h=Math.ceil(Math.max(document.documentElement.scrollHeight,document.body?document.body.scrollHeight:0));if(h>0&&Math.abs(h-lastH)>2){lastH=h;window.parent.postMessage({type:"strata-genui-height",id:ID,height:h},"*");}}` +
      `window.addEventListener("load",postH);if(window.ResizeObserver){new ResizeObserver(postH).observe(document.documentElement);}setTimeout(postH,60);setTimeout(postH,250);` +
      `})();<\/script>`;
    const trimmed = String(raw || "").trim();
    if (/<!doctype|<html[\s>]/i.test(trimmed)) {
      return trimmed.replace(/<\/head>/i, shellCss + bridgeJs + "</head>");
    }
    return `<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">${shellCss}${bridgeJs}</head><body>${trimmed}</body></html>`;
  }

  function destroyChart(el) {
    const prev = _charts.get(el);
    if (prev) {
      try { prev.destroy(); } catch (e) {}
      _charts.delete(el);
    }
  }

  function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function mountBox(box, theme) {
    const host = box.querySelector(".st-code__visual");
    if (!host) return;
    const lang = host.dataset.vlang || "";
    const kind = kindOf(lang);
    const raw = (box.querySelector("pre") || {}).textContent || "";
    if (!kind || !raw.trim()) return;

    destroyChart(host);
    host.innerHTML = "";

    if (kind === "genui") {
      const wid = "st-genui-" + (++_genuiSeq);
      const wrap = document.createElement("div");
      wrap.className = "st-genui-wrap";
      const iframe = document.createElement("iframe");
      iframe.className = "st-genui-frame";
      iframe.dataset.genuiId = wid;
      iframe.setAttribute("sandbox", "allow-scripts allow-forms");
      iframe.setAttribute("referrerpolicy", "no-referrer");
      iframe.setAttribute("title", "Interactive GenUI widget");
      iframe.srcdoc = buildGenUiDoc(raw, theme, wid);
      const reload = document.createElement("button");
      reload.type = "button";
      reload.className = "st-btn st-btn--secondary st-visual-dl";
      reload.textContent = "↻";
      reload.title = "Reload widget";
      reload.addEventListener("click", () => {
        iframe.srcdoc = buildGenUiDoc(raw, theme, wid);
      });
      wrap.appendChild(iframe);
      wrap.appendChild(reload);
      host.appendChild(wrap);
      host.dataset.mountedKey = lang + "\0" + raw;
      return;
    }

    if (kind === "infographic") {
      try {
        host.innerHTML = renderInfographicHtml(raw);
        host.dataset.mountedKey = lang + "\0" + raw;
      } catch (e) {
        host.innerHTML = `<div class="st-visual-err">Infographic JSON error: ${esc(e.message)}</div>`;
      }
      return;
    }

    if (kind === "chart") {
      if (typeof root.Chart !== "function") {
        host.innerHTML = '<div class="st-visual-err">Chart.js is still loading...</div>';
        setTimeout(() => { if (typeof root.Chart === "function") mountBox(box, theme); }, 250);
        return;
      }
      try {
        const cfg = normalizeChartConfig(raw, theme);
        const wrap = document.createElement("div");
        wrap.className = "st-chart-wrap";
        const canvas = document.createElement("canvas");
        wrap.appendChild(canvas);
        const dl = document.createElement("button");
        dl.type = "button";
        dl.className = "st-btn st-btn--secondary st-visual-dl";
        dl.textContent = "PNG";
        dl.title = "Download chart as PNG";
        dl.addEventListener("click", () => {
          canvas.toBlob((b) => { if (b) downloadBlob(b, "chart.png"); }, "image/png");
        });
        wrap.appendChild(dl);
        host.appendChild(wrap);
        const inst = new root.Chart(canvas.getContext("2d"), cfg);
        _charts.set(host, inst);
        host.dataset.mountedKey = lang + "\0" + raw;
      } catch (e) {
        host.innerHTML = `<div class="st-visual-err">Chart error: ${esc(e.message)}</div>`;
      }
      return;
    }

    if (kind === "mermaid") {
      if (!root.mermaid || typeof root.mermaid.render !== "function") {
        host.innerHTML = '<div class="st-visual-err">Mermaid is still loading...</div>';
        setTimeout(() => { if (root.mermaid) mountBox(box, theme); }, 300);
        return;
      }
      const dark = !!(theme && theme.dark);
      try {
        root.mermaid.initialize({
          startOnLoad: false,
          securityLevel: "strict",
          theme: dark ? "dark" : "default",
        });
        const id = "st-mmd-" + (++_mermaidSeq);
        Promise.resolve(root.mermaid.render(id, raw)).then((res) => {
          const svg = typeof res === "string" ? res : (res && res.svg) || "";
          const wrap = document.createElement("div");
          wrap.className = "st-mermaid-wrap";
          wrap.innerHTML = svg;
          const dl = document.createElement("button");
          dl.type = "button";
          dl.className = "st-btn st-btn--secondary st-visual-dl";
          dl.textContent = "SVG";
          dl.title = "Download diagram as SVG";
          dl.addEventListener("click", () => {
            downloadBlob(new Blob([svg], { type: "image/svg+xml;charset=utf-8" }), "diagram.svg");
          });
          wrap.appendChild(dl);
          host.innerHTML = "";
          host.appendChild(wrap);
          host.dataset.mountedKey = lang + "\0" + raw;
        }).catch((e) => {
          host.innerHTML = `<div class="st-visual-err">Mermaid syntax error: ${esc(e && e.message ? e.message : e)}</div>`;
        });
      } catch (e) {
        host.innerHTML = `<div class="st-visual-err">Mermaid error: ${esc(e.message)}</div>`;
      }
    }
  }

  function snapshot(container) {
    const map = new Map();
    if (!container) return map;
    for (const host of container.querySelectorAll(".st-code[data-visual='true'] > .st-code__visual")) {
      const k = host.dataset.mountedKey;
      if (!k) continue;
      let list = map.get(k);
      if (!list) { list = []; map.set(k, list); }
      list.push(host);
    }
    return map;
  }

  function hydrate(container, theme, snap) {
    if (!container) return;
    for (const box of container.querySelectorAll(".st-code[data-visual='true']")) {
      const host = box.querySelector(".st-code__visual");
      const raw = (box.querySelector("pre") || {}).textContent || "";
      const key = (host ? host.dataset.vlang || "" : "") + "\0" + raw;
      if (snap && snap.has(key)) {
        const list = snap.get(key);
        if (list && list.length) {
          const prev = list.shift();
          if (host && prev) { host.replaceWith(prev); continue; }
        }
      }
      mountBox(box, theme);
    }
  }

  function refreshAll(theme) {
    if (typeof document === "undefined") return;
    for (const box of document.querySelectorAll(".st-code[data-visual='true']")) {
      mountBox(box, theme);
    }
  }

  const api = { kindOf, canRender, normalizeChartConfig, renderInfographicHtml, buildGenUiDoc, snapshot, hydrate, refreshAll, mountBox };
  root.StrataVisuals = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
