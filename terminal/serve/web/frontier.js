// serve/web/frontier.js - Frontier WebUI capabilities for uStrata:
//   1. Personas / Projects & Deep Research system prompt presets (persisted in localStorage)
//   2. Side-panel Artifacts / Split Canvas (expand chart/mermaid/infographic/svg/html/code side-by-side)
//   3. Offline syntax highlighting via vendored highlight.js
//   4. Voice input (Web Speech API STT) & Read-Aloud (speechSynthesis TTS)
//   5. PDF upload text extraction helper (/api/extract)
"use strict";
(function (root) {
  const STORAGE_KEY = "strata.frontier.preset";
  const CUSTOM_KEY = "strata.frontier.customPrompt";

  const PRESETS = [
    { id: "default", label: "Default", prompt: "" },
    {
      id: "research",
      label: "Deep Research",
      prompt:
        "You are a thorough Deep Research analyst. Plan multi-step queries using available web search (exa / web_search), " +
        "web_fetch (which attaches lead images inline), and offline Wikipedia (wiki_search / wiki_read). " +
        "Cross-verify claims across multiple sources, cite sources inline as [1], [2], and finish with a clear visual summary " +
        "using a fenced ```infographic or ```chart block when quantitative data is present.",
    },
    {
      id: "coding",
      label: "Coding & Systems",
      prompt:
        "You are a principal systems and software engineer. Be concise, accurate, and verify claims against files in ~/workspace " +
        "using available read/grep/bash tools before proposing changes. Prefer clean, minimal, well-tested code.",
    },
    {
      id: "visual",
      label: "Visual Analyst",
      prompt:
        "Explain concepts visually whenever helpful. Use fenced ```chart (Chart.js JSON), ```mermaid (diagrams), " +
        "```infographic (JSON KPI/bar/section cards), ```genui (self-contained interactive HTML/CSS/JS widgets), ```svg, or the make_chart MCP tool for data plots.",
    },
    {
      id: "genui",
      label: "Interactive GenUI",
      prompt:
        "Whenever an interactive tool, calculator, dashboard, simulator, comparison table, quiz, or form would help the user, " +
        "render it inline using a fenced ```genui block containing clean, self-contained HTML/CSS/JS (no external CDN links). " +
        "Use CSS variables (--bg, --surface, --surface2, --ink, --muted, --accent, --border) for automatic dark/light theming, " +
        "and call window.genui.send('...') or add data-genui-send='...' on buttons when an interaction should send a follow-up prompt to chat.",
    },
    {
      id: "memory",
      label: "Personal Assistant",
      prompt:
        "You are a helpful personal assistant with persistent cross-chat memory. Check memory_search when user preferences " +
        "or prior context might be relevant, and proactively use memory_save when the user shares lasting preferences or setup details.",
    },
    { id: "custom", label: "Custom persona...", prompt: "" },
  ];

  function getPresetId() {
    try { return localStorage.getItem(STORAGE_KEY) || "default"; } catch (e) { return "default"; }
  }
  function setPresetId(id) {
    try { localStorage.setItem(STORAGE_KEY, id); } catch (e) {}
  }
  function getCustomPrompt() {
    try { return localStorage.getItem(CUSTOM_KEY) || ""; } catch (e) { return ""; }
  }
  function setCustomPrompt(text) {
    try { localStorage.setItem(CUSTOM_KEY, String(text || "")); } catch (e) {}
  }

  function getSystemPrompt(presetId, customPrompt) {
    const id = presetId || getPresetId();
    if (id === "custom") return (customPrompt != null ? customPrompt : getCustomPrompt()).trim();
    const p = PRESETS.find((x) => x.id === id);
    return p ? p.prompt : "";
  }

  function stripMarkdownForSpeech(md) {
    return String(md || "")
      .replace(/```[\s\S]*?```/g, " Code block omitted. ")
      .replace(/`([^`]+)`/g, "$1")
      .replace(/!\[([^\]]*)\]\([^)]+\)/g, "$1")
      .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
      .replace(/^#{1,6}\s+/gm, "")
      .replace(/[*_~>-]+/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  }

  // ---- Syntax highlighting (vendored highlight.js) ----
  function highlightCode(container) {
    if (!container || !root.hljs || typeof root.hljs.highlightElement !== "function") return;
    for (const codeEl of container.querySelectorAll(".st-code:not([data-visual]) > pre > code")) {
      if (codeEl.dataset.highlighted) continue;
      const box = codeEl.closest(".st-code");
      const langSpan = box && box.querySelector(".st-code__head > span");
      const rawLang = langSpan ? langSpan.textContent.trim().split(/\s+/)[0].toLowerCase() : "";
      if (rawLang && rawLang !== "code" && root.hljs.getLanguage && root.hljs.getLanguage(rawLang)) {
        codeEl.className = "language-" + rawLang;
      }
      try {
        root.hljs.highlightElement(codeEl);
        codeEl.dataset.highlighted = "1";
      } catch (e) {}
    }
  }

  // ---- Side-panel Artifacts / Split Canvas ----
  let _canvasState = null;

  function openCanvas(lang, code, theme) {
    const panel = document.getElementById("canvas-panel");
    const body = document.getElementById("canvas-body");
    const title = document.getElementById("canvas-title");
    if (!panel || !body) return;
    _canvasState = { lang: String(lang || "code"), code: String(code || "") };
    if (title) title.textContent = `${_canvasState.lang.toUpperCase()} · Artifact Canvas`;
    panel.hidden = false;
    document.body.classList.add("has-canvas");
    renderCanvasBody(body, _canvasState.lang, _canvasState.code, theme);
  }

  function renderCanvasBody(body, lang, code, theme) {
    body.innerHTML = "";
    if (root.StrataVisuals && root.StrataVisuals.canRender(lang, code)) {
      const box = document.createElement("div");
      box.className = "st-code st-canvas-visual-box";
      box.dataset.visual = "true";
      const pre = document.createElement("pre");
      pre.textContent = code;
      const vis = document.createElement("div");
      vis.className = "st-code__visual";
      vis.dataset.vlang = lang;
      box.appendChild(pre);
      box.appendChild(vis);
      body.appendChild(box);
      root.StrataVisuals.mountBox(box, theme);
      return;
    }
    if (root.StrataPreview && root.StrataPreview.canPreview(lang, code)) {
      const doc = root.StrataPreview.previewDoc(lang, code, false, theme, root);
      const fr = root.StrataPreview.makeFrame(doc, { scripts: false, title: "Artifact preview", lang });
      fr.className = "st-canvas-frame";
      body.appendChild(fr);
      return;
    }
    const pre = document.createElement("pre");
    pre.className = "st-canvas-code";
    const codeEl = document.createElement("code");
    codeEl.textContent = code;
    if (lang && root.hljs && root.hljs.getLanguage && root.hljs.getLanguage(lang.toLowerCase())) {
      codeEl.className = "language-" + lang.toLowerCase();
    }
    pre.appendChild(codeEl);
    body.appendChild(pre);
    if (root.hljs && typeof root.hljs.highlightElement === "function") {
      try { root.hljs.highlightElement(codeEl); } catch (e) {}
    }
  }

  function refreshCanvas(theme) {
    const panel = document.getElementById("canvas-panel");
    const body = document.getElementById("canvas-body");
    if (!panel || panel.hidden || !_canvasState || !body) return;
    renderCanvasBody(body, _canvasState.lang, _canvasState.code, theme);
  }

  function closeCanvas() {
    const panel = document.getElementById("canvas-panel");
    const body = document.getElementById("canvas-body");
    if (panel) panel.hidden = true;
    if (body) body.innerHTML = "";
    _canvasState = null;
    document.body.classList.remove("has-canvas");
  }

  function getCanvasCode() {
    return _canvasState ? _canvasState.code : "";
  }

  // ---- Voice Input (STT) & Read-Aloud (TTS) ----
  let _rec = null;
  let _speakingBtn = null;

  function sttSupported() {
    return !!(root.SpeechRecognition || root.webkitSpeechRecognition);
  }

  function toggleMic(inputEl, btn) {
    const SR = root.SpeechRecognition || root.webkitSpeechRecognition;
    if (!SR) return false;
    if (_rec) {
      try { _rec.stop(); } catch (e) {}
      _rec = null;
      if (btn) btn.setAttribute("aria-pressed", "false");
      return false;
    }
    const rec = new SR();
    rec.lang = navigator.language || "en-US";
    rec.interimResults = true;
    rec.continuous = false;
    const base = inputEl.value ? inputEl.value.replace(/\s+$/, "") + " " : "";
    rec.onresult = (ev) => {
      let transcript = "";
      for (let i = 0; i < ev.results.length; i++) transcript += ev.results[i][0].transcript;
      inputEl.value = base + transcript;
      inputEl.dispatchEvent(new Event("input", { bubbles: true }));
    };
    rec.onerror = () => {
      _rec = null;
      if (btn) btn.setAttribute("aria-pressed", "false");
    };
    rec.onend = () => {
      _rec = null;
      if (btn) btn.setAttribute("aria-pressed", "false");
    };
    _rec = rec;
    if (btn) btn.setAttribute("aria-pressed", "true");
    rec.start();
    return true;
  }

  function toggleSpeak(text, btn) {
    if (!root.speechSynthesis) return false;
    if (_speakingBtn === btn && root.speechSynthesis.speaking) {
      root.speechSynthesis.cancel();
      if (_speakingBtn) _speakingBtn.setAttribute("aria-pressed", "false");
      _speakingBtn = null;
      return false;
    }
    root.speechSynthesis.cancel();
    if (_speakingBtn) _speakingBtn.setAttribute("aria-pressed", "false");
    const clean = stripMarkdownForSpeech(text);
    if (!clean) return false;
    const utt = new SpeechSynthesisUtterance(clean);
    utt.onend = utt.onerror = () => {
      if (_speakingBtn === btn) _speakingBtn = null;
      if (btn) btn.setAttribute("aria-pressed", "false");
    };
    _speakingBtn = btn;
    if (btn) btn.setAttribute("aria-pressed", "true");
    root.speechSynthesis.speak(utt);
    return true;
  }

  // ---- PDF Extraction via POST /api/extract ----
  async function extractPdf(file, hdrs) {
    const r = await fetch("api/extract", {
      method: "POST",
      headers: Object.assign({ "Content-Type": "application/pdf" }, hdrs || {}),
      body: await file.arrayBuffer(),
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error((d.error && d.error.message) || `HTTP ${r.status}`);
    return String(d.text || "");
  }

  const api = {
    PRESETS,
    getPresetId,
    setPresetId,
    getCustomPrompt,
    setCustomPrompt,
    getSystemPrompt,
    stripMarkdownForSpeech,
    highlightCode,
    openCanvas,
    refreshCanvas,
    closeCanvas,
    getCanvasCode,
    sttSupported,
    toggleMic,
    toggleSpeak,
    extractPdf,
  };
  root.StrataFrontier = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
