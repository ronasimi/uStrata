// Unit tests for serve/web/visuals.js (Chart.js normalization, Mermaid detection, Infographic escaping).
"use strict";
const assert = require("node:assert/strict");
const path = require("node:path");
const V = require(path.join(__dirname, "web", "visuals.js"));

const light = { dark: false, ink: "#221e1f" };
const dark = { dark: true, ink: "#eef1f3" };

// 1. Language detection & guardrails
assert.equal(V.kindOf("chart"), "chart");
assert.equal(V.kindOf("chartjs"), "chart");
assert.equal(V.kindOf("mermaid"), "mermaid");
assert.equal(V.kindOf("infographic"), "infographic");
assert.equal(V.kindOf("genui"), "genui");
assert.equal(V.kindOf("widget"), "genui");
assert.ok(V.canRender("genui", "<button data-genui-send='hi'>Go</button>"));
assert.ok(V.buildGenUiDoc("<div>ok</div>", { dark: true }, "w1").includes("strata-genui-send"));
assert.equal(V.kindOf("python"), null);

assert.ok(V.canRender("chart", '{"type":"bar","labels":["A"],"values":[1]}'));
assert.ok(!V.canRender("chart", "not json"));
assert.ok(V.canRender("mermaid", "flowchart LR\n  A --> B"));
assert.ok(V.canRender("infographic", '{"title":"Q4"}'));
assert.ok(!V.canRender("infographic", "plain text"));

// 2. Shorthand & full Chart.js normalization + theming
const c1 = V.normalizeChartConfig(JSON.stringify({
  type: "bar",
  title: "Throughput",
  labels: ["IQ2_S", "Q2_K_XL"],
  values: [20.1, 23.6],
}), dark);
assert.equal(c1.type, "bar");
assert.deepEqual(c1.data.labels, ["IQ2_S", "Q2_K_XL"]);
assert.equal(c1.data.datasets.length, 1);
assert.equal(c1.options.plugins.title.text, "Throughput");
assert.equal(c1.options.plugins.title.color, "#eef1f3");
assert.equal(c1.options.scales.x.ticks.color, "#eef1f3");

// 3. Infographic HTML rendering & XSS escaping
const html = V.renderInfographicHtml(JSON.stringify({
  badge: "Live",
  title: "<script>alert(1)</script>Summary",
  kpis: [{ label: "Speed", value: "23.6 tok/s", delta: "+17%", tone: "good" }],
  bars: [{ label: "GPU", value: 75, max: 100, unit: "%" }],
  sections: [{ heading: "Notes", items: ["<b>safe</b>"] }],
}));
assert.ok(!html.includes("<script>"), "script tags must be escaped");
assert.ok(html.includes("&lt;script&gt;alert(1)&lt;/script&gt;Summary"));
assert.ok(html.includes("st-kpi--good"));
assert.ok(html.includes("width:75.0%"));
assert.ok(html.includes("&lt;b&gt;safe&lt;/b&gt;"));

console.log("ok test_web_visuals");
