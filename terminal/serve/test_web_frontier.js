// Unit tests for serve/web/frontier.js (presets, speech stripping).
"use strict";
const assert = require("node:assert/strict");
const path = require("node:path");
const F = require(path.join(__dirname, "web", "frontier.js"));

assert.equal(F.getSystemPrompt("default"), "");
assert.ok(F.getSystemPrompt("research").includes("Deep Research"));
assert.ok(F.getSystemPrompt("coding").includes("engineer"));
assert.ok(F.getSystemPrompt("visual").includes("chart"));
assert.ok(F.getSystemPrompt("memory").includes("memory_search"));
assert.equal(F.getSystemPrompt("custom", "Be pirate"), "Be pirate");

const spoken = F.stripMarkdownForSpeech("# Heading\nHello **world**! See [docs](https://example.com).\n```py\nprint(1)\n```\nDone.");
assert.ok(spoken.includes("Heading"));
assert.ok(spoken.includes("Hello world"));
assert.ok(spoken.includes("Code block omitted."));
assert.ok(!spoken.includes("https://example.com"));
assert.ok(!spoken.includes("print(1)"));

console.log("ok test_web_frontier");
