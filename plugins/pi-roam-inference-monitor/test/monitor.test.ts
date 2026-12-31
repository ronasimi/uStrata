import assert from "node:assert/strict";
import { createServer, type Server } from "node:http";
import { afterEach, beforeEach, describe, it } from "node:test";
import {
	averageDecodeSpeed,
	averagePrefillSpeed,
	contextParts,
	formatGiB,
	formatNumber,
	formatPercent,
	type MonitorMetrics,
	requestPrefillSpeed,
} from "../monitor.ts";
import { readSnapshot } from "../server.ts";

const responses: Array<{ status: number; body: string; token?: string }> = [];

const fixture: MonitorMetrics = {
	engine: { gen: 7, max_context: 200 },
	live: { state: "idle" },
	requests: [
		{ gen: 7, prompt_tokens: 100, reused: 0, output_tokens: 10, prompt_ms: 1_000, decode_ms: 1_000 },
		{ gen: 7, prompt_tokens: 100, reused: 0, output_tokens: 40, prompt_ms: 3_000, decode_ms: 3_000 },
	],
	totals: { requests: 2, prompt_tokens: 200, reused: 0, output_tokens: 50, prompt_ms: 4_000, decode_ms: 4_000 },
};

describe("monitor calculations", () => {
	it("uses token-weighted run averages rather than a mean of request speeds", () => {
		assert.equal(averageDecodeSpeed(fixture), 12.5);
		assert.equal(averagePrefillSpeed(fixture), 50);
	});

	it("falls back to the same weighted calculation from individual requests", () => {
		const { totals: _totals, ...metrics } = fixture;
		assert.equal(averageDecodeSpeed(metrics), 12.5);
		assert.equal(averagePrefillSpeed(metrics), 50);
	});

	it("returns no speed when there is no usable timing data", () => {
		assert.equal(averageDecodeSpeed({ requests: [] }), null);
		assert.equal(averagePrefillSpeed({ requests: [] }), null);
	});

	it("splits a live prompt into cache, read, and answer tokens", () => {
		const parts = contextParts({
			engine: { max_context: 200 },
			live: { state: "generating", prompt_tokens: 150, reused: 50, generated: 100 },
		});
		assert.deepEqual(parts, {
			ctx: 200,
			cached: 50,
			read: 100,
			answer: 100,
			used: 250,
			free: 0,
			scale: 0.8,
			pct: 100,
		});
	});

	it("uses the last request for idle context, but not after an engine restart", () => {
		const parts = contextParts({
			engine: { gen: 8, max_context: 200 },
			live: { state: "idle" },
			requests: [{ gen: 7, prompt_tokens: 100, output_tokens: 20 }],
		});
		assert.equal(parts.cached, 0);
		assert.equal(parts.used, 0);
		const sameEngine = contextParts({
			engine: { gen: 7, max_context: 200 },
			live: { state: "idle" },
			requests: [{ gen: 7, prompt_tokens: 100, output_tokens: 20 }],
		});
		assert.equal(sameEngine.cached, 120);
		assert.equal(sameEngine.used, 120);
	});

	it("formats displayed values safely", () => {
		assert.equal(formatNumber(12.345), "12.3");
		assert.equal(formatGiB(1_073_741_824), "1.00 GiB");
		assert.equal(formatPercent(0.5), "50%");
	});
});

describe("monitor HTTP snapshots", () => {
	let server: Server;
	let port: number;

	beforeEach(async () => {
		responses.length = 0;
		server = createServer(async (request, response) => {
			const url = new URL(request.url ?? "/", "http://127.0.0.1");
			const next = responses[0];
			if (next) {
				if (next.token) assert.equal(request.headers.authorization, `Bearer ${next.token}`);
				else assert.equal(request.headers.authorization, undefined);
				if (next.status === 401) {
					assert.equal(url.pathname, "/metrics");
					assert.equal(url.searchParams.get("requests"), "all");
				}
				response.writeHead(next.status, { "content-type": "application/json" });
				response.end(next.body);
				return;
			}
			response.writeHead(500);
			response.end("not configured");
		});
		await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
		const address = server.address();
		if (!address || typeof address === "string") throw new Error("missing test address");
		port = address.port;
	});

	afterEach(
		() => new Promise<void>((resolve, reject) => server.close((error) => (error ? reject(error) : resolve()))),
	);

	it("requests all history with a bearer token and returns a successful snapshot", async () => {
		const payload = JSON.stringify({ engine: { model: "test" }, live: { state: "idle" } });
		responses.push({ status: 200, body: payload, token: "secret" });
		const snapshot = await readSnapshot(`http://127.0.0.1:${port}`, "secret", true);
		assert.equal(snapshot.ok, true);
		if (snapshot.ok) {
			assert.equal(snapshot.metrics.engine?.model, "test");
			assert.ok(snapshot.fetchedAt > 0);
		}
	});

	it("maps 401 to an API-key error without losing the snapshot envelope", async () => {
		responses.push({ status: 401, body: '{"error":"needed"}', token: "bad" });
		const snapshot = await readSnapshot(`http://127.0.0.1:${port}`, "bad", true);
		assert.equal(snapshot.ok, false);
		if (!snapshot.ok) {
			assert.equal(snapshot.error, "API key needed");
			assert.ok(snapshot.fetchedAt > 0);
		}
	});

	it("reports HTTP and malformed-response failures as failed snapshots", async () => {
		responses.push({ status: 500, body: "server error" });
		assert.equal((await readSnapshot(`http://127.0.0.1:${port}`, "", false)).ok, false);
		responses.push({ status: 200, body: "not json", token: "secret" });
		const snapshot = await readSnapshot(`http://127.0.0.1:${port}`, "", false);
		assert.equal(snapshot.ok, false);
	});

	it("keeps an unreachable server in the failed-snapshot envelope", async () => {
		const snapshot = await readSnapshot("http://127.0.0.1:1", "", false);
		assert.equal(snapshot.ok, false);
		if (!snapshot.ok) assert.ok(snapshot.fetchedAt > 0);
	});

	it("uses a configured /metrics URL without duplicating the path", async () => {
		responses.push({ status: 200, body: JSON.stringify({ engine: {}, live: {} }), token: "secret" });
		const snapshot = await readSnapshot(`http://127.0.0.1:${port}/metrics`, "secret", false);
		assert.equal(snapshot.ok, true);
	});
});

it("exposes request-level prefill calculations", () => {
	assert.equal(requestPrefillSpeed({ prompt_tokens: 100, reused: 20, prompt_ms: 400 }), 200);
	assert.equal(requestPrefillSpeed({ prompt_tokens: 100, reused: 100, prompt_ms: 400 }), null);
});

describe("monitor snapshot failure responses", () => {
	// The HTTP cases above exercise the same envelope through a real server; keep a separate assertion here so
	// malformed JSON and connection failures cannot accidentally be mistaken for valid metrics.
	it("has a discriminated success/failure shape", async () => {
		const snapshot = await readSnapshot("http://127.0.0.1:1", "", false);
		assert.equal(snapshot.ok, false);
		assert.equal("metrics" in snapshot, false);
	});
});
