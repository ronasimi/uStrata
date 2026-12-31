// Native monitor page behavior against a real browser and a local μStrata-compatible server.
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { it } from "node:test";
import { componentPage } from "@earendil-works/pi-roam/v1/testing/component";
import { waitFor } from "@testing-library/dom";
import { MonitorKind, MonitorView } from "../contract.ts";

let mode: "ok" | "unauthorized" | "unreachable" = "ok";

function server(port: number): Promise<void> {
	return new Promise((resolve) => {
		const http = createServer((_request, response) => {
			if (mode === "unauthorized") {
				response.writeHead(401, { "content-type": "application/json" });
				response.end(JSON.stringify({ error: "key needed" }));
				return;
			}
			if (mode === "unreachable") {
				response.writeHead(503, { "content-type": "application/json" });
				response.end(JSON.stringify({ error: "down" }));
				return;
			}
			const requests = Array.from({ length: 13 }, (_, index) => ({
				id: `request-${index}`,
				time: 1_700_000_000 + index,
				state: "completed",
				finish: "completed",
				prompt_tokens: 10,
				reused: 1,
				output_tokens: 20,
				prompt_ms: 10,
				decode_ms: 20,
				decode_tok_s: 10,
				hit_rate: 0.1,
				duration_s: 1,
			}));
			response.writeHead(200, { "content-type": "application/json" });
			response.end(
				JSON.stringify({
					engine: { model: "test-engine", gen: 1, max_context: 2048 },
					live: { state: "idle", queued: 0 },
					requests,
					totals: {
						requests: 13,
						prompt_tokens: 130,
						reused: 13,
						output_tokens: 260,
						prompt_ms: 130,
						decode_ms: 260,
					},
					conversation_cache: { enabled: true, bytes: 1024, requests: 1, requests_reused: 1, reused_tokens: 1 },
					hardware: { gpu_util: 1, gpu_mem_used: 1_000_000, gpu_mem_total: 2_000_000, gpu_temp: 20 },
					hardware_static: { gpu_name: "Test GPU" },
					history: { tok_s: [10, 12], gpu_util: [1, 1], gpu_mem_used: [1_000_000, 1_000_000], gpu_temp: [20, 20] },
				}),
			);
		});
		http.listen(port, "127.0.0.1", resolve);
	});
}

it("renders live metrics, full history, authentication errors, and stale state", async () => {
	// Listen on an ephemeral port by asking the OS for a free port, then start the server the test controls.
	const probe = createServer();
	await new Promise<void>((resolve) => probe.listen(0, "127.0.0.1", resolve));
	const address = probe.address();
	if (!address || typeof address === "string") throw new Error("missing probe address");
	const port = address.port;
	await new Promise<void>((resolve) => probe.close(() => resolve()));
	await server(port);

	const page = await componentPage({ as: "participant" });
	const thing = await page.make(MonitorKind, {
		name: "Test monitor",
		input: { url: `http://127.0.0.1:${port}`, apiKey: "test-key" },
	});
	page.show(thing, MonitorView);
	await page.loaded();
	await waitFor(() => assert.equal(page.screen.queryByText("test-engine")?.textContent, "test-engine"));
	await waitFor(() =>
		assert.equal(page.screen.queryByTestId("monitor")?.getAttribute("data-inference-monitor-connection"), "live"),
	);

	const showAll = await page.screen.findByRole("button", { name: "Show all" });
	await page.user.click(showAll);
	await waitFor(() => assert.equal(page.screen.queryByText("request-12")?.textContent, "request-12"));

	mode = "unauthorized";
	await waitFor(() => assert.ok(page.screen.queryByText("API key needed") !== null));
	await waitFor(() =>
		assert.equal(page.screen.queryByTestId("monitor")?.getAttribute("data-inference-monitor-connection"), "stale"),
	);
	assert.equal(page.screen.queryByText("test-engine")?.textContent, "test-engine", "last metrics remain visible");

	mode = "unreachable";
	await waitFor(() => assert.ok(page.screen.queryByText("Server not reachable") !== null));
	mode = "ok";
	await waitFor(() =>
		assert.equal(page.screen.queryByTestId("monitor")?.getAttribute("data-inference-monitor-connection"), "live"),
	);

	await page.setRole("viewer");
	await waitFor(() =>
		assert.equal(page.screen.queryByTestId("monitor")?.getAttribute("data-inference-monitor-connection"), "live"),
	);
	await page.setRole("none");
	await waitFor(() => assert.equal(page.screen.queryByTestId("monitor") === null, true));
});
