// Server facet: stores each monitor thing's endpoint and optional bearer token, and fetches live /metrics.
import { defineFacet, str } from "@earendil-works/pi-roam/v1";
import { thingServer } from "@earendil-works/pi-roam/v1/server";
import { MONITOR_URL, MonitorKind } from "./contract.ts";
import type { MonitorMetrics, MonitorSnapshot } from "./monitor.ts";
import { inferenceMonitorPlugin } from "./plugin.ts";

const Endpoint = inferenceMonitorPlugin.thingValue(MonitorKind, "url", {
	version: 1,
	schema: str({ max: 2_048 }),
	empty: "",
});
const ApiKey = inferenceMonitorPlugin.thingValue(MonitorKind, "api-key", {
	version: 1,
	schema: str({ max: 4_096 }),
	empty: "",
});

function metricsUrl(base: string, full = false): string {
	const url = new URL(base.trim());
	if (url.protocol !== "http:" && url.protocol !== "https:") throw new Error("The endpoint must be an HTTP(S) URL.");
	const path = url.pathname.replace(/\/+$/, "");
	url.pathname = path.endsWith("/metrics") ? path : `${path}/metrics`;
	if (full) url.searchParams.set("requests", "all");
	return url.toString();
}

export async function readSnapshot(base: string, apiKey: string, full = false): Promise<MonitorSnapshot> {
	try {
		if (!base.trim()) return { ok: false, error: "The endpoint is not configured.", fetchedAt: Date.now() };
		const response = await fetch(metricsUrl(base, full), {
			cache: "no-store",
			headers: { accept: "application/json", ...(apiKey ? { authorization: `Bearer ${apiKey}` } : {}) },
			signal: AbortSignal.timeout(8_000),
		});
		if (!response.ok) {
			return {
				ok: false,
				error: response.status === 401 ? "API key needed" : `HTTP ${response.status}`,
				fetchedAt: Date.now(),
			};
		}
		const metrics = (await response.json()) as MonitorMetrics;
		if (!metrics || typeof metrics !== "object" || !metrics.live || !metrics.engine) {
			return { ok: false, error: "The response is not a μStrata metrics payload.", fetchedAt: Date.now() };
		}
		return { ok: true, metrics, fetchedAt: Date.now() };
	} catch (error) {
		const message = error instanceof Error ? error.message : "The server could not be reached.";
		return { ok: false, error: message, fetchedAt: Date.now() };
	}
}

export default defineFacet((host) => {
	thingServer(host, MonitorKind, {
		values: [Endpoint, ApiKey],
		implement: ({ thing, self }) => {
			const endpoint = Endpoint.at(self, thing);
			const apiKeyValue = ApiKey.at(self, thing);
			return {
				url: () => endpoint.value,
				"api-key": () => apiKeyValue.value,
				configure: async ({ url, apiKey: key }, ctx) => {
					await endpoint.update(() => url.trim(), ctx);
					await apiKeyValue.update(() => key.trim(), ctx);
					return null;
				},
				snapshot: async ({ full } = {}) =>
					readSnapshot(endpoint.value.value, apiKeyValue.value.value, full === true),
			};
		},
		making: async ({ thing, input }, ctx) => {
			await Endpoint.start(thing, (input.url ?? MONITOR_URL).trim(), ctx);
			await ApiKey.start(thing, (input.apiKey ?? "").trim(), ctx);
		},
	});
});
