import assert from "node:assert/strict";
import { afterEach, beforeEach, it } from "node:test";
import { fileURLToPath } from "node:url";
import { BACKGROUND_CONTEXT as context, until, type Watchable } from "@earendil-works/pi-roam/v1";
import { type KindServer, kindServer, within } from "@earendil-works/pi-roam/v1/testing";
import { MONITOR_URL, MonitorKind } from "../contract.ts";
import type { MonitorSnapshot } from "../monitor.ts";
import { inferenceMonitorPlugin } from "../plugin.ts";
import monitorServer from "../server.ts";

const ROOT = fileURLToPath(new URL("../", import.meta.url));

let k: KindServer<typeof MonitorKind>;
beforeEach(async () => {
	k = await kindServer({ name: inferenceMonitorPlugin.name, root: ROOT, server: monitorServer }, MonitorKind, context);
});
afterEach(() => k.close());

it("initializes the seeded endpoint and bearer value", async () => {
	const ann = await k.person("Ann");
	const thing = await k.thingIn(k.pi, "Seeded monitor", { url: MONITOR_URL, apiKey: "" });
	await k.role(k.pi, thing, { kind: "person", person: ann.person }, "editor");
	await k.holding(ann, k.pi, thing, async (ref, ctx) => {
		await until(ref.url!, (url: string) => url === MONITOR_URL, within("the seeded endpoint", ctx));
		assert.equal((ref["api-key"] as Watchable<string>).value, "");
	});
});

it("gives viewers snapshots without the bearer token or configure access", async () => {
	const ann = await k.person("Ann");
	const thing = await k.thingIn(k.pi, "Viewer monitor", { url: MONITOR_URL, apiKey: "" });
	await k.role(k.pi, thing, { kind: "person", person: ann.person }, "viewer");
	await k.holding(ann, k.pi, thing, async (ref, ctx) => {
		assert.equal(ref.configure, undefined);
		assert.equal(ref["api-key"], undefined);
		const snapshot = (await ref.snapshot!({ full: false }, ctx)) as MonitorSnapshot;
		assert.ok(snapshot.ok || "error" in snapshot);
		await until(ref.url!, (url: string) => url === MONITOR_URL, within("the seeded endpoint", ctx));
	});
});

it("lets editors save the endpoint and key, and keeps them out of viewer snapshots", async () => {
	const ann = await k.person("Ann");
	const thing = await k.thingIn(k.pi, "Configured monitor", { url: MONITOR_URL, apiKey: "" });
	await k.role(k.pi, thing, { kind: "person", person: ann.person }, "editor");
	await k.holding(ann, k.pi, thing, async (ref, ctx) => {
		await ref.configure!({ url: "http://127.0.0.1:1", apiKey: "secret" }, ctx);
		await until(ref.url!, (url: string) => url === "http://127.0.0.1:1", within("the saved endpoint", ctx));
		assert.equal((ref["api-key"] as Watchable<string>).value, "secret");
	});

	await k.role(k.pi, thing, { kind: "person", person: ann.person }, "viewer");
	await k.holding(ann, k.pi, thing, async (ref) => {
		assert.equal(ref.configure, undefined);
		assert.equal(ref["api-key"], undefined);
	});
});

it("does not grant monitor access without a role", async () => {
	const ann = await k.person("Ann");
	const thing = await k.thingIn(k.pi, "Unrole", { url: MONITOR_URL, apiKey: "" });
	await k.role(k.pi, thing, { kind: "person", person: ann.person }, "none");
	await assert.rejects(() => k.granted(ann, k.pi, thing), { code: "forbidden" });
	await assert.rejects(
		() =>
			k.holding(ann, k.pi, thing, async () => {
				assert.fail("should not grant access without a role");
			}),
		{ code: "forbidden" },
	);
});
