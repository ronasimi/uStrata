// The monitor kind: one seeded μStrata-compatible endpoint, read by anyone in the place, configured only by an editor.
import { bool, editor, method, obj, opt, str, unknown, viewer } from "@earendil-works/pi-roam/v1";
import { messages } from "./messages.ts";
import { inferenceMonitorPlugin } from "./plugin.ts";

export const MonitorView = inferenceMonitorPlugin.view("monitor");
export const MONITOR_URL = "http://ratatoskr:8080";

export const MonitorKind = inferenceMonitorPlugin.thing("monitor", {
	version: 1,
	state: {
		url: str({ max: 2_048 }),
		"api-key": str({ max: 4_096 }),
	},
	input: obj({ url: str({ max: 2_048 }), apiKey: str({ max: 4_096 }) }),
	methods: {
		configure: method(obj({ url: str({ max: 2_048 }), apiKey: str({ max: 4_096 }) })),
		snapshot: method(obj({ full: opt(bool()) }), unknown()),
	},
	seed: { name: "μStrata inference", input: { url: MONITOR_URL, apiKey: "" } },
	ticks: {
		read: { label: messages.message("tickRead"), gives: ["url", "snapshot"], atLeast: viewer },
		write: {
			label: messages.message("tickWrite"),
			for: "people",
			gives: ["read", "configure", "api-key"],
			atLeast: editor,
		},
	},
});
