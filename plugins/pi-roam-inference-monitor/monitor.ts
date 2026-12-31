// The μStrata monitor's data model and pure calculations. The server fetches this shape; the page displays it.
// Fields mirror the current /metrics response, with the optional fields that differ between server versions.

export interface MonitorEngine {
	model?: string;
	max_context?: number;
	context?: number;
	version?: string;
	engine?: string;
	gen?: number;
	kv?: string;
	kv_resident?: number;
	expert_slots?: number;
	expert_cache_mib?: number;
	conversation_cache_mib?: number;
	[key: string]: unknown;
}

export interface MonitorLive {
	state?: string;
	queued?: number | null;
	phase?: string | null;
	prompt_tokens?: number | null;
	prompt_read?: number | null;
	prompt_total?: number | null;
	generated?: number | null;
	max_tokens?: number | null;
	elapsed_s?: number | null;
	tok_s?: number | null;
	tok_s_mean?: number | null;
	prefill_tok_s_mean?: number | null;
	reused?: number | null;
	[key: string]: unknown;
}

export interface MonitorRequest {
	id?: string;
	time?: number;
	state?: string;
	finish?: string;
	gen?: number;
	prompt_tokens?: number;
	reused?: number;
	output_tokens?: number;
	first_engine_token_s?: number;
	prompt_total?: number;
	prompt_read?: number;
	prompt_ms?: number;
	decode_ms?: number;
	decode_tok_s?: number;
	duration_s?: number;
	hit_rate?: number;
	pcie_share?: number;
	projection?: boolean | number | null;
	[key: string]: unknown;
}

export interface MonitorConversationCache {
	enabled?: boolean;
	budget_mib?: number;
	slots?: number;
	parked?: number;
	bytes?: number;
	evictions?: number;
	parks?: number;
	restores?: number;
	last_event?: string | null;
	last_tokens?: number | null;
	last_at?: number | null;
	requests?: number;
	requests_reused?: number;
	reused_tokens?: number;
	prompt_tokens?: number;
	[key: string]: unknown;
}

export interface MonitorGpu {
	index?: number;
	name?: string;
	util?: number;
	mem_used?: number;
	mem_total?: number;
	temp?: number;
	power?: number;
	power_limit?: number;
	pcie_gen?: number;
	pcie_gen_max?: number;
	pcie_width?: number;
	pcie_width_max?: number;
	[key: string]: unknown;
}

export interface MonitorPcieBottleneck {
	gen?: number;
	gen_max?: number;
	width?: number;
	width_max?: number;
	card?: string;
}

export interface MonitorHardware {
	gpus?: MonitorGpu[];
	gpu_util?: number;
	gpu_mem_used?: number;
	gpu_mem_total?: number;
	gpu_temp?: number;
	gpu_power?: number;
	gpu_power_limit?: number;
	gpu_pcie_gen?: number;
	gpu_pcie_gen_max?: number;
	gpu_pcie_width?: number;
	gpu_pcie_width_max?: number;
	gpu_pcie_rx_mb?: number;
	gpu_pcie_bottleneck?: MonitorPcieBottleneck;
	cpu?: number;
	ram_used?: number;
	ram_total?: number;
	disk_read_mb?: number;
	disk_write_mb?: number;
	tok_s?: number;
	tok_s_mean?: number;
	[key: string]: unknown;
}

export interface MonitorHardwareStatic {
	gpu_name?: string;
	gpu_note?: string;
	cpu_name?: string;
	cores?: number;
	threads?: number;
	psutil?: boolean;
	[key: string]: unknown;
}

export interface MonitorHistory {
	tok_s?: (number | null)[];
	prefill_tok_s_mean?: (number | null)[];
	gpu_util?: (number | null)[];
	gpu_mem_used?: (number | null)[];
	gpu_temp?: (number | null)[];
	gpu_power?: (number | null)[];
	gpu_pcie_rx_mb?: (number | null)[];
	cpu?: (number | null)[];
	disk_read_mb?: (number | null)[];
	[key: string]: unknown;
}

export interface MonitorTotals {
	since?: number;
	requests?: number;
	prompt_tokens?: number;
	reused?: number;
	output_tokens?: number;
	prompt_ms?: number;
	decode_ms?: number;
	[key: string]: unknown;
}

export interface MonitorMetrics {
	engine?: MonitorEngine;
	live?: MonitorLive;
	requests?: MonitorRequest[];
	conversation_cache?: MonitorConversationCache;
	requests_kept?: number;
	totals?: MonitorTotals;
	hardware?: MonitorHardware;
	hardware_static?: MonitorHardwareStatic;
	history?: MonitorHistory;
	time?: number;
	[key: string]: unknown;
}

export type MonitorSnapshot =
	| { readonly ok: true; readonly metrics: MonitorMetrics; readonly fetchedAt: number }
	| { readonly ok: false; readonly error: string; readonly fetchedAt: number };

/** Token-weighted run average, not the noisy speed of one request. */
export function averageDecodeSpeed(metrics: MonitorMetrics): number | null {
	const totals = metrics.totals;
	const milliseconds = totals?.decode_ms;
	const tokens = totals?.output_tokens;
	if (milliseconds !== undefined && tokens !== undefined && milliseconds > 0 && tokens > 0) {
		return tokens / (milliseconds / 1000);
	}
	let totalTokens = 0;
	let totalMilliseconds = 0;
	for (const request of metrics.requests ?? []) {
		const n = request.output_tokens;
		const d = request.decode_ms;
		if (n !== undefined && d !== undefined && n >= 2 && d > 0) {
			totalTokens += n;
			totalMilliseconds += d;
		}
	}
	return totalMilliseconds > 0 ? totalTokens / (totalMilliseconds / 1000) : null;
}

/** Prompt tokens really read, excluding cache reuse, divided by prompt time. */
export function averagePrefillSpeed(metrics: MonitorMetrics): number | null {
	const totals = metrics.totals;
	const read = (totals?.prompt_tokens ?? 0) - (totals?.reused ?? 0);
	const milliseconds = totals?.prompt_ms;
	if (milliseconds !== undefined && milliseconds > 0 && read > 0) return read / (milliseconds / 1000);
	let totalTokens = 0;
	let totalMilliseconds = 0;
	for (const request of metrics.requests ?? []) {
		const p = request.prompt_tokens;
		const readCount = (p ?? 0) - (request.reused ?? 0);
		const d = request.prompt_ms;
		if (p !== undefined && d !== undefined && d > 0 && readCount > 0) {
			totalTokens += readCount;
			totalMilliseconds += d;
		}
	}
	return totalMilliseconds > 0 ? totalTokens / (totalMilliseconds / 1000) : null;
}

export function requestPrefillSpeed(request: MonitorRequest): number | null {
	const read = (request.prompt_tokens ?? 0) - (request.reused ?? 0);
	return request.prompt_ms && request.prompt_ms > 0 && read > 0 ? read / (request.prompt_ms / 1000) : null;
}

export interface ContextParts {
	ctx: number;
	cached: number;
	read: number;
	answer: number;
	used: number;
	free: number;
	scale: number;
	pct: number | null;
}

/** Live prompt split while reading/generating; otherwise the previous request's cached prompt and answer. */
export function contextParts(metrics: MonitorMetrics): ContextParts {
	const live = metrics.live ?? {};
	const engine = metrics.engine ?? {};
	const last = metrics.requests?.[0];
	const ctx = engine.max_context ?? 0;
	let cached = 0;
	let read = 0;
	let answer = 0;
	if (live.state === "reading" || live.state === "generating") {
		const prompt = live.prompt_tokens ?? 0;
		cached = Math.min(live.reused ?? 0, prompt);
		read =
			live.state === "generating"
				? prompt - cached
				: Math.min(Math.max(0, (live.prompt_read ?? 0) - cached), prompt - cached);
		answer = live.state === "generating" ? Math.max(0, live.generated ?? 0) : 0;
	} else if (live.state === "idle" && last && !(engine.gen != null && last.gen != null && last.gen !== engine.gen)) {
		cached = (last.prompt_tokens ?? 0) + (last.output_tokens ?? 0);
	}
	const used = cached + read + answer;
	const scale = ctx > 0 && used > ctx ? ctx / used : 1;
	return {
		ctx,
		cached,
		read,
		answer,
		used,
		free: Math.max(0, ctx - used),
		scale,
		pct: ctx > 0 ? Math.round(Math.min(1, used / ctx) * 100) : null,
	};
}

export function finite(value: unknown): value is number {
	return typeof value === "number" && Number.isFinite(value);
}

export function formatNumber(value: number, digits = 1): string {
	return value.toFixed(digits);
}

export function formatLocale(value: number | null | undefined, digits = 0): string {
	if (!finite(value)) return "–";
	return value.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits });
}

export function formatCompactCount(value: number | null | undefined): string {
	if (!finite(value)) return "–";
	if (value >= 1000) return `${formatLocale(value / 1000, value >= 10_000 ? 0 : 1)}k`;
	return formatLocale(value, 0);
}

export function formatContextSize(value: number | null | undefined): string {
	if (!finite(value) || value <= 0) return "–";
	if (value % 1024 === 0) return `${formatLocale(value / 1024, 0)}K`;
	return formatCompactCount(value);
}

export function formatBinaryGB(bytes: number | null | undefined, digits = 1): string {
	if (!finite(bytes)) return "–";
	return formatLocale(bytes / 1_073_741_824, digits);
}

export function formatGiB(bytes: number, digits = 2): string {
	return `${(bytes / 1_073_741_824).toFixed(digits)} GiB`;
}

export function formatPercent(ratio: number): string {
	return `${Math.round(ratio * 100)}%`;
}

export function formatRelativeTime(timestampSeconds: number | null | undefined, nowMs = Date.now()): string {
	if (!finite(timestampSeconds) || timestampSeconds <= 0) return "";
	const seconds = Math.max(0, nowMs / 1000 - timestampSeconds);
	if (seconds < 60) return "just now";
	if (seconds < 3600) return `${formatLocale(seconds / 60, 0)} min ago`;
	return `${formatLocale(seconds / 3600, 1)} h ago`;
}

export function formatTotalsLine(totals: MonitorTotals | undefined): string {
	if (!totals || !totals.requests) return "";
	const since = finite(totals.since)
		? new Date(totals.since * 1000).toLocaleString([], { weekday: "short", hour: "2-digit", minute: "2-digit" })
		: "start";
	const promptTokens = totals.prompt_tokens ?? 0;
	const reused = totals.reused ?? 0;
	const outputTokens = totals.output_tokens ?? 0;
	const read = Math.max(0, promptTokens - reused);
	const pSpeed =
		finite(totals.prompt_ms) && totals.prompt_ms > 0 && read > 0
			? ` at ${formatLocale(read / (totals.prompt_ms / 1000), 0)} tok/s`
			: "";
	const oSpeed =
		finite(totals.decode_ms) && totals.decode_ms > 0 && outputTokens > 0
			? ` at ${formatLocale(outputTokens / (totals.decode_ms / 1000), 1)} tok/s`
			: "";
	return (
		`Since ${since}: ${formatLocale(totals.requests)} requests · ` +
		`${formatLocale(read)} prompt tokens read${pSpeed} (${formatLocale(reused)} reused) · ` +
		`${formatLocale(outputTokens)} written${oSpeed}`
	);
}
