import { Button, Card, Table } from "@earendil-works/elanor-react";
import { BACKGROUND_CONTEXT } from "@earendil-works/pi-roam/v1";
import { ErrorLine, type ThingViewProps, useMessages } from "@earendil-works/pi-roam/v1/web";
import { useCallback, useEffect, useRef, useState } from "react";
import type { MonitorKind } from "./contract.ts";
import { messages } from "./messages.ts";
import {
	averageDecodeSpeed,
	averagePrefillSpeed,
	contextParts,
	finite,
	formatBinaryGB,
	formatCompactCount,
	formatContextSize,
	formatLocale,
	formatRelativeTime,
	formatTotalsLine,
	type MonitorConversationCache,
	type MonitorGpu,
	type MonitorHardware,
	type MonitorMetrics,
	type MonitorRequest,
	type MonitorSnapshot,
	requestPrefillSpeed,
} from "./monitor.ts";
import styles from "./monitor-view.module.css";

export const MONITOR_READ = ["url"] as const;

const SPEED_KEPT = 500;
const HW_GAP_S = 2;
const GAUGE_ARC = 235.6;

interface HwSample {
	w: number;
	p: number | null;
	t: (number | null)[];
	names: string[];
}

function buildSparkPaths(
	values: (number | null | undefined)[] | undefined,
	max?: number,
): { line: string; area: string } {
	const points = (values ?? []).slice(-120).map((value) => (finite(value) ? value : 0));
	if (points.length < 2) return { line: "", area: "" };
	const top = Math.max(max ?? 0, ...points, 1);
	const line = points
		.map((value, index) => {
			const x = (index / (points.length - 1)) * 100;
			const y = 30 - Math.min(1, Math.max(0, value / top)) * 26;
			return `${index === 0 ? "M" : "L"}${x.toFixed(2)},${y.toFixed(2)}`;
		})
		.join("");
	return { line, area: `${line}L100,32L0,32Z` };
}

function AreaSparkline({
	values,
	secondaryValues,
	max,
	tone,
}: {
	values: (number | null | undefined)[] | undefined;
	secondaryValues?: (number | null | undefined)[] | undefined;
	max?: number;
	tone?: "warn" | "info";
}) {
	const primary = buildSparkPaths(values, max);
	const secondary = secondaryValues ? buildSparkPaths(secondaryValues) : null;
	return (
		<svg className={styles.spark} viewBox="0 0 100 32" preserveAspectRatio="none" data-tone={tone} aria-hidden="true">
			{primary.line ? (
				<>
					<path d={primary.area} fill="currentColor" opacity="0.12" />
					<path
						d={primary.line}
						fill="none"
						stroke="currentColor"
						strokeWidth="1.6"
						strokeLinejoin="round"
						strokeLinecap="round"
						vectorEffect="non-scaling-stroke"
					/>
				</>
			) : null}
			{secondary?.line ? (
				<g className={styles.sparkPrefill}>
					<path d={secondary.area} fill="currentColor" opacity="0.12" />
					<path
						d={secondary.line}
						fill="none"
						stroke="currentColor"
						strokeWidth="1.6"
						strokeLinejoin="round"
						strokeLinecap="round"
						vectorEffect="non-scaling-stroke"
					/>
				</g>
			) : null}
		</svg>
	);
}

function formatSpan(seconds: number): string {
	if (seconds < 90) return `${formatLocale(seconds, 0)} s`;
	if (seconds < 5400) return `${formatLocale(seconds / 60, 0)} min`;
	return `${formatLocale(seconds / 3600, 1)} h`;
}

function computeHwAverages(samples: HwSample[]) {
	let seconds = 0;
	let pw = 0;
	let ps = 0;
	const cols = samples.reduce((count, sample) => Math.max(count, sample.t.length), 0);
	const tw = Array<number>(cols).fill(0);
	const ts = Array<number>(cols).fill(0);
	for (const sample of samples) {
		seconds += sample.w;
		if (sample.p !== null) {
			pw += sample.w;
			ps += sample.w * sample.p;
		}
		for (let i = 0; i < sample.t.length; i += 1) {
			const val = sample.t[i];
			if (val !== null && val !== undefined) {
				tw[i] = (tw[i] ?? 0) + sample.w;
				ts[i] = (ts[i] ?? 0) + sample.w * val;
			}
		}
	}
	return {
		seconds,
		power: pw > 0 ? ps / pw : null,
		temps: tw.map((weight, idx) => (weight > 0 ? (ts[idx] ?? 0) / weight : null)),
	};
}

function computeSpeedRange(rows: MonitorRequest[]) {
	const calc = (extract: (r: MonitorRequest) => number | null | undefined) => {
		const values = rows.map(extract).filter((v): v is number => finite(v) && v > 0);
		if (values.length === 0) return null;
		return { min: Math.min(...values), max: Math.max(...values), n: values.length };
	};
	return {
		decode: calc((r) => r.decode_tok_s),
		prefill: calc(requestPrefillSpeed),
	};
}

function gpuLinkLabel(gpu: MonitorGpu): string {
	const gen = gpu.pcie_gen_max ?? gpu.pcie_gen;
	if (!gen) return "–";
	const width = gpu.pcie_width
		? ` x${gpu.pcie_width}${gpu.pcie_width_max && gpu.pcie_width_max > gpu.pcie_width ? ` of x${gpu.pcie_width_max}` : ""}`
		: "";
	return `Gen${gen}${width}`;
}

function finishBadge(finish: string | undefined): { cls: string; text: string } {
	switch (finish) {
		case "stop":
			return { cls: "", text: "Done" };
		case "length":
			return { cls: "", text: "Max tokens" };
		case "cancel":
			return { cls: styles.badgeQueued, text: "Stopped" };
		case "disconnect":
			return { cls: styles.badgeQueued, text: "Closed" };
		case "error":
			return { cls: styles.badgeError, text: "Error" };
		case "timeout":
			return { cls: styles.badgeQueued, text: "Timeout" };
		default:
			return { cls: "", text: finish ?? "–" };
	}
}

function MetricCard({
	label,
	hint,
	value,
	unit,
	sub,
	subTitle,
	extraSub,
	extraSubTitle,
	sparkValues,
	sparkMax,
	sparkTone,
}: {
	label: string;
	hint?: string;
	value: string | null;
	unit?: string;
	sub?: string;
	subTitle?: string;
	extraSub?: string;
	extraSubTitle?: string;
	sparkValues: (number | null | undefined)[] | undefined;
	sparkMax?: number;
	sparkTone?: "warn" | "info";
}) {
	return (
		<Card padded={false}>
			<div className={styles.metricCard}>
				<span className={styles.metricLabel} title={hint}>
					{label}
				</span>
				<span className={styles.metricValue}>
					{value === null ? (
						"–"
					) : (
						<>
							{value}
							{unit ? <small>{unit}</small> : null}
						</>
					)}
				</span>
				<span className={styles.metricSub} title={subTitle}>
					{sub ?? ""}
				</span>
				{extraSub !== undefined ? (
					<span className={`${styles.metricSub} ${styles.speedRange}`} title={extraSubTitle}>
						{extraSub}
					</span>
				) : null}
				<AreaSparkline values={sparkValues} max={sparkMax} tone={sparkTone} />
			</div>
		</Card>
	);
}

function ConversationCacheCard({ cache }: { cache: MonitorConversationCache }) {
	const { t } = useMessages(messages);
	const pct = (a: number | undefined, b: number | undefined) =>
		finite(a) && finite(b) && b > 0 ? `${Math.min(100, (100 * a) / b)}%` : "0%";
	const budgetBytes = (cache.budget_mib ?? 0) * 1_048_576;
	const sum = cache.requests
		? `${formatLocale(cache.requests_reused ?? 0)} of ${formatLocale(cache.requests)} requests reused part of their prompt`
		: "";
	const share =
		cache.prompt_tokens && cache.prompt_tokens > 0
			? ` (${formatLocale((100 * (cache.reused_tokens ?? 0)) / cache.prompt_tokens, 0)}% of all prompt tokens)`
			: "";
	const lastEvent = cache.last_event
		? `${cache.last_event === "parked" ? "Parked" : "Restored"} ${formatLocale(cache.last_tokens ?? 0)} tokens, ${formatRelativeTime(cache.last_at)}`
		: null;
	const facts: Array<[string, string]> = [];
	if (cache.last_prompt != null && finite(cache.last_prompt)) {
		const lastReused = finite(cache.last_reused) ? cache.last_reused : 0;
		facts.push([
			"Last request",
			`${formatLocale(lastReused)} of ${formatLocale(cache.last_prompt)} prompt tokens reused`,
		]);
	}
	if (cache.requests) {
		facts.push(["Reused since start", `${formatLocale(cache.reused_tokens ?? 0)} tokens${share}`]);
	}
	if (cache.enabled) {
		const evict = cache.evictions ? ` · ${formatLocale(cache.evictions)} evicted` : "";
		facts.push([
			"Parked / restored",
			`${formatLocale(cache.parks ?? 0)} / ${formatLocale(cache.restores ?? 0)}${evict}`,
		]);
		if (lastEvent) facts.push(["Last switch", lastEvent]);
	}

	return (
		<Card padded={false}>
			<div className={styles.cardInner}>
				<div className={styles.reqHead}>
					<span className={styles.cardTitle}>{t("conversationCache")}</span>
					{sum ? <span className={`${styles.muted} ${styles.small}`}>{sum}</span> : null}
				</div>
				{cache.enabled ? (
					<div className={styles.ccBars}>
						<div>
							<div className={styles.barRow}>
								<span>{t("parked")}</span>
								<span className={styles.muted}>
									{formatLocale(cache.parked ?? 0)} / {formatLocale(cache.slots ?? 0)}
								</span>
							</div>
							<div className={styles.progress}>
								<div className={styles.progressBar} style={{ width: pct(cache.parked, cache.slots) }} />
							</div>
						</div>
						<div>
							<div className={styles.barRow}>
								<span>{t("memory")}</span>
								<span className={styles.muted}>
									{formatBinaryGB(cache.bytes)} / {formatBinaryGB(budgetBytes)} GB
								</span>
							</div>
							<div className={styles.progress}>
								<div className={styles.progressBar} style={{ width: pct(cache.bytes, budgetBytes) }} />
							</div>
						</div>
					</div>
				) : null}
				{facts.length > 0 ? (
					<dl className={styles.facts}>
						{facts.map(([key, value]) => (
							<div key={key} style={{ display: "contents" }}>
								<dt>{key}</dt>
								<dd>{value}</dd>
							</div>
						))}
					</dl>
				) : null}
				<p className={styles.ccNote}>
					{cache.enabled
						? "A request that continues a parked conversation gets its state back instead of reading it again; the oldest goes when the slots or the memory are full."
						: 'The engine keeps the last conversation\u2019s state, so a follow-up reads only what is new. To keep several conversations (agents taking turns), add "--conversation-cache-mib" to the run config\u2019s args.'}
				</p>
			</div>
		</Card>
	);
}

function RecentRequestsCard({
	metrics,
	full,
	onToggleFull,
}: {
	metrics: MonitorMetrics;
	full: boolean;
	onToggleFull: () => void;
}) {
	const { t } = useMessages(messages);
	const requests = metrics.requests ?? [];
	const kept = metrics.requests_kept ?? requests.length;
	const visible = full ? requests : requests.slice(0, 12);
	const anyHit = requests.some((r) => finite(r.hit_rate));
	const totalsLine = formatTotalsLine(metrics.totals);

	return (
		<Card padded={false}>
			<div className={styles.reqCard}>
				<div className={styles.reqHead}>
					<span className={styles.cardTitle}>{t("recentRequests")}</span>
					{kept > 12 ? (
						<Button hierarchy="tertiary" data-inference-monitor-show-all onClick={onToggleFull}>
							{full ? t("showRecent") : `${t("showAll")} (${kept})`}
						</Button>
					) : null}
				</div>
				<div className={`${styles.tableWrap} ${full ? styles.tableWrapAll : ""}`}>
					{requests.length === 0 ? (
						<p className={`${styles.muted} ${styles.small}`}>{t("noRequests")}</p>
					) : (
						<Table.Container fade>
							<Table.Root>
								<Table.Head>
									<Table.Cell>{t("time")}</Table.Cell>
									<Table.Cell>{t("status")}</Table.Cell>
									<Table.Cell align="end">{t("prompt")}</Table.Cell>
									<Table.Cell align="end">{t("reused")}</Table.Cell>
									<Table.Cell align="end">{t("output")}</Table.Cell>
									<Table.Cell align="end">{t("prefillCol")}</Table.Cell>
									<Table.Cell align="end">{t("decodeCol")}</Table.Cell>
									{anyHit ? <Table.Cell align="end">{t("hitRate")}</Table.Cell> : null}
									<Table.Cell align="end">{t("duration")}</Table.Cell>
								</Table.Head>
								<Table.Body>
									{visible.map((request, index) => {
										const badge = finishBadge(request.finish ?? request.state);
										const prefill = requestPrefillSpeed(request);
										const timeLabel = finite(request.time)
											? new Date(request.time * 1000).toLocaleTimeString([], {
													hour: "2-digit",
													minute: "2-digit",
													second: "2-digit",
												})
											: "–";
										return (
											<Table.Row key={request.id ?? `${request.time ?? "request"}-${index}`}>
												<Table.Cell>{timeLabel}</Table.Cell>
												<Table.Cell>
													<span className={`${styles.badge} ${badge.cls}`}>{badge.text}</span>
													{request.projection != null ? (
														<>
															{" "}
															<span
																className={`${styles.badge} ${request.projection ? styles.badgeReading : ""}`}
															>
																{request.projection ? "ESP" : "stock"}
															</span>
														</>
													) : null}
												</Table.Cell>
												<Table.Cell align="end">{formatLocale(request.prompt_tokens)}</Table.Cell>
												<Table.Cell align="end">{formatLocale(request.reused)}</Table.Cell>
												<Table.Cell align="end">{formatLocale(request.output_tokens)}</Table.Cell>
												<Table.Cell align="end">{formatLocale(prefill, 0)}</Table.Cell>
												<Table.Cell align="end">{formatLocale(request.decode_tok_s, 1)}</Table.Cell>
												{anyHit ? (
													<Table.Cell align="end">
														{finite(request.hit_rate) ? (
															<>
																{(request.hit_rate * 100).toFixed(1)}%
																{finite(request.pcie_share) && request.pcie_share > 0 ? (
																	<span
																		className={styles.muted}
																		title="Routed experts the GPU read over PCIe (--pcie-frac) or another GPU computed"
																	>
																		{" "}
																		+{(request.pcie_share * 100).toFixed(1)}% PCIe
																	</span>
																) : null}
															</>
														) : (
															"–"
														)}
													</Table.Cell>
												) : null}
												<Table.Cell align="end">
													{finite(request.duration_s) ? `${formatLocale(request.duration_s, 1)} s` : "–"}
												</Table.Cell>
											</Table.Row>
										);
									})}
								</Table.Body>
							</Table.Root>
						</Table.Container>
					)}
				</div>
				{totalsLine ? <p className={styles.reqTotals}>{totalsLine}</p> : null}
			</div>
		</Card>
	);
}

function MonitorScreen({ held }: Pick<ThingViewProps<typeof MonitorKind, typeof MONITOR_READ>, "held">) {
	const { t } = useMessages(messages);
	const read = held.can.read;
	const [metrics, setMetrics] = useState<MonitorMetrics | null>(null);
	const [error, setError] = useState<string | null>(null);
	const [updatedAt, setUpdatedAt] = useState<number | null>(null);
	const [refreshing, setRefreshing] = useState(false);
	const [showAll, setShowAll] = useState(false);
	const failures = useRef(0);
	const speedWinRef = useRef<Map<string, MonitorRequest>>(new Map());
	const speedWinSinceRef = useRef<number | undefined>(undefined);
	const hwWinRef = useRef<HwSample[]>([]);
	const hwKeyRef = useRef<string | null>(null);
	const hwLastRef = useRef<number | null>(null);

	const poll = useCallback(async () => {
		try {
			if (!read) return;
			const result = (await read.snapshot({ full: showAll }, BACKGROUND_CONTEXT)) as MonitorSnapshot;
			if (result.ok) {
				const next = result.metrics;
				if (speedWinSinceRef.current !== next.totals?.since) {
					speedWinRef.current = new Map();
					speedWinSinceRef.current = next.totals?.since;
				}
				for (const req of next.requests ?? []) {
					if (req.id) speedWinRef.current.set(req.id, req);
				}
				if (speedWinRef.current.size > SPEED_KEPT) {
					const sorted = [...speedWinRef.current.values()].sort((a, b) => (a.time ?? 0) - (b.time ?? 0));
					speedWinRef.current = new Map(sorted.slice(-SPEED_KEPT).map((r, i) => [r.id ?? `req-${i}`, r]));
				}
				const liveState = next.live?.state ?? "";
				const working = liveState !== "" && liveState !== "idle" && liveState !== "unloaded";
				const hwKey = `${next.totals?.since ?? ""}|${next.engine?.model ?? ""}`;
				const now = Date.now() / 1000;
				if (hwKeyRef.current !== hwKey) {
					hwWinRef.current = [];
					hwKeyRef.current = hwKey;
					hwLastRef.current = null;
				}
				const weight = hwLastRef.current === null ? 1 : Math.min(Math.max(now - hwLastRef.current, 0), HW_GAP_S);
				hwLastRef.current = now;
				if (working && weight > 0) {
					const hw: MonitorHardware = next.hardware ?? {};
					const gpus = [...(hw.gpus ?? [])].sort((a, b) => (a.index ?? 0) - (b.index ?? 0));
					if (gpus.length > 0 || finite(hw.gpu_power)) {
						hwWinRef.current.push({
							w: weight,
							p: finite(hw.gpu_power) ? hw.gpu_power : null,
							t: gpus.map((g) => (finite(g.temp) ? g.temp : null)),
							names: gpus.map((g) => g.name ?? ""),
						});
						if (hwWinRef.current.length > 21_600) {
							hwWinRef.current = hwWinRef.current.slice(-18_000);
						}
					}
				}
				setMetrics(next);
				setUpdatedAt(result.fetchedAt);
				setError(null);
				failures.current = 0;
			} else {
				failures.current += 1;
				const keyNeeded = result.error === "API key needed";
				setError(keyNeeded ? t("apiKeyNeeded") : result.error);
				if (!keyNeeded && failures.current >= 3) setError(t("serverNotReachable"));
			}
		} catch (cause) {
			failures.current += 1;
			const message = cause instanceof Error ? cause.message : t("disconnected");
			setError(failures.current >= 3 ? t("serverNotReachable") : message);
		}
	}, [read, t, showAll]);

	useEffect(() => {
		let active = true;
		let timer: ReturnType<typeof setTimeout> | undefined;
		const loop = async () => {
			await poll();
			if (active) timer = setTimeout(loop, 1_000);
		};
		void loop();
		return () => {
			active = false;
			if (timer !== undefined) clearTimeout(timer);
		};
	}, [poll]);

	const refresh = async () => {
		setRefreshing(true);
		await poll();
		setRefreshing(false);
	};

	const connection =
		metrics === null ? (error === null ? "connecting" : "disconnected") : error === null ? "live" : "stale";
	const connectionLabel =
		metrics === null
			? error === null
				? t("connecting")
				: t("disconnected")
			: error === null
				? t("live")
				: t("stale");

	const live = metrics?.live ?? {};
	const engine = metrics?.engine ?? {};
	const hw = metrics?.hardware ?? {};
	const st = metrics?.hardware_static ?? {};
	const history = metrics?.history ?? {};
	const totals = metrics?.totals;
	const lastRequest = metrics?.requests?.[0];

	const activeState = (live.queued ?? 0) > 0 ? "queued" : (live.state ?? "idle");
	let stateRowLabel = t("waitingForRequest");
	let stateRowDetail = "";
	let statePct = 0;
	let stateTone: "info" | undefined;

	if (live.state === "reading") {
		stateRowLabel = t("readingPrompt");
		stateTone = "info";
		if (finite(live.prompt_total) && live.prompt_total > 0) {
			statePct = Math.min(100, (100 * (live.prompt_read ?? 0)) / live.prompt_total);
			stateRowDetail = `${formatLocale(live.prompt_read ?? 0)} / ${formatLocale(live.prompt_total)} tokens · ${formatLocale(statePct, 0)}%`;
		} else if (finite(live.prompt_tokens)) {
			stateRowDetail = `${formatLocale(live.prompt_tokens)} tokens`;
		}
	} else if (live.state === "generating") {
		stateRowLabel = live.phase ? live.phase.charAt(0).toUpperCase() + live.phase.slice(1) : t("generating");
		if (finite(live.max_tokens) && live.max_tokens > 0) {
			statePct = Math.min(100, (100 * (live.generated ?? 0)) / live.max_tokens);
		}
		stateRowDetail = `${formatLocale(live.generated ?? 0)} tokens${finite(live.tok_s) ? ` · ${formatLocale(live.tok_s, 1)} tok/s` : ""}`;
	} else if (live.state === "unloaded") {
		stateRowLabel = t("unloaded");
		stateRowDetail = "Load brings it back. A message does too.";
	} else if (lastRequest) {
		stateRowDetail = `last: ${formatLocale(lastRequest.output_tokens ?? 0)} tokens${
			finite(lastRequest.decode_tok_s) ? ` at ${formatLocale(lastRequest.decode_tok_s, 1)} tok/s` : ""
		}`;
	}

	const stateBadges: Array<{ key: string; label: string; cls?: string }> = [
		{ key: "idle", label: t("idle") },
		{ key: "unloaded", label: t("unloaded") },
		{ key: "reading", label: t("reading"), cls: styles.badgeReading },
		{ key: "generating", label: t("generating"), cls: styles.badgeGenerating },
		{ key: "queued", label: t("queued"), cls: styles.badgeQueued },
		{ key: "error", label: t("error"), cls: styles.badgeError },
	];

	// Speed card values
	const avgDecode = metrics ? averageDecodeSpeed(metrics) : null;
	const avgPrefill = metrics ? averagePrefillSpeed(metrics) : null;
	const lastPrefill = lastRequest ? requestPrefillSpeed(lastRequest) : null;
	const decodeSpeed =
		live.state === "generating" && finite(live.tok_s)
			? live.tok_s
			: avgDecode !== null
				? avgDecode
				: finite(lastRequest?.decode_tok_s)
					? lastRequest.decode_tok_s
					: null;
	const decodeSub =
		live.state === "generating"
			? "Decode now"
			: avgDecode !== null
				? "Decode · run average"
				: lastRequest
					? "Decode last request"
					: "Decode";
	const prefillSpeed =
		live.state !== "idle" && finite(live.prefill_tok_s_mean)
			? live.prefill_tok_s_mean
			: avgPrefill !== null
				? avgPrefill
				: lastPrefill;
	const prefillSub =
		live.state === "reading"
			? "Prefill now"
			: live.state === "generating"
				? "Prefill this request"
				: avgPrefill !== null
					? "Prefill · run average"
					: lastRequest
						? "Prefill last request"
						: "Prefill";

	const speedRange = computeSpeedRange([...speedWinRef.current.values()]);
	const hwAvg = computeHwAverages(hwWinRef.current);
	const hwSpan = formatSpan(hwAvg.seconds);

	// Model card facts
	const modelSub = [
		engine.max_context ? `${formatContextSize(engine.max_context)} context` : null,
		engine.version ? `engine v${engine.version}` : null,
	]
		.filter((part): part is string => part !== null)
		.join(" · ");

	const modelFacts: Array<[string, string, string]> = [];
	if (totals?.requests) {
		const promptTokens = totals.prompt_tokens ?? 0;
		const reused = totals.reused ?? 0;
		const outputTokens = totals.output_tokens ?? 0;
		const readTokens = Math.max(0, promptTokens - reused);
		modelFacts.push([
			"Decode avg",
			finite(totals.decode_ms) && totals.decode_ms > 0 && outputTokens > 0
				? `${formatLocale(outputTokens / (totals.decode_ms / 1000), 1)} t/s`
				: "–",
			"Average answer speed since the server started.",
		]);
		modelFacts.push([
			"Prefill avg",
			finite(totals.prompt_ms) && totals.prompt_ms > 0 && readTokens > 0
				? `${formatLocale(readTokens / (totals.prompt_ms / 1000), 0)} t/s`
				: "–",
			"Average prompt speed since the server started, excluding reused cache tokens.",
		]);
		modelFacts.push([
			"Per request",
			`${formatLocale(promptTokens / totals.requests, 0)} in · ${formatLocale(outputTokens / totals.requests, 1)} out`,
			"Average prompt and answer length of one request.",
		]);
		modelFacts.push([
			"Prompt reused",
			promptTokens > 0 ? `${formatLocale((100 * reused) / promptTokens, 0)}%` : "–",
			"Share of prompt tokens served from cache.",
		]);
		const sinceTime = finite(totals.since)
			? new Date(totals.since * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
			: "start";
		modelFacts.push(["Since", `${sinceTime} · ${formatLocale(totals.requests)} requests`, "Server totals window."]);
	}

	// Hardware cards
	const gpus = hw.gpus ?? [];
	const multiGpu = gpus.length > 1;
	const perGpu = (format: (gpu: MonitorGpu) => string) =>
		gpus.map((g) => `GPU ${g.index ?? 0} ${format(g)}`).join(" · ");
	const unread = (value: unknown) => !finite(value) && !multiGpu && Boolean(st.gpu_note);

	// PCIe card
	const slowPcie = multiGpu && hw.gpu_pcie_bottleneck ? hw.gpu_pcie_bottleneck : null;
	const pcieGen = slowPcie ? (slowPcie.gen_max ?? slowPcie.gen) : (hw.gpu_pcie_gen_max ?? hw.gpu_pcie_gen);
	const pcieWidthVal = slowPcie ? slowPcie.width : hw.gpu_pcie_width;
	const pcieWidthMax = slowPcie ? slowPcie.width_max : hw.gpu_pcie_width_max;
	const pcieWidth = pcieWidthVal
		? `x${pcieWidthVal}${pcieWidthMax && pcieWidthMax > pcieWidthVal ? ` of x${pcieWidthMax}` : ""}`
		: "";
	const pcieRx = finite(hw.gpu_pcie_rx_mb)
		? `${formatLocale(hw.gpu_pcie_rx_mb, hw.gpu_pcie_rx_mb < 10 ? 1 : 0)} MB/s`
		: "";
	const pcieSub = multiGpu
		? `${perGpu(gpuLinkLabel)}${pcieRx ? ` · ${pcieRx} total` : ""}`
		: pcieRx === ""
			? unread(pcieGen)
				? "not available"
				: ""
			: `to GPU ${pcieRx}${hw.gpu_pcie_gen && pcieGen && hw.gpu_pcie_gen < pcieGen ? ` · idle Gen${hw.gpu_pcie_gen}` : ""}`;

	// Disk card
	const diskBig = finite(hw.disk_read_mb) && hw.disk_read_mb >= 1000;
	const diskVal = !finite(hw.disk_read_mb)
		? null
		: diskBig
			? formatLocale(hw.disk_read_mb / 1024, 2)
			: formatLocale(hw.disk_read_mb, hw.disk_read_mb < 10 ? 1 : 0);
	const diskUnit = !finite(hw.disk_read_mb) ? "" : diskBig ? "GB/s" : "MB/s";
	const diskSub = !finite(hw.disk_read_mb)
		? st.psutil === false
			? "needs psutil"
			: ""
		: finite(hw.disk_write_mb)
			? `write ${formatLocale(hw.disk_write_mb, 1)} MB/s`
			: "";

	// Context fill gauge + left-column bars
	const ctx = contextParts(metrics ?? {});
	const ctxTone =
		ctx.ctx > 0 && ctx.used > ctx.ctx ? "danger" : ctx.pct !== null && ctx.pct >= 85 ? "warn" : undefined;
	const ctxNow = activeState === "reading" ? "read" : activeState === "generating" ? "answer" : null;
	const cachedLen = ctx.ctx > 0 ? (GAUGE_ARC * ctx.cached * ctx.scale) / ctx.ctx : 0;
	const readLen = ctx.ctx > 0 ? (GAUGE_ARC * ctx.read * ctx.scale) / ctx.ctx : 0;
	const answerLen = ctx.ctx > 0 ? (GAUGE_ARC * ctx.answer * ctx.scale) / ctx.ctx : 0;

	const expertCacheBytes = (engine.expert_cache_mib ?? 0) * 1_048_576;
	const expertSlotsPct =
		finite(hw.gpu_mem_total) && hw.gpu_mem_total > 0 ? Math.min(100, (100 * expertCacheBytes) / hw.gpu_mem_total) : 0;
	const ramPct =
		finite(hw.ram_total) && hw.ram_total > 0 && finite(hw.ram_used)
			? Math.min(100, (100 * hw.ram_used) / hw.ram_total)
			: 0;
	const tempPct = finite(hw.gpu_temp) ? Math.min(100, Math.max(0, hw.gpu_temp)) : 0;

	const anyTempAvg = hwAvg.temps.some((x) => x !== null);
	const tempAvgText = anyTempAvg
		? `avg ${hwAvg.temps.map((x) => (x === null ? "–" : formatLocale(x, 0))).join(" / ")}`
		: "";
	const powerAvgText = hwAvg.power !== null ? `avg ${formatLocale(hwAvg.power, 0)} W` : "";

	return (
		<div
			className={styles.monitor}
			data-inference-monitor=""
			data-testid="monitor"
			data-inference-monitor-connection={connection}
		>
			<Card padded={false}>
				<div className={styles.cardInner}>
					<div className={styles.stateHead}>
						<div className={styles.stateLeft}>
							<span className={styles.cardTitle}>{t("modelState")}</span>
							<span className={styles.badges}>
								{stateBadges.map((item) => {
									const lit = item.key === activeState || item.key === live.state;
									return (
										<span
											key={item.key}
											className={`${styles.badge} ${item.cls ?? ""} ${lit ? styles.badgeOn : ""}`}
										>
											{item.label}
										</span>
									);
								})}
							</span>
						</div>
						<div className={styles.stateRight}>
							<span>
								<span className={styles.connDot} data-conn={connection} />
								{connectionLabel}
							</span>
							{updatedAt !== null ? <span>{t("updated", new Date(updatedAt).toLocaleTimeString())}</span> : null}
							<Button
								hierarchy="tertiary"
								data-inference-monitor-refresh
								pending={refreshing}
								onClick={() => void refresh()}
							>
								{refreshing ? t("refreshing") : t("refresh")}
							</Button>
						</div>
					</div>
					<div className={styles.stateRow}>
						<span>{stateRowLabel}</span>
						<span className={styles.muted}>{stateRowDetail}</span>
					</div>
					<div className={styles.progress} data-tone={stateTone}>
						<div className={styles.progressBar} style={{ width: `${statePct}%` }} />
					</div>
					<ErrorLine text={error ?? undefined} />
				</div>
			</Card>

			{metrics !== null ? (
				<>
					<div className={styles.metrics}>
						<Card padded={false}>
							<div className={styles.metricCard}>
								<span className={styles.metricLabel} title="Which model this server runs.">
									{t("model")}
								</span>
								<span className={styles.modelName} title={engine.model ?? ""}>
									{engine.model ?? "–"}
								</span>
								<span className={styles.metricSub}>{modelSub}</span>
								<div className={styles.modelFacts}>
									{modelFacts.length > 0 ? (
										modelFacts.map(([k, v, tip]) => (
											<div key={k} style={{ display: "contents" }}>
												<span className={styles.mfKey} title={tip}>
													{k}
												</span>
												<span className={styles.mfVal}>{v}</span>
											</div>
										))
									) : (
										<span className={`${styles.mfKey} ${styles.mfWide}`}>
											Averages start with the first request.
										</span>
									)}
								</div>
							</div>
						</Card>

						<Card padded={false}>
							<div className={styles.metricCard}>
								<span className={styles.metricLabel}>{t("speed")}</span>
								<div className={styles.speedValues}>
									<div>
										<span className={styles.metricValue}>
											{decodeSpeed === null ? (
												"–"
											) : (
												<>
													{formatLocale(decodeSpeed, 1)}
													<small>t/s</small>
												</>
											)}
										</span>
										<span className={styles.metricSub}>{decodeSub}</span>
										<span
											className={`${styles.metricSub} ${styles.speedRange}`}
											title={
												speedRange.decode
													? `Slowest and fastest of the last ${formatLocale(speedRange.decode.n)} requests.`
													: ""
											}
										>
											{speedRange.decode
												? `min ${formatLocale(speedRange.decode.min, 1)} · max ${formatLocale(speedRange.decode.max, 1)}`
												: ""}
										</span>
									</div>
									<div>
										<span className={styles.metricValue}>
											{prefillSpeed === null ? (
												"–"
											) : (
												<>
													{formatLocale(prefillSpeed, 0)}
													<small>t/s</small>
												</>
											)}
										</span>
										<span className={styles.metricSub}>{prefillSub}</span>
										<span
											className={`${styles.metricSub} ${styles.speedRange}`}
											title={
												speedRange.prefill
													? `Slowest and fastest of the last ${formatLocale(speedRange.prefill.n)} requests.`
													: ""
											}
										>
											{speedRange.prefill
												? `min ${formatLocale(speedRange.prefill.min, 0)} · max ${formatLocale(speedRange.prefill.max, 0)}`
												: ""}
										</span>
									</div>
								</div>
								<AreaSparkline values={history.tok_s} secondaryValues={history.prefill_tok_s_mean} />
							</div>
						</Card>

						<MetricCard
							label={t("gpu")}
							hint="Share of the time the GPU had work to do."
							value={finite(hw.gpu_util) ? formatLocale(hw.gpu_util, 0) : null}
							unit="%"
							sub={
								multiGpu
									? perGpu((g) => (finite(g.util) ? `${formatLocale(g.util, 0)}%` : "–"))
									: (st.gpu_name ?? (st.gpu_note ? "not available" : ""))
							}
							sparkValues={history.gpu_util}
							sparkMax={100}
						/>

						<MetricCard
							label={t("vram")}
							value={finite(hw.gpu_mem_used) ? formatBinaryGB(hw.gpu_mem_used, 1) : null}
							unit={finite(hw.gpu_mem_total) ? `/ ${formatBinaryGB(hw.gpu_mem_total, 0)} GB` : "GB"}
							sub={
								multiGpu
									? perGpu((g) => (finite(g.mem_used) ? `${formatBinaryGB(g.mem_used, 1)} GB` : "–"))
									: engine.expert_slots
										? `${formatLocale(engine.expert_slots)} experts cached`
										: st.gpu_note
											? "not available"
											: ""
							}
							sparkValues={history.gpu_mem_used}
							sparkMax={hw.gpu_mem_total}
						/>

						<MetricCard
							label={t("temp")}
							value={finite(hw.gpu_temp) ? formatLocale(hw.gpu_temp, 0) : null}
							unit="°C"
							sub={
								multiGpu
									? perGpu((g) => (finite(g.temp) ? `${formatLocale(g.temp, 0)}°` : "–"))
									: unread(hw.gpu_temp)
										? "not available"
										: ""
							}
							subTitle={unread(hw.gpu_temp) ? st.gpu_note : undefined}
							extraSub={tempAvgText}
							extraSubTitle={
								anyTempAvg ? `Average temperature while working over the ${hwSpan} watched.` : undefined
							}
							sparkValues={history.gpu_temp}
							sparkMax={90}
							sparkTone="warn"
						/>

						<MetricCard
							label={t("power")}
							value={finite(hw.gpu_power) ? formatLocale(hw.gpu_power, 0) : null}
							unit="W"
							sub={
								multiGpu
									? perGpu((g) =>
											finite(g.power)
												? `${formatLocale(g.power, 0)} W${g.power_limit ? ` of ${formatLocale(g.power_limit, 0)} W limit` : ""}`
												: "–",
										)
									: hw.gpu_power_limit
										? `of ${formatLocale(hw.gpu_power_limit, 0)} W limit`
										: unread(hw.gpu_power)
											? "not available"
											: ""
							}
							subTitle={unread(hw.gpu_power) ? st.gpu_note : undefined}
							extraSub={powerAvgText}
							extraSubTitle={
								hwAvg.power !== null ? `Average power while working over the ${hwSpan} watched.` : undefined
							}
							sparkValues={history.gpu_power}
							sparkMax={hw.gpu_power_limit}
						/>

						<MetricCard
							label={t("pcie")}
							value={pcieGen ? `Gen${pcieGen}` : null}
							unit={pcieWidth}
							sub={pcieSub}
							subTitle={unread(pcieGen) ? st.gpu_note : undefined}
							sparkValues={history.gpu_pcie_rx_mb}
							sparkTone="info"
						/>

						<MetricCard
							label={t("cpu")}
							value={finite(hw.cpu) ? formatLocale(hw.cpu, 0) : null}
							unit="%"
							sub={st.threads ? `${st.cores ? `${st.cores} cores · ` : ""}${st.threads} threads` : ""}
							sparkValues={history.cpu}
							sparkMax={100}
						/>

						<MetricCard
							label={t("disk")}
							value={diskVal}
							unit={diskUnit}
							sub={diskSub}
							sparkValues={history.disk_read_mb}
							sparkTone="info"
						/>
					</div>

					<div className={styles.monitorRow}>
						<Card padded={false}>
							<div className={styles.ctxCard}>
								<span className={styles.cardTitle}>{t("context")}</span>
								<div className={styles.ctxGauge}>
									<svg className={styles.gaugeSvg} viewBox="0 0 120 120" aria-hidden="true">
										<circle
											className={styles.gaugeTrack}
											cx="60"
											cy="60"
											r="50"
											fill="none"
											strokeWidth="10"
											strokeLinecap="round"
											strokeDasharray="235.6 314.2"
											transform="rotate(135 60 60)"
										/>
										<circle
											className={`${styles.gaugeFill} ${styles.segCached}`}
											cx="60"
											cy="60"
											r="50"
											fill="none"
											strokeWidth="10"
											strokeDasharray={`${cachedLen.toFixed(1)} 314.2`}
											strokeDashoffset="0"
											style={{ opacity: cachedLen >= 1 ? 1 : 0 }}
											transform="rotate(135 60 60)"
										/>
										<circle
											className={`${styles.gaugeFill} ${styles.segRead}`}
											cx="60"
											cy="60"
											r="50"
											fill="none"
											strokeWidth="10"
											strokeDasharray={`${readLen.toFixed(1)} 314.2`}
											strokeDashoffset={`${(-cachedLen).toFixed(1)}`}
											style={{ opacity: readLen >= 1 ? 1 : 0 }}
											transform="rotate(135 60 60)"
										/>
										<circle
											className={`${styles.gaugeFill} ${styles.segAnswer}`}
											cx="60"
											cy="60"
											r="50"
											fill="none"
											strokeWidth="10"
											strokeDasharray={`${answerLen.toFixed(1)} 314.2`}
											strokeDashoffset={`${(-(cachedLen + readLen)).toFixed(1)}`}
											style={{ opacity: answerLen >= 1 ? 1 : 0 }}
											transform="rotate(135 60 60)"
										/>
									</svg>
									<div className={styles.ctxGaugeLabel}>
										<span className={styles.ctxGaugePct} data-tone={ctxTone}>
											{ctx.pct === null ? "–" : `${ctx.pct}%`}
										</span>
										<span className={styles.muted}>
											{ctx.ctx > 0 ? `${formatCompactCount(ctx.used)} / ${formatContextSize(ctx.ctx)}` : "–"}
										</span>
									</div>
								</div>

								<ul className={styles.ctxLegend}>
									<li title="Prompt tokens the engine already had in its cache.">
										<span className={`${styles.ctxKey} ${styles.ctxKeyCached}`} />
										<span>{t("cached")}</span>
										<span className={styles.muted}>{formatCompactCount(ctx.cached)}</span>
									</li>
									<li
										className={ctxNow === "read" ? styles.ctxLegendNow : undefined}
										title="Prompt tokens being read now."
									>
										<span className={`${styles.ctxKey} ${styles.ctxKeyRead}`} />
										<span>{t("readingTokens")}</span>
										<span className={styles.muted}>{formatCompactCount(ctx.read)}</span>
									</li>
									<li
										className={ctxNow === "answer" ? styles.ctxLegendNow : undefined}
										title="Tokens of the answer written so far."
									>
										<span className={`${styles.ctxKey} ${styles.ctxKeyAnswer}`} />
										<span>{t("answer")}</span>
										<span className={styles.muted}>{formatCompactCount(ctx.answer)}</span>
									</li>
									<li title="Room left in this model's context window.">
										<span className={`${styles.ctxKey} ${styles.ctxKeyFree}`} />
										<span>{t("free")}</span>
										<span className={styles.muted}>{ctx.ctx > 0 ? formatCompactCount(ctx.free) : "–"}</span>
									</li>
								</ul>

								{activeState === "queued" ? <p className={styles.ctxNote}>{t("waitingInQueue")}</p> : null}

								<div className={styles.barRow}>
									<span>{t("experts")}</span>
									<span className={styles.muted}>
										{engine.expert_slots
											? `${formatLocale(engine.expert_slots)} · ${formatBinaryGB(expertCacheBytes, 1)} GB`
											: "–"}
									</span>
								</div>
								<div className={styles.progress}>
									<div className={styles.progressBar} style={{ width: `${expertSlotsPct}%` }} />
								</div>

								<div className={styles.barRow}>
									<span>{t("ram")}</span>
									<span className={styles.muted}>
										{finite(hw.ram_total)
											? `${formatBinaryGB(hw.ram_used, 1)} / ${formatBinaryGB(hw.ram_total, 0)} GB`
											: "–"}
									</span>
								</div>
								<div className={styles.progress} data-tone={ramPct > 92 ? "danger" : undefined}>
									<div className={styles.progressBar} style={{ width: `${ramPct}%` }} />
								</div>

								<div className={styles.barRow}>
									<span>{t("gpuTemperature")}</span>
									<span className={styles.muted}>
										{finite(hw.gpu_temp) ? `${formatLocale(hw.gpu_temp, 0)} °C` : "–"}
									</span>
								</div>
								<div className={styles.progress} data-tone="warn">
									<div className={styles.progressBar} style={{ width: `${tempPct}%` }} />
								</div>
							</div>
						</Card>

						<RecentRequestsCard
							metrics={metrics}
							full={showAll}
							onToggleFull={() => setShowAll((value) => !value)}
						/>
					</div>

					{metrics.conversation_cache ? <ConversationCacheCard cache={metrics.conversation_cache} /> : null}
				</>
			) : null}
		</div>
	);
}

export function MonitorView(props: ThingViewProps<typeof MonitorKind, typeof MONITOR_READ>) {
	return <MonitorScreen held={props.held} />;
}
