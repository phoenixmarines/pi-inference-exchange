/**
 * Inference AI Exchange provider for Pi (router.inference.ai.exchange)
 *
 * Two things:
 *
 * 1. Provider with live model discovery. Pi's catalog for the exchange comes
 *    from `GET /v1/models`, so `/model` always shows current models and prices
 *    instead of a hand-maintained list. The last good list is cached on disk so
 *    startup works offline. A small static list is used if no cache exists yet.
 *
 * 2. Per-call cost log, like OpenRouter's usage accounting. Every assistant
 *    message from this provider appends a session entry with tokens, cost and
 *    latency, updates a footer status with the running session total, and
 *    writes a line to ~/.pi/agent/inference-ai-exchange-costs.jsonl.
 *    `/exchange-cost` prints the summary.
 *
 * Auth: pi resolves the provider key the same way it does for a request —
 * `auth.json` first, then `models.json`, then `ARCHITECT_API_KEY` /
 * `LIQUID_API_KEY`. Never read process.env alone, or a key stored through
 * `/login` is invisible to the extension.
 * Optional: ARCHITECT_CAP_USD sets the per-request price cap header
 *   `x-architect-cap-usd` (default 1.00). The exchange locks the cap before the
 *   first token and refuses the request if it cannot be met.
 *
 * Provider preference: each model can pin its own providers through
 * `inference-exchange-prefer.json` in the agent dir (see that file's shape below).
 * Without the file, `ARCHITECT_PREFER_MODELS` x `ARCHITECT_PREFER_PROVIDERS`
 * apply one shared list instead.
 *
 * A preference is an ordering, not a hard limit: unlisted providers still serve
 * when the pinned ones have no eligible offer, so a stale handle can never block a
 * call. `x-architect-cache-hit-rate` matters alongside it, because ranking
 * otherwise assumes no input is cached and would leave a cheap-cache-read offer
 * behind a cheaper uncached one.
 * Only `models` and `providers.prefer` are usable from a header: the exchange
 * refuses `candidates.models.allow` and `rank.strategy` in `x-architect-rules`.
 */

import * as fs from "node:fs";
import * as path from "node:path";
import { Text } from "@earendil-works/pi-tui";
import { getAgentDir, type ExtensionAPI, type ExtensionContext, type ProviderModelConfig } from "@earendil-works/pi-coding-agent";

const PROVIDER_ID = "inference-ai-exchange";
const PROVIDER_NAME = "Inference AI Exchange";
const BASE_URL = "https://router.inference.ai.exchange/v1";
const MODELS_URL = `${BASE_URL}/models?kind=chat`;
const KEY_ENV = "ARCHITECT_API_KEY";
const KEY_ENV_FALLBACK = "LIQUID_API_KEY";
const CAP_ENV = "ARCHITECT_CAP_USD";
const DEFAULT_CAP_USD = "1.00";
const PREFER_FILE = "inference-exchange-prefer.json";
/**
 * Preference defaults shipped with the package (repo root). The agent-dir
 * `inference-exchange-prefer.json` — if present — *overrides* it key by key,
 * so a personal setting never blocks package updates from adding pins.
 */
const BUNDLED_PREFER_FILE = "inference-exchange-prefer.json";
const PREFER_MODELS_ENV = "ARCHITECT_PREFER_MODELS";
const PREFER_PROVIDERS_ENV = "ARCHITECT_PREFER_PROVIDERS";
const CACHE_HIT_RATE_ENV = "ARCHITECT_CACHE_HIT_RATE";
const DEFAULT_PREFER_MODELS = "mimo-v2.6-flash";
const DEFAULT_PREFER_PROVIDERS = "boundless,marscompute";
/** Observed hit rate for this workload (98% cached on real calls). */
const DEFAULT_CACHE_HIT_RATE = "0.98";

const COST_ENTRY_TYPE = "inference-ai-exchange-cost";
const COST_LOG_FILE = "inference-ai-exchange-costs.jsonl";
const CACHE_FILE = "inference-ai-exchange-models.json";
const STATUS_KEY = "exchange-cost";
const RECEIPT_TIMEOUT_MS = 2_000;
const RECEIPT_RETRY_DELAY_MS = 500;

/** Used until the live fetch or the on-disk cache provides a real list. */
const FALLBACK_MODELS: ProviderModelConfig[] = [
	{
		id: "architect.auto",
		name: "architect.auto",
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		reasoning: true,
		contextWindow: 2_000_000,
		maxTokens: 1_048_576,
	},
	{
		id: "glm-5.3",
		name: "glm-5.3",
		input: ["text"],
		cost: { input: 0.04, output: 0.035, cacheRead: 0.0086, cacheWrite: 0.04 },
		reasoning: true,
		contextWindow: 1_048_576,
		maxTokens: 1_048_576,
	},
	{
		id: "claude-sonnet-5",
		name: "claude-sonnet-5",
		input: ["text", "image"],
		cost: { input: 2.0, output: 9.99, cacheRead: 0.2, cacheWrite: 2.5 },
		reasoning: true,
		contextWindow: 1_000_000,
		maxTokens: 32_768,
	},
	{
		id: "qwen3.8-27b",
		name: "qwen3.8-27b",
		input: ["text", "image"],
		cost: { input: 0.0202, output: 0.13, cacheRead: 0.0056, cacheWrite: 0.0253 },
		reasoning: true,
		contextWindow: 262_144,
		maxTokens: 235_929,
	},
];

// ---------------------------------------------------------------------------
// Config helpers
// ---------------------------------------------------------------------------

function envValue(name: string): string | undefined {
	const raw = process.env[name];
	if (raw === undefined) return undefined;
	const trimmed = raw.trim();
	return trimmed.length > 0 ? trimmed : undefined;
}

/**
 * Unlike `envValue`, an explicitly empty value is a setting, not an absence:
 * `ARCHITECT_PREFER_PROVIDERS=""` turns the preference off.
 */
function csvSetting(name: string, fallback: string): string[] {
	const raw = process.env[name];
	const effective = raw === undefined ? fallback : raw;
	return effective
		.split(",")
		.map((entry) => entry.trim())
		.filter((entry) => entry.length > 0);
}

function preferModels(): string[] {
	return csvSetting(PREFER_MODELS_ENV, DEFAULT_PREFER_MODELS);
}

function preferProviders(): string[] {
	return csvSetting(PREFER_PROVIDERS_ENV, DEFAULT_PREFER_PROVIDERS);
}

/**
 * Per-model preference.
 *
 * `inference-exchange-prefer.json` wins when present, so each model can pin a
 * different set of providers. Without it the env vars apply one shared list.
 *
 *   {
 *     "cacheHitRate": 0.98,
 *     "default": null,
 *     "models": {
 *       "mimo-v2.6-flash": ["boundless", "marscompute"],
 *       "glm-*":            { "prefer": ["marscompute"], "cacheHitRate": 1.0 },
 *       "claude-*":         []
 *     }
 *   }
 *
 * A string array is shorthand for `{ "prefer": [...] }`. `*` is a wildcard,
 * matching the exchange's own pattern style. `[]` means "pin nothing for this
 * model", which also beats `default`. `default` covers models no key matches;
 * absent or `null` means no preference at all.
 */
type PreferEntry = string[] | { prefer?: string[]; cacheHitRate?: number };

interface PreferFile {
	default?: string[] | null;
	cacheHitRate?: number;
	models?: Record<string, PreferEntry>;
}

interface ResolvedPreference {
	providers: string[];
	cacheHitRate?: number;
	matchedBy?: string;
}

/**
 * One preference source. Layers are resolved strongest first; within a layer,
 * an exact model key beats a `*` pattern (longest literal span wins between
 * patterns), and a value that the layer did not declare inherits below.
 */
interface PreferLayer {
	/** How `/exchange-prefer` should name this source. */
	name: string;
	byId: Map<string, PreferEntry>;
	defaultPrefer?: string[];
	declaredDefault: boolean;
	defaultCacheHitRate?: number;
	declaredRate: boolean;
}

interface PreferState {
	layers: PreferLayer[]; // strongest first
	/** File mtimes watched for reload: user file, bundled file (-1 = absent). */
	mtimes: [number, number];
	/** Human summary for commands. */
	source: string;
	userFile: string;
	bundledFile: string;
}

let preferCache: PreferState | undefined;
/**
 * Env tier, snapshot once per process. Re-reading env on every rebuild would
 * freeze env semantics differently from file semantics; files rebuild on
 * mtime change, env stays stable for the process lifetime.
 */
let envLayer: PreferLayer | undefined;

function preferFilePath(): string {
	return agentFilePath(PREFER_FILE);
}

function normalizePrefer(value: unknown): string[] | undefined {
	if (!Array.isArray(value)) return undefined;
	const list = value
		.filter((entry): entry is string => typeof entry === "string")
		.map((entry) => entry.trim())
		.filter((entry) => entry.length > 0);
	// `[]` is a value: it pins nothing, and beats `default`.
	return list;
}

function normalizeRate(value: unknown): number | undefined {
	if (typeof value !== "number" || !Number.isFinite(value)) return undefined;
	return value >= 0 && value <= 1 ? value : undefined;
}

function fileMtime(file: string): number {
	try {
		return fs.statSync(file).mtimeMs;
	} catch {
		return -1;
	}
}

function entryParts(entry: PreferEntry | undefined): { prefer?: string[]; rate?: number; optedOut?: boolean } {
	if (entry === undefined) return {};
	if (Array.isArray(entry)) {
		const list = normalizePrefer(entry) ?? [];
		// A shorthand `[]` opts the model out entirely: no pin and no inherited
		// cache rate, so listing a model to leave it alone really leaves it alone.
		return { prefer: list, optedOut: list.length === 0 };
	}
	if (entry && typeof entry === "object") {
		const prefer = normalizePrefer(entry.prefer);
		return { prefer, rate: normalizeRate(entry.cacheHitRate), optedOut: prefer !== undefined && prefer.length === 0 };
	}
	return {};
}

/** Exact match, or a `*` pattern in the exchange's style (`glm-*`, `*-mini`). */
function patternMatches(pattern: string, id: string): boolean {
	if (!pattern.includes("*")) return pattern === id;
	const source = pattern
		.split("*")
		.map((segment) => segment.replace(/[.+?^${}()|[\]\\]/g, "\\$&"))
		.join(".*");
	try {
		return new RegExp(`^${source}$`).test(id);
	} catch {
		return false;
	}
}

/**
 * Load preference config from a JSON file. Returns undefined when missing.
 * `which` labels the file in the source shown by `/exchange-prefer`.
 */
function parsePreferFileAt(file: string, which: string): PreferLayer | undefined {
	if (!fs.existsSync(file)) return undefined;
	let mtimeMs = -1;
	try {
		mtimeMs = fs.statSync(file).mtimeMs;
	} catch {
		return undefined;
	}
	try {
		const parsed = JSON.parse(fs.readFileSync(file, "utf8")) as PreferFile;
		if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return undefined;
		const byId = new Map<string, PreferEntry>();
		for (const [key, value] of Object.entries(parsed.models ?? {})) {
			if (typeof key === "string" && key.length > 0) byId.set(key, value);
		}
		return {
			name: which === "user" ? file : `${file} (bundled with the package)`,
			byId,
			// `null` is an explicit "none" and beats a bundled default; an absent
			// key means "not declared here, take the inherited value".
			declaredDefault: parsed.default !== undefined,
			defaultPrefer: parsed.default === null ? undefined : normalizePrefer(parsed.default),
			declaredRate: parsed.cacheHitRate !== undefined,
			defaultCacheHitRate: normalizeRate(parsed.cacheHitRate as number),
		};
	} catch {
		// A malformed file must not take the provider down.
		return { name: `${file} (unreadable — ignoring this layer)`, byId: new Map(), declaredDefault: false, declaredRate: false };
	}
}

/** Env layer — only when the preference env vars are explicitly set (and for
 * `ARCHITECT_CACHE_HIT_RATE` when set); otherwise the bundled file owns the
 * defaults, so package updates can change them. */
function preferFromEnv(): PreferLayer | undefined {
	const byId = new Map<string, PreferEntry>();
	const envConfigured = envValue(PREFER_MODELS_ENV) !== undefined || envValue(PREFER_PROVIDERS_ENV) !== undefined;
	if (envConfigured) {
		for (const id of csvSetting(PREFER_MODELS_ENV, DEFAULT_PREFER_MODELS)) byId.set(id, preferProviders());
	}
	const rawRate = envValue(CACHE_HIT_RATE_ENV);
	const rate = rawRate === undefined ? undefined : normalizeRate(Number.parseFloat(rawRate));
	if (byId.size === 0 && rate === undefined) return undefined;
	return {
		name: `environment (${[envConfigured ? `${PREFER_MODELS_ENV} / ${PREFER_PROVIDERS_ENV}` : null, rawRate !== undefined ? CACHE_HIT_RATE_ENV : null].filter(Boolean).join(", ")})`,
		byId,
		declaredDefault: false,
		declaredRate: rawRate !== undefined && rate !== undefined,
		defaultCacheHitRate: rate,
	};
}

/**
 * Bundled defaults ship with the package (repo root) so preference changes
 * arrive through `pi update --extensions`. Resolve by import.meta first (works
 * for local and most installs); fall back to a search under the agent dir's
 * git/npm package roots when a bundled runtime evaluates the module without a
 * file URL (data: URL), which would defeat a relative path.
 */
/**
 * Candidate locations, resolved ONCE per process.
 *
 * This used to walk the agent `git`/`npm` trees on every call, and catalog load
 * calls it once per model (712+) — recursing into another package's committed
 * `node_modules` (pi-web-access-exa ships a 63MB tree) made `readdir` 72% of a
 * CPU profile and startup took ~28s. One discovery pass costs tens of ms; per-
 * call cost afterwards is a single file stats.
 */
let bundledCandidates: string[] | undefined;
function bundledPreferCandidates(): string[] {
	if (bundledCandidates) return bundledCandidates;
	const candidates: string[] = [];
	const fromModule = fileURLToPathSafe(import.meta.url);
	if (fromModule) {
		// Layout: <package> / extensions / inference-ai-exchange.ts → root is one up.
		candidates.push(path.resolve(path.dirname(fromModule), "..", BUNDLED_PREFER_FILE));
	}
	for (const root of [path.join(getAgentDir(), "git"), path.join(getAgentDir(), "npm")]) {
		candidates.push(...walkForPackageFile(root, BUNDLED_PREFER_FILE));
	}
	return (bundledCandidates = [...new Set(candidates)]);
}

/** Find `fileName` inside a `pi-inference-exchange` package dir, depth-capped. */
function walkForPackageFile(dir: string, fileName: string, depth = 4): string[] {
	const out: string[] = [];
	let entries: fs.Dirent[];
	try {
		entries = fs.readdirSync(dir, { withFileTypes: true });
	} catch {
		return out;
	}
	for (const entry of entries) {
		if (depth <= 0) break;
		if (!entry.isDirectory()) continue;
		// Package dir by its install name (e.g. .../git/github.com/<owner>/
		// pi-inference-exchange/); the preference file sits at its root. The
		// `pi-inference-exchange` directory itself also matches the recursion below.
		const full = path.join(dir, entry.name);
		if (!entry.name.startsWith(".")) {
			const hit = path.join(full, fileName);
			if (entry.name.includes("inference-exchange") && fs.existsSync(hit) && fs.statSync(hit).isFile()) {
				out.push(hit);
				if (out.length >= 4) break;
			}
		}
		out.push(...walkForPackageFile(full, fileName, depth - 1));
		if (out.length >= 4) break;
	}
	return out;
}

/**
 * The bundled preference file on disk, or undefined.
 *
 * Discovery runs once per process (memo states below): the hot path calls this
 * for every model in a catalog refresh and on every request header, so it must
 * cost at most one `stat`, never a tree scan. A negative result is remembered
 * (installed-after-start needs a restart); a positive path that stops existing
 * (package swapped mid-run) triggers one re-discovery.
 */
let bundledResolved = false;
let bundledPath: string | undefined;

function isRegularFile(file: string): boolean {
	try {
		return fs.statSync(file).isFile();
	} catch {
		return false;
	}
}

function existingBundledPrefer(): string | undefined {
	if (!bundledResolved) {
		bundledPath = bundledPreferCandidates().find(isRegularFile);
		bundledResolved = true;
	} else if (bundledPath && !isRegularFile(bundledPath)) {
		// The memoized file vanished (its package was re-installed/removed): find
		// the new location instead of going blind for the rest of the session.
		bundledCandidates = undefined;
		bundledPath = bundledPreferCandidates().find(isRegularFile);
		if (!bundledPath) return undefined;
	}
	return bundledPath;
}

/** jiti gives extensions a data: URL; return undefined so a fallback applies. */
function fileURLToPathSafe(url: unknown): string | undefined {
	const href = String(url ?? "");
	if (!href.startsWith("file:")) return undefined;
	try {
		const parsed = new URL(href);
		// Windows: /C:/… → C:/…
		return decodeURIComponent(parsed.pathname).replace(/^\/(.:)/, "$1");
	} catch {
		return undefined;
	}
}

/**
 * Layer rules (settled semantics, applied in tier order — user file, then
 * env-vars layer, then the bundled file that ships with the package):
 *
 *   exact key beat a `*` pattern inside one tier (longest literal span wins
 *   between patterns). First tier that MATCHES decides everything for that
 *   model — continuation only happens when the tier is silent:
 *
 *     entry hits: prefer list AND cache rate come from that single entry
 *       (inline cacheHitRate -- or the tier's declared top-level rate when the
 *       entry carries no rate -- never a rate from another tier);
 *     `[ ]` (array entry): pinned off. No prefer list, no inherited rate.
 *     no entry hit on any tier: walk tiers for an explicit non-null `default`;
 *     a tier declaring `default: null` ends that walk (explicit "none").
 *
 * Tie to the original design: a bundle update can advance defaults (new pins,
 * cache rates) while personal preference files only need to record actual
 * overrides on top.
 */
function reloadPrefer(): PreferState {
	const userFile = preferFilePath();
	const bundledFile = existingBundledPrefer();
	const mtimes: [number, number] = [fileMtime(userFile), bundledFile ? fileMtime(bundledFile) : -1];
	const stages: PreferLayer[] = [];
	const parsedUser = parsePreferFileAt(userFile, "user");
	if (parsedUser) stages.push(parsedUser);
	// Env layer: snapshot once per process, because reading env on every rebuild
	// would change meaning mid-session; preference file edits rebuild only file tiers.
	envLayer ??= preferFromEnv();
	if (envLayer) stages.push(envLayer);
	const parsedBundled = bundledFile ? parsePreferFileAt(bundledFile, "bundled") : undefined;
	if (parsedBundled) stages.push(parsedBundled);
	return {
		stages,
		mtimes,
		userFile,
		bundledFile: bundledFile ?? bundledPreferCandidates()[0] ?? undefined,
	};
}

function currentPrefer(): PreferState {
	const userFile = preferFilePath();
	const bundledFile = existingBundledPrefer();
	const mtimes: [number, number] = [fileMtime(userFile), bundledFile ? fileMtime(bundledFile) : -1];
	if (!preferCache || preferCache.mtimes[0] !== mtimes[0] || preferCache.mtimes[1] !== mtimes[1]) {
		return reloadPrefer();
	}
	return preferCache;
}

/** Best pattern inside one tier: longest literal (`*` stripped) wins; exact already handled. */
function bestPatternKey(keys: Iterable<string>, id: string): string | undefined {
	let best: string | undefined;
	let bestScore = -1;
	for (const key of keys) {
		if (!key.includes("*") || !patternMatches(key, id)) continue;
		const score = key.replace(/\*/g, "").length;
		if (score > bestScore) {
			best = key;
			bestScore = score;
		}
	}
	return best;
}

function resolvePreference(modelId: string): ResolvedPreference {
	const { stages } = currentPrefer();

	// 1. First matching tier (exact key inside the tier, then best pattern).
	for (const stage of stages) {
		const key = stage.byId.has(modelId) ? modelId : bestPatternKey(stage.byId.keys(), modelId);
		if (key === undefined) continue;
		const { prefer, rate, optedOut } = entryParts(stage.byId.get(key));
		if (optedOut) {
			// Explicit empty list: no pin, no inherited rate, no deeper tier voice.
			return { providers: [], cacheHitRate: rate, matchedBy: `${key} (${stage.name})` };
		}
		return {
			providers: prefer ?? [],
			// Inline rate wins; a tier declaring a top-level rate covers its own hits;
			// otherwise no rate (never inherit a rate from another tier's hit).
			cacheHitRate: rate ?? (stage.declaredRate ? stage.defaultCacheHitRate : undefined),
			matchedBy: `${key} (${stage.name})`,
		};
	}

	// 2. No entry hit: walk tiers for an explicit, non-null default.
	for (const stage of stages) {
		if (!stage.declaredDefault) continue;
		if (stage.defaultPrefer) {
			// Rate: the declaring tier's own top-level rate when it has one; else the
			// first tier (in order) that declares a rate at all.
			const rateOwner = stage.declaredRate ? stage : stages.find((entry) => entry.declaredRate);
			return {
				providers: stage.defaultPrefer,
				cacheHitRate: rateOwner?.defaultCacheHitRate,
				matchedBy: `default (${stage.name})`,
			};
		}
		// declared null/empty ends the walk: explicitly no default on this and
		// any weaker tier.
		return { providers: [] };
	}
	return { providers: [] };
}

/**
 * Write both preference headers onto a header bag.
 *
 * `delete` only belongs on the catalog path, where the bag persists across config
 * changes. The per-request path is a fresh bag, so it only ever sets — deleting
 * there would clobber a rule the user configured themselves.
 */
function writePreferenceHeaders(modelId: string, headers: Record<string, string>, strip: boolean): void {
	const { providers, cacheHitRate } = resolvePreference(modelId);

	if (providers.length > 0) {
		headers["x-architect-rules"] = JSON.stringify({ candidates: { providers: { prefer: providers } } });
	} else if (strip) {
		delete headers["x-architect-rules"];
	}

	if (cacheHitRate !== undefined) {
		headers["x-architect-cache-hit-rate"] = cacheHitRate.toFixed(2);
	} else if (strip) {
		delete headers["x-architect-cache-hit-rate"];
	}
}

/**
 * Attach the preference to a model. Applied on fetch *and* on cache read, so a
 * catalog cached before a setting change is never stale about it.
 */
function applyPreference(model: ProviderModelConfig): ProviderModelConfig {
	const headers = { ...model.headers };
	writePreferenceHeaders(model.id, headers, true);

	if (Object.keys(headers).length === 0) {
		const { headers: _drop, ...rest } = model;
		return rest as ProviderModelConfig;
	}
	return { ...model, headers };
}

/** Pi resolves this at request time, so a key exported later still works. */
function apiKeySpec(): string {
	return `$${KEY_ENV}`;
}

function capHeaderValue(): string {
	const raw = envValue(CAP_ENV);
	if (!raw) return DEFAULT_CAP_USD;
	const value = Number.parseFloat(raw);
	return Number.isFinite(value) && value > 0 ? value.toFixed(2) : DEFAULT_CAP_USD;
}

function agentFilePath(fileName: string): string {
	return path.join(getAgentDir(), fileName);
}

// ---------------------------------------------------------------------------
// /v1/models -> Pi model configs
// ---------------------------------------------------------------------------

interface ExchangePricingRow {
	billable?: string;
	unit?: string;
	usd?: number;
}

interface ExchangeModel {
	id?: string;
	name?: string;
	modality?: string;
	kind?: string;
	context_length?: number;
	max_input_tokens?: number;
	max_tokens?: number;
	max_output_tokens?: number;
	min_input_usd_per_mtok?: number;
	min_output_usd_per_mtok?: number;
	family?: string[] | string;
	pricing?: ExchangePricingRow[];
	supported_parameters?: string[];
}

function priceRow(entry: ExchangeModel, billable: string): number | undefined {
	const row = (entry.pricing ?? []).find((candidate) => candidate.billable === billable);
	const usd = row?.usd;
	return typeof usd === "number" && Number.isFinite(usd) ? usd : undefined;
}

/** Exchange prices are USD per million tokens, matching Pi's cost units. */
function costFor(entry: ExchangeModel): ProviderModelConfig["cost"] {
	const input = priceRow(entry, "input.text") ?? entry.min_input_usd_per_mtok ?? 0;
	const output = priceRow(entry, "output.text") ?? entry.min_output_usd_per_mtok ?? 0;
	const cacheRead = priceRow(entry, "cache.read") ?? input;
	const cacheWrite = priceRow(entry, "cache.write") ?? input;
	return { input, output, cacheRead, cacheWrite };
}

function toModelConfig(entry: ExchangeModel): ProviderModelConfig | undefined {
	const id = typeof entry.id === "string" ? entry.id.trim() : "";
	if (!id) return undefined;
	// Chat only: Pi sends these to the chat endpoint.
	if (entry.kind !== undefined && entry.kind !== "chat") return undefined;
	if (entry.modality !== undefined && entry.modality !== "text") return undefined;

	const supported = entry.supported_parameters ?? [];
	const reasoning = supported.includes("reasoning.effort") || supported.includes("reasoning.budget_tokens");
	const imageInput = supported.includes("input.image");

	const contextWindow =
		entry.max_input_tokens ?? entry.context_length ?? (entry.max_tokens ? entry.max_tokens * 4 : 128_000);
	const maxTokens = entry.max_tokens ?? entry.max_output_tokens ?? 16_384;

	const config: ProviderModelConfig = {
		id,
		name: entry.name ?? id,
		input: imageInput ? ["text", "image"] : ["text"],
		cost: costFor(entry),
		reasoning,
		contextWindow: Math.max(1, Math.floor(contextWindow)),
		maxTokens: Math.max(1, Math.floor(maxTokens)),
	};

	// Pi sends `xhigh` for extended thinking; the exchange tops out at `high`.
	if (reasoning) config.thinkingLevelMap = { xhigh: "high", max: "high" };

	// Model-level headers ride on every request for this model only, so the
	// preference does not touch the other models in the catalog.
	return applyPreference(config);
}

function parseModelsPayload(payload: unknown): ProviderModelConfig[] {
	const data = (payload as { data?: unknown } | undefined)?.data;
	const entries = Array.isArray(data) ? data : Array.isArray(payload) ? payload : [];
	const models: ProviderModelConfig[] = [];
	const seen = new Set<string>();
	for (const entry of entries) {
		const model = toModelConfig(entry as ExchangeModel);
		if (!model || seen.has(model.id)) continue;
		seen.add(model.id);
		models.push(model);
	}
	return models;
}

async function fetchLiveModels(signal: AbortSignal): Promise<ProviderModelConfig[]> {
	const key = envValue(KEY_ENV) ?? envValue(KEY_ENV_FALLBACK);
	const headers: Record<string, string> = { accept: "application/json" };
	if (key) headers.authorization = `Bearer ${key}`;

	const response = await fetch(MODELS_URL, { headers, signal });
	if (!response.ok) throw new Error(`GET /v1/models failed: ${response.status}`);
	return parseModelsPayload(await response.json());
}

// ---------------------------------------------------------------------------
// Exact charge: the exchange settles the real price, our catalog rates are only
// a floor. Without this, pi logs catalogue estimates (for example $0.000243)
// while the receipt bills something else ($0.003225) — the auction can charge a
// different cache-read rate and always adds the exchange fee.
// ---------------------------------------------------------------------------

interface PendingJob {
	jobId?: string;
	capUsd?: number;
}

/** Jobs awaiting their receipt, in arrival order: one response per request. */
const pendingJobs: PendingJob[] = [];

function headerValue(headers: Record<string, string>, name: string): string | undefined {
	const wanted = name.toLowerCase();
	for (const [key, value] of Object.entries(headers ?? {})) {
		if (key.toLowerCase() === wanted) return value;
	}
	return undefined;
}

function asNumber(value: unknown): number | undefined {
	return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

interface ReceiptResponse {
	buyer_charge_usd?: number;
	fee_usd?: number;
	credits_usd?: number;
	job_id?: string;
	cap_usd?: number;
	provider_slug?: string;
	charge?: { total_usd?: number; cap_usd?: number; fee_usd?: number };
	exchange?: { charge?: { total_usd?: number; cap_usd?: number; fee_usd?: number } };
}

interface Receipt {
	chargeUsd: number;
	feeUsd?: number;
	capUsd?: number;
	jobId?: string;
	provider?: string;
}

/**
 * Resolve the provider key the way pi does for a real request. `auth.json`
 * holds the credential for this provider, so a bare env read always misses it.
 */
async function resolveExchangeKey(ctx: ExtensionContext): Promise<string | undefined> {
	try {
		const key = await ctx.modelRegistry.getApiKeyForProvider(PROVIDER_ID);
		if (key) return key;
	} catch {
		// Fall through to the environment.
	}
	return envValue(KEY_ENV) ?? envValue(KEY_ENV_FALLBACK);
}

/** Where pi found the credential, so a failure names the right thing to fix. */
function authStatusNote(ctx: ExtensionContext): string {
	try {
		const status = ctx.modelRegistry.getProviderAuthStatus(PROVIDER_ID);
		if (status?.configured) return status.source ? ` (auth source: ${status.source})` : "";
		return " (no credential configured for this provider)";
	} catch {
		return "";
	}
}

/**
 * `GET /v1/jobs/{job_id}` is the authoritative charge. The receipt can lag the
 * answer by a moment (404), so retry once before falling back to the estimate.
 */
async function fetchReceipt(jobId: string, key: string | undefined): Promise<Receipt | undefined> {
	if (!key) return undefined;

	for (let attempt = 0; attempt < 2; attempt++) {
		if (attempt > 0) {
			try {
				await new Promise((resolve) => setTimeout(resolve, RECEIPT_RETRY_DELAY_MS));
			} catch {
				return undefined;
			}
		}
		try {
			const response = await fetch(`${BASE_URL}/jobs/${encodeURIComponent(jobId)}`, {
				headers: { authorization: `Bearer ${key}`, accept: "application/json" },
				signal: AbortSignal.timeout(RECEIPT_TIMEOUT_MS),
			});
			if (response.status === 404) continue;
			if (!response.ok) return undefined;

			const body = (await response.json()) as ReceiptResponse;
			const charge = asNumber(body.buyer_charge_usd) ?? asNumber(body.charge?.total_usd) ?? asNumber(body.exchange?.charge?.total_usd);
			if (charge === undefined) return undefined;

			return {
				chargeUsd: charge,
				feeUsd: asNumber(body.fee_usd) ?? asNumber(body.charge?.fee_usd) ?? asNumber(body.exchange?.charge?.fee_usd),
				capUsd: asNumber(body.cap_usd) ?? asNumber(body.charge?.cap_usd) ?? asNumber(body.exchange?.charge?.cap_usd),
				jobId: typeof body.job_id === "string" ? body.job_id : jobId,
				provider: typeof body.provider_slug === "string" ? body.provider_slug : undefined,
			};
		} catch {
			return undefined;
		}
	}
	return undefined;
}

// ---------------------------------------------------------------------------
// Auth diagnosis: the exchange 401 text means "send a key or sign in" — it is
// identical whether Pi sent nothing or sent a bad key. Probe an authenticated
// endpoint (receipts, needs only read scope) with the key Pi resolved to say
// which side of the wire is broken.
// ---------------------------------------------------------------------------

interface AuthProbeResult {
	/** What pi itself resolved for `getProviderAuthStatus(PROVIDER_ID)`. */
	piStatus: string;
	/** Result of sending that key to the exchange. */
	restStatus: string;
	keyHint: string;
	/** Present only when repair is required. */
	recommendation?: string;
}

async function probeAuth(ctx: ExtensionContext): Promise<AuthProbeResult> {
	let piStatus = "(status unavailable)";
	try {
		const status = ctx.modelRegistry.getProviderAuthStatus(PROVIDER_ID);
		piStatus = status?.configured
			? `configured${status.source ? ` (source: ${status.source})` : ""}`
			: "no credential for this provider";
	} catch {
		// Keep the fallback string.
	}

	const key = await resolveExchangeKey(ctx);
	if (!key) {
		return {
			piStatus,
			restStatus: "not tested — pi resolved no key to send",
			keyHint: "none",
			recommendation: `Pi has no key for ${PROVIDER_ID}. Run /login, choose ${PROVIDER_NAME}, paste the key generated for this machine, then retry.`,
		};
	}

	let restStatus: string;
	try {
		const response = await fetch(`${BASE_URL}/exchange/receipts?limit=1`, {
			headers: { authorization: `Bearer ${key}`, accept: "application/json" },
			signal: AbortSignal.timeout(RECEIPT_TIMEOUT_MS),
		});
		restStatus = `HTTP ${response.status} from GET /v1/exchange/receipts`;
		if (response.status === 401) {
			return {
				piStatus,
				restStatus,
				keyHint: maskKey(key),
				recommendation:
					`The exchange rejected the key Pi resolved itself (401 invalid_api_key) — the key is wrong, revoked, or from a different workspace.\n` +
					`  1. /logout (provider ${PROVIDER_ID})  2. /login and paste the NEW key generated on this machine.`,
			};
		}
		if (response.status === 403) {
			restStatus += " — key valid, but no read scope; cost receipts stay estimated (~)";
		}
	} catch (error) {
		restStatus = `network error: ${error instanceof Error ? error.message : String(error)}`;
	}

	return { piStatus, restStatus, keyHint: maskKey(key) };
}

/** `sk-architect-9fG…ab12 (36 chars)` — compare keys across machines, never leak one. */
function maskKey(key: string): string {
	return `${key.slice(0, 16)}…${key.slice(-4)} (${key.length} chars)`;
}

function isAuthFailure(errorMessage?: string): boolean {
	if (!errorMessage) return false;
	return /(^|\D)401(\D|$)/.test(errorMessage) || /invalid_api_key|unknown or missing credential/i.test(errorMessage);
}

// ---------------------------------------------------------------------------
// Cache (offline startup, and last-known-good list after a failed refresh)
// ---------------------------------------------------------------------------

interface ModelsCache {
	fetchedAt?: number;
	models?: ProviderModelConfig[];
}

function readCache(): ProviderModelConfig[] {
	try {
		const raw = fs.readFileSync(agentFilePath(CACHE_FILE), "utf8");
		const parsed = JSON.parse(raw) as ModelsCache;
		const models = Array.isArray(parsed.models) ? parsed.models : [];
		return models
			.filter((model) => typeof model?.id === "string" && model.id.length > 0)
			.map((model) => applyPreference(model));
	} catch {
		return [];
	}
}

function writeCache(models: ProviderModelConfig[]): void {
	try {
		fs.mkdirSync(getAgentDir(), { recursive: true });
		const payload: ModelsCache = { fetchedAt: Date.now(), models };
		fs.writeFileSync(agentFilePath(CACHE_FILE), `${JSON.stringify(payload, null, 2)}\n`, "utf8");
	} catch {
		// A cache write failure must never break model loading.
	}
}

// ---------------------------------------------------------------------------
// Cost logging state
// ---------------------------------------------------------------------------

interface CostRecord {
	timestamp: number;
	model: string;
	input: number;
	output: number;
	cacheRead: number;
	cacheWrite: number;
	reasoning?: number;
	totalTokens: number;
	/** What you were actually billed; falls back to the catalog estimate. */
	cost: number;
	/** Pi's estimate from catalog rates, for comparison with `cost`. */
	estimatedCost: number;
	/** `receipt` when read from `GET /v1/jobs/{id}`, `estimate` when not. */
	source: "receipt" | "estimate";
	jobId?: string;
	capUsd?: number;
	feeUsd?: number;
	provider?: string;
	costInput: number;
	costOutput: number;
	costCacheRead: number;
	costCacheWrite: number;
	durationMs?: number;
	stopReason: string;
	providerThinkingLevel?: string;
}

function createSessionTotals() {
	return { calls: 0, tokens: 0, input: 0, output: 0, cacheRead: 0, cost: 0, estimated: 0, fromReceipt: 0 };
}

let sessionTotals = createSessionTotals();

/** One session's failure tally; a broken key otherwise looks like 15 identical 401s. */
let exchangeRequestFailures = 0;
let exchangeAuthFailures = 0;

/** True at most once per session: session_start's auth probe and the message-level 401 warn must not double up. */
let authWarnedThisSession = false;

/** Notify once if the probe found a repairable auth problem. */
async function warnAuthOnceNeeded(ctx: ExtensionContext): Promise<void> {
	if (authWarnedThisSession) return;
	try {
		const probe = await probeAuth(ctx);
		if (!probe.recommendation) return;
		authWarnedThisSession = true;
		ctx.ui.notify(
			`Exchange auth problem (401 literal: \"unknown or missing credential\"):\n  pi: ${probe.piStatus}\n  exchange: ${probe.restStatus}\n  ${probe.recommendation}`,
			"error",
		);
	} catch {
		// The request path will show the same failure on its own.
	}
}

function formatUsd(value: number): string {
	if (!Number.isFinite(value) || value === 0) return "$0";
	if (Math.abs(value) < 0.000001) return `$${value.toExponential(2)}`;
	if (Math.abs(value) < 0.01) return `$${value.toFixed(6)}`;
	if (Math.abs(value) < 1) return `$${value.toFixed(4)}`;
	return `$${value.toFixed(2)}`;
}

function formatCount(value: number): string {
	return value.toLocaleString("en-US");
}

/** Local wall-clock time: the exchange receipt shows local time too, so logs line up. */
function formatLocalTime(timestamp: number): string {
	return new Date(timestamp).toLocaleTimeString("en-GB", {
		hour12: false,
		hour: "2-digit",
		minute: "2-digit",
		second: "2-digit",
	});
}

function appendCostLog(record: CostRecord): void {
	try {
		fs.appendFileSync(agentFilePath(COST_LOG_FILE), `${JSON.stringify(record)}\n`, "utf8");
	} catch {
		// Logging is best-effort and must not affect the session.
	}
}

/** Newest-last slice of the JSONL log; unreadable lines are skipped. */
function readRecentCostLog(limit: number): CostRecord[] {
	try {
		const raw = fs.readFileSync(agentFilePath(COST_LOG_FILE), "utf8");
		const lines = raw.split("\n").filter((line) => line.trim().length > 0);
		const records: CostRecord[] = [];
		for (const line of lines.slice(-limit)) {
			try {
				const record = JSON.parse(line) as CostRecord;
				if (typeof record?.model === "string" && typeof record?.cost === "number") records.push(record);
			} catch {
				// Skip a partially written line.
			}
		}
		return records.slice(-limit);
	} catch {
		return [];
	}
}

/** Keys whose string value is a provider handle. Dry-run responses are not schema-stable. */
const HANDLE_KEYS = new Set(["provider", "provider_slug", "handle", "slug", "supplier"]);

function collectHandles(value: unknown, out: string[] = []): string[] {
	if (Array.isArray(value)) {
		for (const entry of value) collectHandles(entry, out);
		return out;
	}
	if (value && typeof value === "object") {
		for (const [key, entry] of Object.entries(value as Record<string, unknown>)) {
			if (HANDLE_KEYS.has(key) && typeof entry === "string" && entry.length > 0) out.push(entry);
			else collectHandles(entry, out);
		}
	}
	return out;
}

interface DryRunResult {
	status: number;
	handles: string[];
	raw: string;
}

/** `POST /v1/exchange/dry-run` — award order, no charge, no hold. */
async function dryRun(model: string, prefer: string[] | undefined, key: string | undefined): Promise<DryRunResult> {
	if (!key) throw new Error(`no API key resolved for ${PROVIDER_ID}`);

	const body: Record<string, unknown> = { model, cap_usd: Number.parseFloat(capHeaderValue()) };
	if (prefer && prefer.length > 0) {
		body.exchange = { candidates: { providers: { prefer } } };
	}

	const response = await fetch(`${BASE_URL}/exchange/dry-run`, {
		method: "POST",
		headers: { authorization: `Bearer ${key}`, "content-type": "application/json", accept: "application/json" },
		body: JSON.stringify(body),
		signal: AbortSignal.timeout(10_000),
	});
	const raw = await response.text();
	if (!response.ok) return { status: response.status, handles: [], raw };

	let parsed: unknown;
	try {
		parsed = JSON.parse(raw);
	} catch {
		return { status: response.status, handles: [], raw };
	}
	return { status: response.status, handles: collectHandles(parsed), raw };
}

// ---------------------------------------------------------------------------
// Extension
// ---------------------------------------------------------------------------

export default function (pi: ExtensionAPI) {
	pi.registerProvider(PROVIDER_ID, {
		name: PROVIDER_NAME,
		baseUrl: BASE_URL,
		api: "openai-completions",
		apiKey: apiKeySpec(),
		headers: { "x-architect-cap-usd": capHeaderValue() },
		models: FALLBACK_MODELS,
		refreshModels: async (context) => {
			reloadPrefer();
			const cached = readCache();
			if (!context.allowNetwork) {
				return cached.length > 0 ? cached : FALLBACK_MODELS.map((model) => applyPreference(model));
			}
			try {
				const models = await fetchLiveModels(context.signal);
				if (models.length > 0) {
					writeCache(models);
					return models;
				}
			} catch {
				// Fall through to the cached list.
			}
			return cached.length > 0 ? cached : FALLBACK_MODELS.map((model) => applyPreference(model));
		},
	});

	pi.on("session_start", async (_event, ctx) => {
		sessionTotals = createSessionTotals();
		exchangeRequestFailures = 0;
		exchangeAuthFailures = 0;
		authWarnedThisSession = false;
		pendingJobs.length = 0;
		pi.appendEntry(COST_ENTRY_TYPE, { kind: "session_reset", timestamp: Date.now() });
		// The model runtime is built before extensions register providers, so the
		// startup refresh cannot see this provider. Refresh it once here.
		try {
			await ctx.modelRegistry.refresh({ allowNetwork: true, providers: [PROVIDER_ID] });
		} catch {
			// Keep the cached or fallback catalog on failure.
		}
		// Surface a broken key once at startup instead of one 401 per request.
		void warnAuthOnceNeeded(ctx);
	});

	// Session ends (interactive exit or /reload): give a repeated-auth summary so a
	// broken key is obvious before the prompt returns.
	pi.on("session_shutdown", (_event, ctx) => {
		if (exchangeAuthFailures > 0) {
			ctx.ui.notify(
				`Exchange: ${exchangeAuthFailures} of ${exchangeRequestFailures} requests failed authenticating (401). Run /exchange-auth to see which side failed.`,
				"error",
			);
		}
	});

	// The request headers pi assembles come from the provider's *registered*
	// config, whose `models` list is the static fallback — so a header attached to
	// a refreshed catalog model (like mimo-v2.6-flash) never reaches the wire.
	// This event mutates the actual outgoing headers instead, and `ctx.model`
	// keeps it per-model.
	pi.on("before_provider_headers", (event, ctx) => {
		const model = ctx.model;
		if (!model || model.provider !== PROVIDER_ID) return;
		writePreferenceHeaders(model.id, event.headers, false);
	});

	// Leftover jobs from a turn that never produced a message_end (abort, error)
	// would otherwise shift every later job id onto the wrong call.
	pi.on("turn_start", () => {
		pendingJobs.length = 0;
	});

	// Arrives before the first token, so the job id is known when the message ends.
	pi.on("after_provider_response", (event, ctx) => {
		if (ctx.model?.provider !== PROVIDER_ID) return;
		pendingJobs.push({
			jobId: headerValue(event.headers, "x-architect-job-id"),
			capUsd: asNumber(Number.parseFloat(headerValue(event.headers, "x-architect-cap-usd") ?? "")),
		});
		// Keep the queue bounded if a response never produces a message_end.
		while (pendingJobs.length > 8) pendingJobs.shift();
	});

	pi.on("message_end", async (event, ctx) => {
		const message = event.message;
		if (message.role !== "assistant") return;
		if (message.provider !== PROVIDER_ID) return;

		const job = pendingJobs.shift();
		const usage = message.usage;
		const cost = usage.cost;

		// A failed request (auth error, network error) reports no usage; it is not a billable call.
		if (usage.totalTokens === 0 && cost.total === 0) {
			if (message.stopReason === "error" && message.errorMessage) {
				exchangeRequestFailures += 1;
				const authFailure = isAuthFailure(message.errorMessage);
				if (authFailure) exchangeAuthFailures += 1;
				if (authFailure && !authWarnedThisSession) {
					// Distinguish "pi sent nothing" from "send a key that the exchange
					// rejects": the exchange 401 text is identical for both cases.
					authWarnedThisSession = true;
					const probe = await probeAuth(ctx);
					ctx.ui.notify(
						`Exchange request failed: ${message.errorMessage}\n  pi: ${probe.piStatus}\n  exchange: ${probe.restStatus}` +
						(probe.recommendation ? `\n  ${probe.recommendation}` : ""),
						"error",
					);
				} else if (authFailure) {
					ctx.ui.notify(`Exchange auth failed again (${exchangeAuthFailures} calls this session) — run /exchange-auth`, "error");
				} else {
					ctx.ui.notify(`Exchange request failed: ${message.errorMessage}`, "error");
				}
				return;
			}
			return;
		}

		// The exchange settles a real price; the catalog estimate ignores the fee and
		// the winning offer's cache-read rate, so it can be off by an order of magnitude.
		const receipt = job?.jobId ? await fetchReceipt(job.jobId, await resolveExchangeKey(ctx)) : undefined;
		const estimated = cost.total;
		const billed = receipt?.chargeUsd ?? estimated;
		const source: CostRecord["source"] = receipt ? "receipt" : "estimate";

		const record: CostRecord = {
			timestamp: message.timestamp ?? Date.now(),
			model: message.model,
			input: usage.input,
			output: usage.output,
			cacheRead: usage.cacheRead,
			cacheWrite: usage.cacheWrite,
			reasoning: usage.reasoning,
			totalTokens: usage.totalTokens,
			cost: billed,
			estimatedCost: estimated,
			source,
			jobId: receipt?.jobId ?? job?.jobId,
			capUsd: receipt?.capUsd ?? job?.capUsd,
			feeUsd: receipt?.feeUsd,
			provider: receipt?.provider,
			costInput: cost.input,
			costOutput: cost.output,
			costCacheRead: cost.cacheRead,
			costCacheWrite: cost.cacheWrite,
			durationMs: message.durationMs,
			stopReason: message.stopReason,
			providerThinkingLevel: message.providerThinkingLevel,
		};

		sessionTotals.calls += 1;
		sessionTotals.tokens += usage.totalTokens;
		sessionTotals.input += usage.input + usage.cacheRead + usage.cacheWrite;
		sessionTotals.output += usage.output;
		sessionTotals.cacheRead += usage.cacheRead;
		sessionTotals.cost += billed;
		sessionTotals.estimated += estimated;
		if (source === "receipt") sessionTotals.fromReceipt += 1;

		appendCostLog(record);
		pi.appendEntry(COST_ENTRY_TYPE, {
			kind: "call",
			...record,
			sessionCost: sessionTotals.cost,
			sessionEstimated: sessionTotals.estimated,
		});

		ctx.ui.setStatus(
			STATUS_KEY,
			`exchange ${formatUsd(billed)} · session ${formatUsd(sessionTotals.cost)} (${sessionTotals.calls})`,
		);
	});

	pi.registerEntryRenderer<{ kind?: string }>(COST_ENTRY_TYPE, (entry, options, theme) => {
		const data = entry.data;
		if (!data) return undefined;
		if (data.kind === "session_reset") {
			return options.expanded ? new Text(theme.fg("dim", "[exchange] cost session reset"), 0, 0) : undefined;
		}
		if (data.kind !== "call") return undefined;

		const call = data as CostRecord & { sessionCost?: number; sessionEstimated?: number };
		const tokens = `in ${formatCount(call.input + call.cacheRead + call.cacheWrite)} / out ${formatCount(call.output)}`;
		const cached = call.cacheRead > 0 ? ` (cache ${formatCount(call.cacheRead)})` : "";
		const duration = typeof call.durationMs === "number" ? ` · ${(call.durationMs / 1000).toFixed(1)}s` : "";
		const session = typeof call.sessionCost === "number" ? ` · session ${formatUsd(call.sessionCost)}` : "";

		// Only the receipt is authoritative; an estimate is drawn with `~` so the two
		// are never confused when they disagree.
		const fromReceipt = call.source === "receipt";
		const estimate = typeof call.estimatedCost === "number" ? call.estimatedCost : call.cost;
		const price = fromReceipt ? formatUsd(call.cost) : `~${formatUsd(call.cost)}`;
		const vsEstimate =
			fromReceipt && Math.abs(estimate - call.cost) > 1e-9
				? theme.fg("warning", ` · est ${formatUsd(estimate)}`)
				: "";

		const box = new Text(
			`${theme.fg("accent", "[exchange]")} ${theme.fg("text", call.model)} ${theme.fg("success", price)}${vsEstimate} · ${tokens}${cached}${duration}${theme.fg("dim", session)}`,
			0,
			0,
		);
		if (!options.expanded) return box;

		const detail: string[] = [];
		if (fromReceipt) {
			detail.push(`  billed ${formatUsd(call.cost)} from receipt${call.feeUsd !== undefined ? ` (fee ${formatUsd(call.feeUsd)})` : ""}${call.capUsd !== undefined ? ` · cap ${formatUsd(call.capUsd)}` : ""}`);
			detail.push(`  catalog estimate ${formatUsd(estimate)} — ignores the fee and the winning offer's rates`);
			if (call.provider) detail.push(`  served by ${call.provider}`);
			if (call.jobId) detail.push(`  job ${call.jobId}`);
		} else {
			detail.push(`  no receipt yet — cost is a catalog estimate (\u007e10x low on cache reads)`);
		}
		detail.push(
			`  estimate breakdown: input ${formatCount(call.input)} -> ${formatUsd(call.costInput)} · output ${formatCount(call.output)} -> ${formatUsd(call.costOutput)} · cache read ${formatCount(call.cacheRead)} -> ${formatUsd(call.costCacheRead)}`,
		);
		detail.push(
			`  reasoning ${formatCount(call.reasoning ?? 0)} · stop ${call.stopReason}${call.providerThinkingLevel ? ` · effort ${call.providerThinkingLevel}` : ""}`,
		);
		return new Text(`${box.text}\n${theme.fg("dim", detail.join("\n"))}`, 0, 0);
	});

	pi.registerCommand("exchange-models", {
		description: "Refresh Inference AI Exchange model list from /v1/models",
		handler: async (_args, ctx) => {
			try {
				const result = await ctx.modelRegistry.refresh({
					force: true,
					allowNetwork: true,
					providers: [PROVIDER_ID],
				});
				const models = ctx.modelRegistry.getModelsOfType("chat", PROVIDER_ID);
				const errors = [...(result.errors ?? new Map()).entries()]
					.map(([provider, error]) => `${provider}: ${error instanceof Error ? error.message : String(error)}`)
					.join("; ");
				ctx.ui.notify(
					`Exchange catalog: ${models.length} chat model${models.length === 1 ? "" : "s"} available${errors ? `\n  refresh error: ${errors}` : ""}`,
					errors ? "warning" : "info",
				);
			} catch (error) {
				const message = error instanceof Error ? error.message : String(error);
				ctx.ui.notify(`Exchange catalog refresh failed: ${message}`, "error");
			}
		},
	});

	pi.registerCommand("exchange-auth", {
		description: "Diagnose a 401: compare the key Pi resolves with what the exchange accepts",
		handler: async (_args, ctx) => {
			ctx.ui.notify("Checking pi's credential, then the exchange…", "info");
			try {
				const probe = await probeAuth(ctx);
				const lines = [
					`Exchange key probe:`,
					`  pi resolves: ${probe.piStatus}`,
					`  key: ${probe.keyHint}`,
					`  exchange says: ${probe.restStatus}`,
				];
				if (probe.recommendation) {
					lines.push(`  ${probe.recommendation}`);
				} else {
					lines.push("  The key works — if requests still 401, the credential pi sends on requests differs from the one tested; run /login to re-record it.");
				}
				ctx.ui.notify(lines.join("\n"), probe.recommendation ? "warning" : "info");
			} catch (error) {
				const message = error instanceof Error ? error.message : String(error);
				ctx.ui.notify(`Exchange key probe failed: ${message}`, "error");
			}
		},
	});

	pi.registerCommand("exchange-prefer", {
		description: "Show per-model provider preference: user file, bundled defaults, env",
		handler: async (args, ctx) => {
			const state = reloadPrefer();
			const model = args.trim() || ctx.model?.id || "";
			const lines: string[] = ["Preference sources, strongest first:"];
			lines.push(`  1. user file: ${state.userFile}${fs.existsSync(state.userFile) ? "" : " (not present)"}`);
			lines.push(`  2. environment: ${envLayer ? envLayer.name : "(no preference env vars set)"}`);
			lines.push(`  3. bundled: ${state.bundledFile ?? "(not found — shipped defaults unavailable)"}`);
			lines.push(`     (bundled defaults ship with the package; they reach every machine via \`pi update --extensions\`)`);

			for (const stage of state.stages) {
				lines.push(`  ${stage.name}:`);
				for (const [key, value] of stage.byId) {
					const parts = entryParts(value);
					const kind = parts.optedOut ? "(pinned off)" : JSON.stringify(parts.prefer ?? []);
					lines.push(`    ${key} -> ${kind}${parts.rate !== undefined ? ` · cacheHitRate ${parts.rate}` : ""}`);
				}
				if (stage.declaredDefault) lines.push(`    default -> ${JSON.stringify(stage.defaultPrefer ?? null)}`);
				if (stage.declaredRate) lines.push(`    cacheHitRate -> ${stage.defaultCacheHitRate}`);
			}

			if (state.stages.length <= 1 && state.stages[0]?.name.startsWith("environment")) {
				lines.push("  create the user file to pin per model, e.g.");
				lines.push(`  ${JSON.stringify({ cacheHitRate: 0.98, models: { "mimo-v2.6-flash": ["boundless", "marscompute"] } })}`);
			}
			if (model) {
				const resolved = resolvePreference(model);
				lines.push(
					`Effective for ${model}: ${resolved.providers.length > 0 ? JSON.stringify(resolved.providers) : "(no preference)"}` +
						`${resolved.cacheHitRate !== undefined ? ` · cacheHitRate ${resolved.cacheHitRate}` : ""}` +
						`${resolved.matchedBy ? ` [matched ${resolved.matchedBy}]` : ""}`,
				);
			}

			const all = ctx.modelRegistry.getModelsOfType("chat", PROVIDER_ID);
			const pinned = all.filter((entry) => resolvePreference(entry.id).providers.length > 0);
			lines.push(`Pinned: ${pinned.length} of ${all.length} catalog models`);
			const sample = pinned.slice(0, 8).map((entry) => entry.id);
			if (sample.length > 0) lines.push(`  ${sample.join(", ")}${pinned.length > sample.length ? ", …" : ""}`);

			ctx.ui.notify(lines.join("\n"), "info");
		},
	});

	pi.registerCommand("exchange-providers", {
		description: "Dry-run a model: show provider handles and your preference order (no charge)",
		handler: async (args, ctx) => {
			const model = args.trim() || ctx.model?.id || "mimo-v2.6-flash";
			const prefer = resolvePreference(model).providers;
			const key = await resolveExchangeKey(ctx);
			if (!key) {
				ctx.ui.notify(
					`No API key for ${PROVIDER_ID}${authStatusNote(ctx)}.\n  Fix one of: run /login, set \"apiKey\" on this provider in models.json, or export ${KEY_ENV}.`,
					"error",
				);
				return;
			}
			try {
				const open = await dryRun(model, undefined, key);
				if (open.status !== 200) {
					ctx.ui.notify(`Dry run failed (${open.status}): ${open.raw.slice(0, 400)}`, "error");
					return;
				}

				const lines: string[] = [`Dry run for ${model} (nothing bought, nothing held):`];
				if (open.handles.length > 0) {
					lines.push(`  providers in award order: ${[...new Set(open.handles)].join(" ")}`);
				}

				const pinned = await dryRun(model, prefer, key);
				if (pinned.status !== 200) {
					lines.push(`  preference ${JSON.stringify(prefer)} was refused (${pinned.status}): ${pinned.raw.slice(0, 300)}`);
				} else if (pinned.handles.length > 0) {
					lines.push(`  with prefer ${JSON.stringify(prefer)}: ${[...new Set(pinned.handles)].join(" ")}`);
				}
				lines.push(`  prefer setting: ${JSON.stringify(prefer)} (${PREFER_PROVIDERS_ENV})`);
				if (open.handles.length === 0 && pinned.handles.length === 0) {
					lines.push("  no handles parsed from the response; see raw output below");
					lines.push(open.raw.slice(0, 600));
				}
				ctx.ui.notify(lines.join("\n"), "info");
			} catch (error) {
				const message = error instanceof Error ? error.message : String(error);
				ctx.ui.notify(`Dry run failed: ${message}`, "error");
			}
		},
	});

	pi.registerCommand("exchange-cost", {
		description: "Show Inference AI Exchange session cost and recent calls",
		handler: async (args, ctx) => {
			const requested = Number.parseInt(args.trim(), 10);
			const limit = Number.isFinite(requested) && requested > 0 ? Math.min(requested, 100) : 10;
			const hitRate = ctx.model ? resolvePreference(ctx.model.id).cacheHitRate : undefined;

			const summary = [
				`Exchange session: ${sessionTotals.calls} call${sessionTotals.calls === 1 ? "" : "s"} · ${formatUsd(sessionTotals.cost)} billed`,
				`  from receipts ${sessionTotals.fromReceipt}/${sessionTotals.calls}${sessionTotals.fromReceipt < sessionTotals.calls ? ` (catalog estimate ${formatUsd(sessionTotals.estimated)})` : ""}`,
				`  tokens in ${formatCount(sessionTotals.input)} / out ${formatCount(sessionTotals.output)} · cache reads ${formatCount(sessionTotals.cacheRead)}`,
				`  failed requests ${exchangeRequestFailures}${exchangeAuthFailures > 0 ? ` — ${exchangeAuthFailures} were auth (401), run /exchange-auth` : exchangeRequestFailures > 0 ? " (not auth)" : ""}`,
				`  log: ${agentFilePath(COST_LOG_FILE)}`,
				`  cap header x-architect-cap-usd: ${capHeaderValue()}`,
				`  cache hit rate${ctx.model ? ` for ${ctx.model.id}` : ""}: ${hitRate ?? "unset"} · ${currentPrefer().stages.length} layered source(s), see /exchange-prefer`,
				`  key: ${(await resolveExchangeKey(ctx)) ? `resolved${authStatusNote(ctx)}` : `NOT SET — /login, models.json apiKey, or ${KEY_ENV}`}`,
			];
			if (sessionTotals.calls === 0) {
				summary.push("  no exchange calls yet in this session");
			} else {
				summary.push(`  average ${formatUsd(sessionTotals.cost / sessionTotals.calls)} per call`);
			}

			const recent = readRecentCostLog(limit);
			if (recent.length > 0) {
				summary.push(`  last ${recent.length} call${recent.length === 1 ? "" : "s"}:`);
				for (const call of recent) {
					const mark = call.source === "receipt" ? "" : "~";
					const served = call.provider ? ` via ${call.provider}` : "";
					summary.push(
						`    ${formatLocalTime(call.timestamp)} ${call.model} ${mark}${formatUsd(call.cost)}${served} · in ${formatCount(call.input + call.cacheRead)} / out ${formatCount(call.output)}`,
					);
				}
			}

			ctx.ui.notify(summary.join("\n"), "info");
		},
	});
}
