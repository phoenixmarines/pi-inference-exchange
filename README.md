# pi-inference-exchange

Inference AI Exchange ([liquidinference.ai](https://liquidinference.ai), `router.inference.ai.exchange`) as a first-class provider for the [Pi coding agent](https://pi.dev):

- **Live model discovery** — the catalog comes from `GET /v1/models` at request time, so `/model` shows all current models with their real prices, context windows and capabilities without editing `models.json`. The last good list is cached on disk for offline startup.
- **Per-call cost logging** — every call appends a session entry and a JSONL line with tokens, duration and **the settled charge read from the receipt** (`GET /v1/jobs/{id}`), not a catalog estimate. The exchange is an auction, so catalog floor prices can miss a job by 10×+ when the winner prices cache reads differently or the fee changes the final number.
- **Per-model provider preferences** — pin an ordering per model (or model pattern) through the `x-architect-rules` header, unlisted providers still serve as fallback, and `x-architect-cache-hit-rate` keeps a cheap-cache-read offer from losing on price.

## Install

```bash
pi install git:github.com/phoenixmarines/pi-inference-exchange
```

Or with npm once published:

```bash
pi install npm:pi-inference-exchange
```

Then start Pi and make sure a credential exists for the `inference-ai-exchange` provider:

```bash
/login            # store an Arc/inference.ai.exchange key for this provider
# or:
export ARCHITECT_API_KEY=sk-architect-...
```

Your key lives wherever Pi keeps provider credentials already — `auth.json`, `models.json` `apiKey`, or the `ARCHITECT_API_KEY` / `LIQUID_API_KEY` environment variables — resolved in that same order. The extension never configures a key itself.

## What you get

| | |
|---|---|
| Provider | `inference-ai-exchange` → `https://router.inference.ai.exchange/v1`, OpenAI chat completions |
| `/model` | every model on the exchange (700+), priced, cached to `~/.pi/agent/inference-ai-exchange-models.json` |
| Cache line | inline `[exchange] model $0.003225 · est $0.0001 · in 2,583 / out 637 (cache 143,360) · 19.0s · session $0.003225` — expand it for the receipt breakdown |
| JSONL | `~/.pi/agent/inference-ai-exchange-costs.jsonl`, one object per billable call |
| Footer | `exchange $0.0006 · session $0.0054 (12)` |
| `/exchange-cost [N]` | session totals + last N calls from the log, plus failed-request counts |
| `/exchange-models` | force a catalog refresh from `/v1/models` |
| `/exchange-prefer [model]` | show effective provider preference per model and which layer it came from |
| `/exchange-providers [model]` | `POST /v1/exchange/dry-run` — award order with and without your preference, buys nothing |
| `/exchange-auth` | diagnose 401s: what Pi resolved vs what the exchange accepts (masked key fingerprint, never a full key) |

A failed request (auth error, network error) reports visibly but is never logged as a billable `$0` call. A call without a receipt short enough to settle is logged with an estimated price prefixed `~` so it can never be mistaken for a settled charge.

## Per-model provider preferences

Preference lives in `~/.pi/agent/inference-exchange-prefer.json`, reloaded on file change (no restart, no reload), and applies to request headers through `before_provider_headers` — so the catalog `models.json` does not need the setting.

```json
{
  "cacheHitRate": 0.98,
  "default": null,
  "models": {
    "mimo-v2.6-flash": ["boundless", "marscompute"],
    "glm-*": ["marscompute"],
    "claude-*": { "prefer": ["marscompute"], "cacheHitRate": 1.0 },
    "kimi-*": []
  }
}
```

- A string array is shorthand for `{ "prefer": [...] }`.
- Keys match exactly, or as `*` patterns like the exchange does (`glm-*`).
- Most specific match wins: exact beats pattern; between patterns, the longest literal span wins.
- A match is an **ordering, not a limit** — the exchange tries those providers in the order given, then falls back to the rest of the market, so a paused or stale handle can never produce `503 no_eligible_offer`.
- `[]` pins nothing for that model and deliberately inherits no cache rate — listing a model to leave it alone really leaves it alone.
- `null` (or omitting `default`) means no preference for unmatched models.
- `cacheHitRate`, at top level or on an entry (0–1): ranking ignores the prompt cache by default, so without it an offer with cheap cache reads loses to a cheap *uncached* input rate even when your traffic is almost entirely cached. Set it close to your observed hit rate. `""` disables the header.

Preferences are applied through `before_provider_headers` on the real outgoing request headers — the catalog itself stays preference-free — and sent as `x-architect-rules` (JSON, lowest-priority layer against the body) and `x-architect-cache-hit-rate`. Header-only rules cannot set `candidates.models.allow` or `rank.strategy`, which is the limit of the API for a client that cannot rewrite messages.

Via environment when you do not want a file:

| Variable | Default | Meaning |
|---|---|---|
| `ARCHITECT_PREFER_PROVIDERS` | `boundless,marscompute` | Comma list applied to `ARCHITECT_PREFER_MODELS` |
| `ARCHITECT_PREFER_MODELS` | `mimo-v2.6-flash` | Models the env preference applies to |
| `ARCHITECT_CACHE_HIT_RATE` | `0.98` | Cache hit rate assumed for ranking (0–1) |
| `ARCHITECT_CAP_USD` | `1.00` | `x-architect-cap-usd` cap (USD) locked before the first token |

### Sources, strongest first

Three layers decide every preference, strongest first. The first layer that *matches* a model decides it completely — pin and rate together — and only silence falls through to the next:

| # | Layer | Location | Purpose |
|---|---|---|---|
| 1 | user file | `~/.pi/agent/inference-exchange-prefer.json` | personal overrides; edit any time (mtime reload, no restart) |
| 2 | environment | `ARCHITECT_PREFER_*`, `ARCHITECT_CACHE_HIT_RATE` | one-off / CI overrides |
| 3 | bundled | `inference-exchange-prefer.json` **in this package** | defaults that reach every machine through `pi update --extensions` |

Inside a layer: a matched entry carries its own `cacheHitRate` (falling back to *that same layer's* top-level rate — rates never cross layers); `[]` opts the model out and ends the search; a layer's `default` applies when **no** layer matched, and `default: null` ends that search as an explicit "none".

Concretely: this package ships a bundled file pinning `mimo-v2.6-flash → ["boundless", "marscompute"]` at `0.98`. Put pins every machine should inherit in `inference-exchange-prefer.json` at the package root (one committed change, then `pi update --extensions` everywhere); keep the agent-dir file for per-machine differences.

See what each layer contributes to the current model:

```
/exchange-prefer mimo-v2.6-flash
# 1. user file:    ~/.pi/agent/inference-exchange-prefer.json (not present)
# 2. environment:  (no preference env vars set)
# 3. bundled:      …/pi-inference-exchange/inference-exchange-prefer.json
# Effective for mimo-v2.6-flash: ["boundless","marscompute"] · cacheHitRate 0.98
#   [matched mimo-v2.6-flash (…/pi-inference-exchange/inference-exchange-prefer.json (bundled with the package))]
```

Verify an ordering without buying anything (`dry-run` never holds funds):

```
/exchange-prefer mimo-v2.6-flash
/exchange-providers mimo-v2.6-flash
```

### Router models

`architect.auto` and friends reject `prefer` with `400 preferred_providers_with_auto` — a router ranks by score. Keep pinned models as **named models** (`mimo-v2.6-flash`), not router names, or drop routers from the preference set.

## Auth and the 401

The exchange's 401 text — `unknown or missing credential: send an API key, or sign in` — comes back for a missing key, a wrong key, a key from another workspace, AND a revoked key. It is ambiguous by design (a wrong key and no key look identical), so the extension disambiguates it:

- **Once per session** (first 401, and again after any later repair attempt) it resolves the key *Pi itself* would send to this provider and checks it against `GET /v1/exchange/receipts` (needs only `read` scope), then says which side is broken:
  - `pi resolves: no credential` → `/login` for `inference-ai-exchange` was never done on this machine — `/login`, choose the provider, paste the key generated for this machine.
  - `pi resolves: configured … / exchange says: HTTP 401` → the stored key is being rejected: it is wrong, revoked, truncated, or minted in a different workspace. `/logout` then `/login` and paste the key freshly generated for *this* workspace.
  - `HTTP 200` → the key is valid; the failure is elsewhere (proxy, header injection).
- **`/exchange-auth`** runs the same probe on demand and prints a masked fingerprint (`sk-architect-9fG…ab12 (36 chars)`), so two machines' keys can be told apart without ever exposing one.
- **On session exit**, if calls failed authenticating: `Exchange: N of M requests failed authenticating (401). Run /exchange-auth …` so a broken key is obvious before the prompt returns.
- `/exchange-cost` counts failures (`failed requests X — N were auth (401)`); failed requests never enter the cost log as billable calls.

The model catalog fetch needs no key (it returns 200 unauthenticated), so listings work on a fresh machine even while chat 401s — the probe above is what tells you the key side is the problem rather than the model side.

## The cost log

Receipts are fetched from `GET /v1/jobs/{job_id}` after each response (key comes from Pi's normal resolution, so no extra setup; a receipt that 404s for a moment retries once). Failed jobs or jobs without a receipt still produce exact sourcing where possible and otherwise fall back to the estimate visibly marked with `~`.

The cost line in the transcript and the `session` figure in the footer are the settled charge when a receipt arrives, and the model's catalog estimate otherwise. Use `/exchange-cost` to see how many calls in the current session were receipt-sourced (`from receipts N/M`).

## Extra env

| Variable | Meaning |
|---|---|
| `ARCHITECT_API_KEY` / `LIQUID_API_KEY` | Bearer key when the credential is not stored for this provider in Pi's `auth.json` / `models.json` |

The models catalog is fetched without a key (the public book) and with one if configured, which also includes your presets.

## License

MIT
