# Store Morning Brief

A **multi-agent** assistant that writes a sports store manager's morning brief (the 3 to 5 things to do before opening), plus the machinery to prove it works and keep it cheap:
**LLM benchmarking**, **LLM-as-judge**, **caching** and **cost-aware model routing**.

It talks to **any OpenAI-compatible endpoint**: you pass a base URL and an API key, nothing else changes (OpenAI, Azure OpenAI, Mistral, OpenRouter, vLLM, LiteLLM, LM Studio, Ollama, Gemini's OpenAI endpoint...). With no endpoint configured, it runs fully offline on simulated models.

```
                         +-> SALES ANALYST  (tools) --+
   store, brief date ----+-> INVENTORY      (tools) --+--> findings --> INVESTIGATOR x N  (tools, parallel)
   (code: store info,    +-> STAFFING       (tools) --+                        |
    weather, events)     +-> LOCAL CONTEXT  (bucketed input, no tools)         v
                                                     BRIEF WRITER --> CRITIC --(reject)--> WRITER revises
```

| Piece | What it does | Where |
|---|---|---|
| 7 agents | Specialists call tools in a JSON loop; the investigator digs into one finding; writer and critic do a reflection round | `storebrief/agents/` |
| 9 tools | Read-only retail tools (sales vs forecast, stock, neighbour stock, promos, staffing, weather, events), also served over **MCP** | `storebrief/tools/` |
| Synthetic data | 12 stores, 40 SKUs, 91 days, with **386 ground-truth issues** | `storebrief/data/generate.py` |
| LLM access | **Any OpenAI-compatible URL + key** (main path), plus native Ollama / Gemini adapters and an offline simulator. Plain HTTP, no SDKs | `storebrief/llm/providers.py` |
| Caching | Exact LLM cache, tool cache, prefix-cache-friendly prompts | `storebrief/cache/`, `llm/client.py` |
| Cost control | Tiered routing, cascade (escalate on failure), per-brief budget guard, token-lean tools | `llm/client.py`, `agents/` |
| Benchmark | Config matrix x store-days, paired statistics, Pareto front, HTML report | `storebrief/eval/` |
| LLM-as-judge | Rubric (5 anchored dimensions) + pairwise with order swap, calibrated against ground truth and human labels | `storebrief/eval/judge.py` |

---

## Quick start (Windows PowerShell)

```powershell
cd "C:\Users\hamza\Documents\CODE\claude_code\projects\agentic\store morning brief"
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev,mcp,web]"

storebrief gen-data                                    # data\retail.db
storebrief brief --store S03 --date 2026-11-25 --trace # one brief, every agent step and tool call
storebrief bench                                       # full matrix -> runs\<timestamp>\report.html
storebrief serve                                       # web app, see "Web app" below
pytest                                                 # 44 tests
```

(macOS/Linux: `python -m venv .venv && source .venv/bin/activate`, same commands.)

## Web app (Angular front end in `web/`, FastAPI back end)

Two kinds of users:

| Role | Sees | Can do |
|---|---|---|
| **admin** | every store, the agents' trace and cost, the benchmark, the usage, the activity log | for any store and day: generate the brief with the agents, edit it (headline, actions, order), publish or unpublish it; choose the models |
| **manager** | their own store only | read the published brief and the store's numbers (sales against forecast, low stock, promotions, staffing, weather, events) |

The rules are enforced by the API, not only hidden in the screens: a manager asking for another store, a draft, or an admin endpoint gets a 403 or 404.

```powershell
storebrief add-user alice --role admin                 # asks for a password (8 characters or more)
storebrief add-user bob --role manager --store S03

cd web; npm install; npm run build; cd ..              # once, and after front-end changes
storebrief serve                                       # http://127.0.0.1:8000 (API + the built front end)
```

To work on the front end, run `storebrief serve` in one terminal and `npm start` in `web/` in another, then open http://localhost:4200 (it proxies `/api` to port 8000).

The admin also has three pages about the system itself:

| Page | What it shows | What it changes |
|---|---|---|
| **Usage** | Every model call made for the app, for a period: cost, briefs generated, calls, tokens in and out, cache hits, in total and per store, model, agent, user and day | nothing |
| **Models** | The model behind the small and the large tier, with prices; the tier of each agent; the limits of a brief | the model of each tier (one from `config/models.yaml`, or another model of the same provider with its prices), the default routing, a `custom` routing (the tier of each agent), the budget per brief, the critic, the cache. "Test the models" makes one small call per tier |
| **Activity** | Who did what: sign-ins and failed sign-ins, refusals (403), briefs read by a store, briefs generated (with models, tokens, cost, duration), saved, published, unpublished, changes to the models | deletes the events older than a day you pick |

How it is recorded:

- **Activity log** (`storebrief/logger.py`, table `activity`). One row per action, with a status: `Ongoing` when it starts, then `Success` or `Failed` with the error message. So a generation that is still running, or that died with the server, is visible. Values whose key looks like a credential are masked before they are stored. Each event is also printed by `storebrief serve`.
- **Usage ledger** (table `llm_calls`). One row per LLM call: user, store, day, agent, model, tokens, cost, cache status, latency. It is written even when the generation fails, because a failed run still costs money. Deleting old activity does not touch it.
- **Model settings** (table `settings`) apply to the web app only. The command line and the benchmark keep reading `config/models.yaml` and `.env`, and their runs are not in the usage ledger.

Five failed sign-ins for one user name within five minutes block that name until five minutes have passed since the last failure. A brief that is already being generated cannot be started a second time (409). A save is refused (409) when someone else changed the brief after you opened it: you then choose between their version and yours.

Users, sessions, briefs, activity, usage and settings live in `data/app.db`. Passwords are stored as scrypt hashes, sessions as an HttpOnly cookie valid for 12 hours. The server listens on localhost only and has no TLS: put it behind a reverse proxy with HTTPS before exposing it. The API is documented at `/api/docs`.

## Connect your LLM endpoint (OpenAI-compatible: URL + key)

Option 1, a `.env` file (recommended: keys stay out of your shell history):
```powershell
copy .env.example .env      # then edit LLM_BASE_URL, LLM_API_KEY, LLM_SMALL_MODEL, ...
storebrief check            # one tiny JSON call per tier: reachable? key valid? JSON ok? cost per call?
storebrief brief --trace
storebrief bench --limit 12 # start small, then the full matrix
```

Option 2, flags (they override `.env`):
```powershell
storebrief check --base-url https://your-endpoint/v1 --api-key $env:MY_KEY `
                 --small-model <cheap-model> --large-model <strong-model> --judge-model <strong-model>
storebrief bench --base-url https://your-endpoint/v1 --api-key $env:MY_KEY --small-model <cheap-model> `
                 --large-model <strong-model> --price-small 0.15/0.60/0.015 --price-large 1.25/10/0.125
```

| Setting | Env var | Flag | Notes |
|---|---|---|---|
| Base URL | `LLM_BASE_URL` | `--base-url` | ends with `/v1` for most servers |
| API key | `LLM_API_KEY` | `--api-key` | optional for local servers, never printed or written to reports |
| Models | `LLM_SMALL_MODEL`, `LLM_LARGE_MODEL`, `LLM_JUDGE_MODEL` | `--small-model` ... | large and judge default to the small one |
| Prices (USD / 1M tokens) | `LLM_<TIER>_PRICE_IN/OUT/CACHED` | `--price-small IN/OUT[/CACHED]` | 0 if unset, so local runs show $0 |
| Auth header | `LLM_AUTH_HEADER` | `--auth-header` | `bearer` (default) or `api-key` (Azure) |
| JSON mode | `LLM_JSON_MODE` | `--json-mode` | `auto` (default), `on`, `off` |

As soon as `LLM_BASE_URL` is set, the `auto` profile switches from the simulator to your endpoint (profile `openai`).

**Server differences are handled for you.** Servers that speak the OpenAI API still differ in small ways. On the first `400` the adapter drops or renames the parameter that caused it, retries once, and remembers the fix for the rest of the run:
- `response_format: json_object` refused → plain prompt (every agent already asks for JSON, and parsing is tolerant)
- `max_tokens` refused (reasoning models) → `max_completion_tokens`
- `temperature` refused → server default

`storebrief check` shows any of these adaptations, the token counts, and the cost of one call. A reply cut off at the token limit is reported as such (`reply cut off at max_output_tokens`), not as bad JSON. Cached prompt tokens reported by the server (`prompt_tokens_details.cached_tokens`) are billed at the cached price.

Examples of base URLs are in `.env.example`: Ollama `http://localhost:11434/v1`, LM Studio `http://localhost:1234/v1`, OpenRouter, Mistral, Azure (`LLM_AUTH_HEADER=api-key`), Gemini's OpenAI endpoint.

> Use a judge from a different model family than the models being judged when you can (self-preference bias is real).

The native Ollama and Gemini adapters (profiles `local`, `gemini`, `hybrid` in `config/models.yaml`) are still there if you prefer them.

---

## Cost optimization: the levers, and how each one is measured

| Lever | Idea | How it shows in the report |
|---|---|---|
| **Tiered routing** | Narrow agents (staffing, inventory) on the small model; open-ended ones (investigator, writer) on the large one | `tiered` vs `all_large`: cost ratio + paired Δ recall / Δ judge |
| **Cascade** | Everything starts small and escalates to large only on invalid output, or when the critic rejects the brief | `cascade+cache`: escalation count, cost, quality |
| **Budget guard** | Per-brief $ budget: at 80% large calls drop to small, at 50% investigations are capped, at 90% the critic is skipped | `+budget` row: budget events |
| **Exact cache** | SQLite, keyed on (model, messages, params), TTL 24h | `(rerun)` rows: an intraday refresh with unchanged inputs costs ~$0 |
| **Cache-shaped prompts** | The context agent sees *bucketed* weather/events (`"<=2C"`, `"heavy rain"`), not city names, so every store with the same conditions hits the same cache entry | cache hit rate on the cold pass |
| **Tool cache** | Deterministic tool results reused across agents and briefs (the key includes the database, so new data never returns old results) | "tools x%" under cache hits |
| **Prefix caching** | Static system prompts first, dynamic data last. Revisions *continue* the writer's conversation so the long prefix is byte-identical | `cached_input_tokens`, billed at the cached price |
| **Shared prefix** | Opt-in (`shared_prefix: true`, `--shared-prefix`). Providers cache a prompt prefix only above a minimum size (often about 1,000 tokens) and no agent's prompt reaches it alone. This layout starts every agent's prompt with the same block of about 1,100 tokens (protocol, tool catalogue, all formats, examples) and puts the role last | `tiered+cache+prefix` vs `tiered+cache`: input tokens, `cached_input_tokens`, cost |
| **Token-lean tools** | Tools resolve dates themselves, pre-aggregate, return top-N and compact JSON | tokens per brief |
| **Code where code is enough** | The fan-out is plain code, not an LLM "planner" | fewer calls per brief |

One finding worth knowing: the budget guard and the cache interact. On a rerun the budget tracker starts at $0, so routing picks different models than on the cold run and misses the cache (see `cascade+cache+budget (rerun)`). If you combine the two in production, key the cache on the *intended* tier.

### Offline demo results (simulator, 36 store-days)

These numbers come from the **simulator**. They check that the cost accounting, the caches and the benchmark work. They are not a claim about the quality of any real model. Point it at your endpoint for real numbers.

| Config | Recall | Judge (1-5) | $ / brief | $ / month at 1,000 stores | LLM cache hits |
|---|---|---|---|---|---|
| all_large (baseline) | 94% | 4.88 | $0.0347 | $1,041 | 0% |
| all_small | 87% | 4.82 | $0.0049 | $146 | 0% |
| tiered | 89% | 4.84 | $0.0165 | $496 | 0% |
| tiered+cache | 89% | 4.84 | $0.0164 | $492 | 5% |
| tiered+cache (rerun) | 89% | 4.84 | $0.0000 | $0 | 100% |
| **tiered+cache+prefix** (recommended) | 89% | 4.84 | $0.0123 | $369 | 5% |
| cascade+cache | 87% | 4.82 | $0.0072 | $215 | 5% |
| cascade+cache+budget | 86% | 4.82 | $0.0062 | $186 | 5% |

The shared prefix is a trade, not a free win. It doubles the input tokens of a brief (9,458 to 18,700 here) and gets 85% of them billed at the cached price. The simulator prices cached tokens 90% below fresh ones and never misses its cache, which gives the 25% saving above. Break-even is a discount of about 58%: below that, or on a server with no prefix cache (most local ones), it costs more and is slower. It also changes what every agent reads, which the simulator cannot judge. That is why it is off by default: measure it on your endpoint first.

Judging all of this cost $0.52, more than most configs cost to *run*. That is why judge verdicts are cached and the judge runs only on benchmark sets, never on every production brief.

---

## Evaluation methodology

1. **Ground truth first.** The generator injects issues on purpose (stock-outs, demand spikes, failing promos, understaffing, cold snaps or heavy rain, high-impact events). It also adds decoys that must *not* be reported: healthy promotions and low-impact events. Promotion labels are taken from the final numbers, so every promotion day under the 1.2 rule is in the ground truth and nothing else is. Recall, precision and "top priority in the first two actions" are computed against this ground truth, with no LLM involved.
2. **Numeric faithfulness.** Every quantity in the brief must exist in what the tools returned (simple differences and transfer quantities within capacity are accepted). This catches invented numbers cheaply.
3. **LLM-as-judge, rubric.** Five dimensions with written 1/3/5 anchors: faithfulness, coverage, actionability, prioritization, concision. The judge reads the **facts fetched by code**, not the agents' own findings, so it can catch what the agents missed. It writes a rationale before the scores. Temperature is 0 and verdicts are cached.
4. **LLM-as-judge, pairwise.** Each config is compared with the baseline on the same store-day, **twice, with A and B swapped**. A win only counts if both orders agree; otherwise the pair is a tie, and the **position-consistency rate** is reported. A judge that flips with the order is measuring position, not quality.
5. **Judge calibration.** The report gives Spearman correlation between judge coverage and true recall, and between judge faithfulness and the number check. For agreement with people, grade `to_label.csv` (written in every run), then:
   `storebrief calibrate --run runs\<id> --labels runs\<id>\to_label.csv` (Spearman, quadratic-weighted kappa, mean absolute error).
6. **Statistics.** Configs run on the same store-days, so comparisons are **paired**: bootstrap 95% CI of the mean difference plus a sign-flip permutation test. Welch's t-test assumes independent samples and would throw the pairing away.
7. **Pareto front.** Cost per brief vs quality. The recommended config is the cheapest one on the front that stays within 0.15 judge points and 5 recall points of the baseline.

Outputs of a run: `report.html`, `summary.json`, `results.jsonl` (every brief, metric and verdict), `ledger.csv` (every LLM call with tokens, cost, cache status and latency), `to_label.csv`.

---

## Project layout

```
config/models.yaml      providers, models, prices, profiles
config/bench.yaml       benchmark matrix
storebrief/
  agents/               prompts, JSON tool loop, schemas, pipeline (orchestration)
  llm/                  providers (HTTP), simulator, client (router, caches, cost ledger)
  cache/                SQLite KV cache (LLM responses, tool results)
  tools/                retail tools, registry (validation, cache, evidence log), MCP server
  data/                 synthetic data generator with ground truth
  eval/                 metrics, judge, stats, bench runner, HTML report
  server.py, appdb.py   FastAPI web API; users, sessions, briefs, usage ledger, settings (data/app.db)
  logger.py             activity log: who did what, with status, duration and LLM usage
web/                    Angular front end: sign-in, store view, admin panel, usage, models, activity, benchmark
tests/                  44 tests, incl. the full pipeline over HTTP against a mock OpenAI-compatible server
.env.example            endpoint settings template (copy to .env)
```

## Using the MCP server

```powershell
storebrief mcp     # stdio; register it in any MCP client (Claude Desktop, ADK, ...)
```

## Where to take it next

- **Port the agents to Google ADK** and deploy them on Vertex AI Agent Engine, keeping this repo's benchmark as the regression gate in CI.
- Put **Model Armor** (prompt-injection and data-leak screening) in front of tool outputs that contain free text.
- Swap SQLite for **BigQuery** tools, and add OpenTelemetry traces (one span per agent step) next to the cost ledger.
- Add a **trajectory metric**: did the agent call the tools it needed, with the right SKUs, without redundant steps? (The `steps` of every agent are already stored in `results.jsonl`.)

## Limits, stated plainly

- The simulator follows the written rules with a seeded error model. It validates plumbing, never model quality.
- The number check is a heuristic: it catches invented numbers, it does not prove arithmetic.
- Ground truth covers injected issues only. A real store has issues nobody labelled, which is what the judge's coverage score is for, once it is calibrated against human grades.
