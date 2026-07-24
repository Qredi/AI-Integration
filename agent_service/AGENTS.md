# AGENTS.md — Qredi Agent Service

Context handoff for any AI agent (or human) working in `AI-Integration/agent_service`.
Read this first before editing.

---

## 1. What this service is

A FastAPI chatbot that answers Indonesian UMKM (small-business) owners'
questions about **their own** transaction patterns and their **ACS credit
score** (with SHAP-style feature contributions). It is a tool-calling agent
(hand-rolled LangGraph-style graph) over a read-only Postgres role, with a
pluggable LLM (DeepSeek / Anthropic) and an output guardrail layer.

The service is one component of the `AI-Integration/` workspace. The other
component is the **scoring system** (xgboost_service), which is the *producer*
of the ACS score and SHAP explanations this service *consumes*. The cross-
service contract lives in `AI-Integration/shared/schemas.py`.

> **Status:** the scoring system (xgboost_service) is **complete**.
> It exposes `POST /acs/{user_id}/score` and produces scores on a **0-100**
> scale with SHAP explanations. The agent_service is the CONSUMER; the
> xgboost_service is the PRODUCER and is the source of truth for feature
> names (18 features in `ALL_FEATURES`), score range (0-100, higher is
> safer), and SHAP sign convention (positive shap_contribution = increases
> PD = hurts ACS score).
>
> The agent reads scores from the `scores` table (whose rows are persisted
> by a separate integration layer — xgboost_service produces the HTTP
> response but does not write to the DB itself). The `scores` table is
> owned by `Qredi_Backend` (`POST /api/v1/scores/`, admin-only).
>
> The agent's `score_explainer.py` handles three SHAP formats via
> `_parse_blob` auto-detection:
>   - Shape A (parallel arrays): `parse_shape_a` — validated against `ShapEnvelopeShapeA`
>   - xgboost bare list: `parse_xgboost_drivers` — `[{feature, shap_contribution, raw_value, direction}]`
>   - xgboost `technical_explanation` wrapper: `{top_drivers: [...]}` — extracted then routed to `parse_xgboost_drivers`

---

## 1.5. Do not touch (load-bearing invariants)

Three rules are non-negotiable. Violating any of them silently breaks the
security/correctness posture of the service:

- **Read-only DB — no writes, ever.** The `agent_readonly` role is granted
  SELECT on `qris_transactions` and `scores` ONLY, and the engine sets
  `default_transaction_read_only=on` per connection. Never add an INSERT /
  UPDATE / DELETE path, a writable session, or a writable role. If a feature
  needs persistence (e.g. audit log), coordinate a *separate* role/connection
  rather than widening this one.
- **Auth flows ONLY through `AuthContext` / `auth_dep`.** Tools, the agent,
  and the validators receive `AuthContext` — never a `user_id` read directly
  from the request body. Every tool calls `auth.assert_can_access(user_id)`
  before querying. Do not add an endpoint or tool signature that accepts a
  raw `user_id` from the client.
- **The disclaimer is code-injected, never LLM-generated.**
  `guardrails.inject_disclaimer` appends `DISCLAIMER` after the LLM produces
  its answer, and `validate` (R3) rejects any answer missing it. Never move
  the disclaimer into the system prompt expecting the LLM to reproduce it,
  and never strip the R3 check.

---

## 2. Package map

```
agent_service/
  main.py                      FastAPI app factory + uvicorn entrypoint
  pytest.ini                   asyncio_mode=auto; pythonpath = . ..
  requirements.txt
  Dockerfile                   (WARNING: python:3.11-slim — see TODO P2-12)
  .env.example
  scripts/provision_readonly_role.sql   grants the agent_readonly DB role
  app/
    __init__.py
    api/
      routes.py                POST /chat; rate limiter; session lifecycle; history cap
    core/
      config.py                pydantic-settings Settings + singleton
      logging.py               stdlib logging wrapper
    models/
      schemas.py               ALL pydantic I/O types (tools return these); ChatMessage + ChatRequest.history
    services/
      agent.py                 the graph: classify -> dispatch -> synth -> guard
      llm.py                   LLM factory + cached singleton (get_llm)
      guardrails.py            R1-R4 output validators + disclaimer injector
      prompts.py               system/intent/off-topic templates + DISCLAIMER
      feature_map.py           SHAP feature -> friendly_name + is_actionable
                                   (18 xgboost model features, source of truth)
      scoping.py               AuthContext (dev-only X-User-Id seam)
      transactions.py          async DB engine + session factory (singletons)
      tools/
        __init__.py
        transactions.py        6 fixed analytics functions over `qris_transactions`
        score_explainer.py     SHAP format auto-detection (_parse_blob) + mock/db providers
                                   handles shape-A, xgboost list, and xgboost wrapper dict
  tests/
    conftest.py                puts AI-Integration/ + agent_service/ on sys.path
    factories.py               mock SHAP blobs (shape-A + xgboost list) + mock_score_fixtures()
    test_guardrails.py
    test_agent_golden.py       end-to-end with a FakeLLM (no DB, no network)
    test_score_explainer.py
    test_transactions_tools.py live DB tests (gated by QREDI_TEST_DB=1)
  shared/  (sibling of agent_service, on sys.path via pytest.ini)
    __init__.py
    schemas.py                 ShapEnvelopeShapeA — the cross-service contract
```

> **Sibling: scoring system (xgboost_service).** Located at
> `AI-Integration/xgboost_service/`. Produces ACS score (0-100) and SHAP
> explanations via `POST /acs/{user_id}/score?technical_scope=true`.
> The agent reads the persisted scores from the `scores` table (owned by
> `Qredi_Backend`). The xgboost_service is **complete** — no further
> development anticipated on the scoring side for this integration.

---

## 3. How to run things

> Windows dev env; adapt paths for POSIX (`.venv\Scripts\` → `.venv/bin/`,
> `$env:VAR=1` → `export VAR=1`). PowerShell and bash equivalents are shown
> side by side below.

### Tests (no network, no DB)
```powershell
& .venv\Scripts\python.exe -m pytest -q
```
```bash
.venv/bin/python -m pytest -q
```
The mock-based suite (28 tests) must stay green. 2 tests are skipped — they
require a live Postgres and are gated by `QREDI_TEST_DB=1`.

### Lint
```powershell
& .venv\Scripts\python.exe -m ruff check .
```
```bash
.venv/bin/python -m ruff check .
```

### Live DB tests (only when you have Postgres + the readonly role provisioned)
```powershell
$env:QREDI_TEST_DB=1; & .venv\Scripts\python.exe -m pytest -q
```
```bash
QREDI_TEST_DB=1 .venv/bin/python -m pytest -q
```
Provision the role first: `psql -f scripts/provision_readonly_role.sql`.

### Serve locally
```powershell
& .venv\Scripts\uvicorn.exe main:app --reload
```
```bash
.venv/bin/uvicorn main:app --reload
```
Auth is dev-only: send `X-User-Id: <uuid>` (see `scoping.auth_dep`). The seam
**refuses to run when `env != "dev"`** and validates the header as UUID format
(HTTP 422 on invalid) — real auth is a TODO.

### Definition of done

A change is NOT complete until **all three** hold:
1. `pytest -q` is green — the 28 mock tests pass. (Skipping the 2 live-DB
   tests is the default and acceptable; state explicitly in your PR/summary
   whether you ran them and why not, e.g. "no Postgres available" or
   "scoring system on hold — live score path unexercised".)
2. `ruff check .` is clean (zero errors).
3. If you touched `shared/schemas.py` (the cross-service contract) or the
   score path, note the impact for the `xgboost_service` team — that
   service's producer output must still satisfy `ShapEnvelopeShapeA`.

Never merge with failing tests or lint errors. If a pre-existing failure
blocks you, flag it rather than papering over it.

---

## 4. Architecture & invariants (respect these when editing)

- **Typed tool outputs.** Every tool returns a subclass of `ToolResult`
  (`schemas.py`), never a raw row. The agent renders these to JSON for the
  LLM context and the API returns them in `ChatTurnResult.structured`.
- **Auth seam.** Tools receive `AuthContext`, never a `user_id` from the
  request body. Every tool calls `auth.assert_can_access(user_id)` before
  querying. Cross-user denial raises `HTTPException(403)` (see &sect;6 F1).
  `auth_dep` validates `X-User-Id` as UUID format (HTTP 422 on invalid)
  because the DB `user_id` columns are UUID type (see &sect;6 F11).
- **Read-only DB.** The `agent_readonly` role is granted SELECT on
  `qris_transactions` and `scores` ONLY (see `provision_readonly_role.sql`). The
  engine also sets `default_transaction_read_only=on` and a `statement_timeout`
  per connection. Do not add writes.
- **Configurable table names and transaction type.** Both tool modules accept
  the table name and transaction type as keyword arguments
  (`table_name` / `transaction_type` for transaction tools, `scores_table` for
  score_explainer) — sourced from `Settings.transactions_table` /
  `Settings.scores_table` / `Settings.analytics_transaction_type` in
  `agent.py`. Table names are validated via `_validate_table_name` regex
  before SQL interpolation. The default `transaction_type = 'PAYMENT'` matches
  the `Qredi_Backend` PG enum label (uppercase, per
  `SAEnum(TransactionType, name="transaction_type")`). Never hardcode a table
  name or transaction type in a tool query.
- **Time column convention.** Transaction queries use
  `COALESCE(transaction_time, created_at)` for all time-based filtering and
  bucketing. `transaction_time` is NOT NULL (per `Qredi_Backend` schema);
  `created_at` is row insertion time (always populated). The COALESCE is
  a safety net that defaults to `transaction_time` in normal operation.
- **LLM is pluggable & cached.** `llm.make_llm` builds a client;
  `llm.get_llm` returns the cached singleton. The request path uses
  `get_llm`. Tests use a `FakeLLM` implementing `ainvoke`.
- **Guardrails are code-enforced.** The disclaimer is *injected* post-LLM
  (`guardrails.inject_disclaimer`), never LLM-generated. `validate` runs R1-R4
  and the agent regenerates up to `max_regen_attempts` times, then falls back
  to a safe template.
- **Keyword pre-classifier.** `agent._keyword_intent` routes obvious cases
  before the LLM classifier (B5 mitigation: do not let a weak DeepSeek Flash
  mis-route). The LLM classifier is the fallback and overrides. Intent is now
  a 5-way label: `metrics | score | improve | general | off_topic`. Keyword
  order in `_keyword_intent` matters: `off_topic` is checked first (dangerous
  topics always refuse), then `improve`/`score`/`metrics`, then `general`
  last (so "halo, bagaimana cara meningkatkan skor?" still routes to `improve`,
  not `general`). The LLM classifier's final fallback is `general` (not
  `off_topic`) — an uncategorizable question gets a friendly "how can I help?"
  instead of a refusal.
- **Score explainer: multi-format SHAP parser.** `score_explainer._parse_blob`
  auto-detects the format of `scores.shap_values` and routes to the correct
  adapter:
  - **list** → `parse_xgboost_drivers` (bare xgboost `top_drivers` list).
  - **dict with `"top_drivers"` key** → extracts the list, then `parse_xgboost_drivers`.
  - **dict with `"features"` key** → `parse_shape_a` (validated against
    `ShapEnvelopeShapeA` — parallel arrays, equal length, `score_direction ==
    "higher_is_better"`).
  - **Sign convention:** positive ``shap`` / ``shap_contribution`` pushes
    probability-of-default UP (hurts ACS score), negative pushes PD DOWN
    (helps score). This matches the xgboost model's native SHAP output.
  `base_value` is only available from dict-format blobs; list-format gets `None`.
- **Timezone discipline.** All datetimes in tool payloads are **aware UTC**.
  DB datetimes are naive (`DateTime` without timezone in `Qredi_Backend`);
  coerced via `_to_utc` (naive -> `replace(tzinfo=utc)`), which assumes the
  Postgres server `timezone=UTC`. A startup guard (`verify_db_timezone`) checks
  this and warns (dev) or raises (prod) on mismatch. Do not emit naive
  datetimes from tools. `_to_utc` lives at module level in
  `tools/transactions.py` and is imported by `score_explainer.py`.
- **Code style.** `from __future__ import annotations` everywhere. No inline
  comments unless absolutely necessary (repo convention). pydantic v2,
  SQLAlchemy 2.x async.
- **LLM call shape (subtle — easy to break silently).**
  `BaseChatModel.ainvoke` accepts `str | list[dict | BaseMessage]`. The agent
  passes `list[dict]` with `{"role": ..., "content": ...}` — valid per the
  langchain-core contract. The `FakeLLM` in tests mirrors this. Do not switch
  to `BaseMessage` objects without updating `FakeLLM` and the `_content`
  helper in `agent.py`; a silent type drift here passes the mock suite (the
  fake accepts anything) but fails against the real provider.
- **Chat history (frontend-managed, condensed into the prompt).** The
  frontend owns the message list and sends the last N turns with every
  request as `ChatRequest.history: list[ChatMessage]` (`role` is
  `Literal["user","assistant"]` — **never `system`**, so a client cannot
  inject or override the code-controlled system prompt). `routes.py` caps
  the list at `settings.history_max_turns` (default 10) at the HTTP
  boundary. `Agent.run(question, history=...)` forwards history to
  `synthesize` on **both** the initial and the guardrail-regen calls.
  `synthesize` builds the LLM message list **system-first**, then the
  history dicts, then the current user turn — preserving the §4 "LLM call
  shape" invariant (still `list[dict]`, no `BaseMessage`). History is **not**
  passed to `classify_intent` (intent is per-question, stays cheap). The
  off-topic path returns its template before the LLM is consulted, so
  history is simply unused there. No DB/session/table changes, no
  `xgboost_service` impact. The `ChatMessage` model strips+validates
  `content` (`min_length=1`, `max_length=4000`) so a client cannot bloat a
  single turn or send an empty message.
- **General smalltalk intent (`general`).** Greetings, thanks, and
  conversational messages route to a new `general` intent and get the
  `GENERAL_TEMPLATE` reply (warm, short, no disclaimer — the disclaimer is
  financial-advice boilerplate that reads oddly on smalltalk, so
  `inject_disclaimer` is skipped for `general` just as it is for `off_topic`).
  `tool_dispatch` returns `[]` for `general`; `synthesize` returns
  `GENERAL_TEMPLATE` before the LLM is consulted, so keyword-matched
  greetings never cost an LLM call. The dangerous `off_topic` keywords still
  short-circuit to the refusal template, so loans/deletes/other-users' data
  remain blocked. This is **always-on** (not dev-gated) — it is friendlier
  UX with no safety trade-off.
- **Markdown is stripped from answers (the frontend renders plain text).**
  `guardrails.strip_markdown` runs after every `synthesize` call (initial
  and regen), before `inject_disclaimer`. It removes `**bold**`, `*italic*`,
  `` `code` ``, `__underline__`, `#` headers, `-`/`*`/`+` bullets, `1.`
  numbered lists, `[text](url)` links (label kept), and `>` blockquotes.
  Single underscores inside words are **preserved** (so SHAP feature names
  like `total_income_proxy` survive). It is idempotent and a no-op on the
  off-topic/general templates. SYSTEM_PROMPT rule 6 instructs the LLM not to
  emit markdown in the first place; the sanitizer is the deterministic
  backstop (sanitizer-only, no guardrail regen loop — markdown never fails a
  turn, it is just removed).

---

## 4.5. DB schema mapping (cross-reference with `Qredi_Backend`)

The agent service queries two tables owned by the `Qredi_Backend` schema.
The authoritative definitions live in `Qredi_Backend/app/models/` and
`Qredi_Backend/migrations/versions/`. **Do not define models here** — this
service is a read-only consumer.

### `qris_transactions` (model: `QRISTransaction`)

| Column used by agent | Type | Notes |
|---|---|---|
| `user_id` | `UUID` | FK to `users.id`; auth seam validates UUID format |
| `amount` | `Float` | IDR transaction amount |
| `merchant_name` | `String(255)` | nullable; used for merchant breakdown + distinct count |
| `transaction_time` | `DateTime` | NOT NULL; actual QRIS payment timestamp |
| `created_at` | `DateTime` | NOT NULL; row insertion time |
| `fraud_flag` | `Boolean` | used for fraud rate calculation |
| `transaction_type` | `Enum` | filtered to `'PAYMENT'` (PG enum label); configurable via `Settings.analytics_transaction_type` |

Columns **not** accessed: `id`, `merchant_category`,
`customer_hash`, `qris_reference`, `city`, `is_refund`.

### `scores` (model: `Score`)

| Column used by agent | Type | Notes |
|---|---|---|
| `user_id` | `UUID` | FK to `users.id` |
| `acs_score` | `Float` | 0-100, higher is better; NOT NULL |
| `shap_values` | `JSON` | shape-A envelope, xgboost list, or xgboost wrapper dict; nullable |
| `model_version` | `String(50)` | nullable; NULL stored as `""` by the agent |
| `created_at` | `DateTime` | row insertion time; used as proxy for score timestamp |

Columns **not** accessed: `id`, `risk_level`, `confidence_score`,
`prediction_label`, `top_features`, `rag_context`.

> **Note on `risk_level`:** The agent does not read this column. The backend
> (`ScoreService._derive_risk_level`) and xgboost_service (`risk_level_from_score`)
> have different derivation thresholds (backend: 0-1000 scale with 700/500;
> xgboost: 0-100 scale with 70/40). This is a known cross-service inconsistency
> — the backend's derivation is stale. xgboost supplies its own `risk_level` in
> the HTTP response, and the persistence layer should forward it.

---

## 5. Settings reference (`app/core/config.py`)

| Setting | Default | Notes |
|---|---|---|
| `env` | `dev` | `auth_dep` refuses when != `dev` |
| `database_url` | `postgresql+asyncpg://agent_readonly:agent_ro@...` | matches `provision_readonly_role.sql` role name |
| `transactions_table` | `qris_transactions` | |
| `scores_table` | `scores` | |
| `analytics_transaction_type` | `PAYMENT` | PG enum label (uppercase); filters all txn tool queries |
| `llm_provider` | `deepseek` | `deepseek` \| `anthropic` \| `openai_compatible` |
| `llm_model` | `deepseek-chat` | |
| `deepseek_api_key` | `replace-me` | |
| `anthropic_api_key` | `None` | |
| `openai_compatible_api_key` | `None` | API key for OpenAI-compatible endpoint (e.g. OpenCode Zen) |
| `openai_compatible_base_url` | `None` | e.g. `https://opencode.ai/zen/v1` |
| `rate_limit_per_min` | `10` | custom in-memory sliding window, keyed by `X-User-Id` |
| `max_tokens_per_turn` | `1500` | |
| `statement_timeout_s` | `5` | per-connection PG setting |
| `max_regen_attempts` | `2` | guardrail regeneration retries |
| `history_max_turns` | `10` | caps `ChatRequest.history` at the HTTP boundary (last N turns kept) |
| `score_provider` | `db` | `mock` reads `tests/factories` fixtures |

`reset_settings_for_tests()` clears the Settings singleton **and** the cached
DB engine/sessionmaker references (`transactions._engine/_sessionmaker`).

---

## 6. What was fixed in this pass (P0 + P1)

| ID | File | Change |
|---|---|---|
| F1 | `app/services/scoping.py` | `assert_can_access` raises `HTTPException(403)` instead of bare `PermissionError`; tests updated to expect `HTTPException` w/ status 403 |
| F2 | `app/api/routes.py`, `app/services/llm.py` | session lifecycle uses `async with sessionmaker() as db:` (fixes connect-failure leak); LLM client cached via `get_llm` singleton (was rebuilt per request) |
| F3 | `app/services/tools/transactions.py` | volume-trend and summary datetimes normalized to aware UTC (`_to_utc`); was mixing naive/aware and shifting buckets via `.astimezone` on naive values |
| F4 | `app/services/agent.py` | removed `self.d._question` side-channel; `_pick_txn_tools(question)` takes the question explicitly |
| F5 | `app/services/tools/score_explainer.py` | `datetime.utcfromtimestamp(0)` -> `datetime.fromtimestamp(0, tz=timezone.utc)` (deprecated API) |
| F6 | `app/core/config.py` | `reset_settings_for_tests()` now also clears cached `_engine`/`_sessionmaker` so flipping `database_url` across tests rebuilds the pool |
| F7 | `app/core/config.py`, `.env.example` | removed dead `read_only_role` setting (industry standard: role lives in DSN + SQL script); added `MAX_REGEN_ATTEMPTS` to `.env.example` |
| F8 | `app/models/loader.py` | deleted (empty, unreferenced) |
| F9 | `app/api/routes.py` | `log.warning` when slowapi import fails (was silently disabling rate-limiting) |
| F10 | `app/services/tools/transactions.py`, `app/core/config.py`, `.env.example`, `scripts/provision_readonly_role.sql` | table name corrected from `transactions` to `qris_transactions` (matching `Qredi_Backend` schema); all 6 tool queries now use configurable `table_name` keyword arg (matching `score_explainer` pattern) instead of hardcoded SQL; `merchant` column corrected to `merchant_name`; time-based queries switched from `created_at` to `COALESCE(transaction_time, created_at)` for semantic correctness |
| F11 | `app/services/scoping.py` | `auth_dep` now validates `X-User-Id` as UUID format (HTTP 422 on invalid); DB `user_id` column is UUID type, non-UUID strings like `"user-A"` would fail at the DB layer |
| F12 | `app/services/llm.py`, `app/core/config.py`, `requirements.txt`, `.env.example` | added `openai_compatible` LLM provider using `langchain_openai.ChatOpenAI` with custom `base_url`; enables OpenCode Zen and any other OpenAI-compatible endpoint |
| F13 | `app/services/agent.py`, `app/api/routes.py` | `AgentDependencies.db` typed as `AsyncSession \| None` (was `Any \| None`); `routes.py` now always opens a DB session regardless of `score_provider` (transaction tools always need the DB; mock only affects `score_explainer`) |
| F14 | `app/services/agent.py`, `tests/test_agent_golden.py` | `LLMLike` protocol fixed to match `BaseChatModel.ainvoke` signature (`messages` → `input` + `**kwargs`); added `assert db is not None` type narrowing in `_pick_txn_tools`; golden tests now pass `AsyncMock()` instead of `None` for the db dependency |
| F15 | `app/services/llm.py` | suppressed pyright `reportCallIssue` false positives on langchain Pydantic v2 constructor calls (runtime parameter names verified correct via `model_fields` inspection — pyright cannot resolve Pydantic-generated `__init__` signatures) |
| F16 | `app/services/llm.py` | wrapped `ChatOpenAI.api_key` in `SecretStr` to match the field's `SecretStr | None` type (was plain str; Pydantic coerced at runtime but pyright flagged the type mismatch); restored `max_tokens` on ChatAnthropic + ChatOpenAI |
| F17 | `app/services/agent.py`, `app/services/tools/score_explainer.py`, `tests/test_agent_golden.py` | `_call_score_explanation` wrapped in resilient try/except (returns `None` on failure); `tool_dispatch` raises `HTTPException(503)` for `score` intent, best-effort skip for `improve`/`metrics`; `ShapParseError` now raised on NULL/missing `shap_values` with a clear message; `base_value` read from the parsed blob on the DB path (was always `None`); added 2 resilience golden tests |
| F18 | `app/services/tools/transactions.py`, `app/core/config.py`, `.env.example`, `app/services/agent.py` | all 6 transaction analytics queries now filter by `transaction_type` (default `'PAYMENT'`, matching the `Qredi_Backend` PG enum label); `Settings.analytics_transaction_type` controls the filter; `merchant_name IS NOT NULL` added to merchant breakdown query to exclude NULL groups |
| F19 | `app/core/config.py`, `app/models/schemas.py`, `app/services/prompts.py`, `tests/factories.py`, `tests/test_score_explainer.py`, `tests/test_agent_golden.py` | ACS score range aligned to `0-1000` (matches `Qredi_Backend`); `ScoreExplanationResult.acs_score` bound relaxed from `le=100.0` to `le=1000.0`; LLM prompt updated; mock fixtures and test assertions updated |
| F20 | `app/services/tools/transactions.py`, `app/services/tools/score_explainer.py`, `app/services/transactions.py`, `main.py` | `_to_utc` extracted from nested functions to module-level in `tools/transactions.py`; imported and applied to `as_of` in `score_explainer.py` (was emitting naive datetime); `verify_db_timezone()` startup guard queries `SHOW timezone`, warns in dev, raises `RuntimeError` in prod; `main.py` lifespan handler calls it on startup |
| F21 | `AGENTS.md`, `shared/schemas.py` | §4.5 schema mapping corrected: `JSONB`→`JSON`, `DateTime(tz)`→`DateTime`, `transaction_time` marked NOT NULL, `transaction_type` added to "Columns used", `acs_score` updated to 0-1000; `shared/schemas.py` docstring updated to `JSON` and documents `risk_level` NOT NULL obligation |
| F22 | `.env.example`, `AGENTS.md` §5 | added `ANALYTICS_TRANSACTION_TYPE=PAYMENT` to `.env.example`; updated Settings reference table |
| F23 | `app/models/schemas.py`, `app/services/prompts.py`, `tests/factories.py`, `tests/test_score_explainer.py`, `tests/test_agent_golden.py`, `AGENTS.md` | reverted ACS score range from 0-1000 back to 0-100 (xgboost_service produces 0-100; agent must match the producer) |
| F24 | `app/services/feature_map.py`, `tests/factories.py`, `tests/test_score_explainer.py`, `tests/test_guardrails.py`, `tests/test_agent_golden.py` | replaced 15 old QRIS-native feature names with the 18 actual xgboost model features (`total_income_proxy`, `avg_ticket_size`, `fraud_flag_rate`, etc. from `ALL_FEATURES` in `acs_inference_service.py`); mock SHAP blobs updated to use xgboost feature names; test assertions updated accordingly |
| F25 | `app/services/tools/score_explainer.py`, `shared/schemas.py`, `tests/test_score_explainer.py` | fixed SHAP sign convention: `shap>0` = increases PD = HURTS score, `shap<0` = decreases PD = HELPS score (was inverted); `split_contributions` sorting flipped; `shared/schemas.py` docstring updated to match xgboost model convention |
| F26 | `app/services/tools/score_explainer.py` | added `parse_xgboost_drivers` adapter for the xgboost list-of-objects SHAP format (`[{feature, shap_contribution, direction, raw_value}]`); `get_score_explanation_from_db` now auto-detects format (list → `parse_xgboost_drivers`, dict → `parse_shape_a`)

---

## 6.5 What was fixed in the Qredi_Backend integration audit

Audit conducted 2026-07-22 against `Qredi_Backend` models/migrations and
`xgboost_service` actual output code. Treat those as the source of truth;
this section records the mismatches fixed in agent_service.

| ID | File | Change |
|---|---|---|
| F27 | `app/services/tools/score_explainer.py` | **C1:** `base_value=blob.get("base_value")` → `_parse_blob` helper with safe `isinstance(blob, dict)` guard. The old code crashed with `AttributeError` on every xgboost list-format blob. |
| F28 | `app/services/tools/score_explainer.py` | **H2:** added `_parse_blob` helper that detects xgboost `technical_explanation` wrapper (`{"top_drivers": [...]}` dict → extract list → `parse_xgboost_drivers`). Unified format detection shared by both DB and mock paths. |
| F29 | `app/core/config.py` | **M1:** default `database_url` username corrected from `agent_ro` to `agent_readonly` (matches `provision_readonly_role.sql:10`). |
| F30 | `app/services/tools/score_explainer.py` | **M3:** `model_version=str(row.model_version)` → `row.model_version or ""`. NULL `model_version` no longer produces the string `"None"`. |
| F31 | `app/services/prompts.py` | **M4:** removed unverified "daily overnight recomputation" and "-1 day" recency claim from prompt. Replaced with phrasing grounded in `as_of`. |
| F32 | `shared/schemas.py` | **L1:** `shap` field description corrected: "positive pushes acs_score up" → "positive pushes probability-of-default up (hurts acs_score)". Matches docstring and xgboost convention. |
| F33 | `app/services/tools/score_explainer.py` | **L2/L5:** module docstring corrected: stale sign convention, stale "JSONB" references, and wrong `top_helping (shap > 0)` all updated to match the code. |
| F34 | `tests/factories.py` | **L3:** stale "positive shap pushes acs_score UP" comment corrected. Added `SHAP_BLOB_XGBOOST_LIST` fixture (xgboost list-of-objects format) and `"user-C"` mock entry. |
| F35 | `shared/schemas.py` | **L4:** "JSONB blob" → "JSON blob" to match backend `score.py:33` (`JSON` column, not `JSONB`). |
| F36 | `app/api/routes.py`, `main.py` | **Rate limiter restored as custom in-memory dependency:** replaced slowapi `@limiter.limit()` decorator (which broke FastAPI body parsing — the wrapper hid the `ChatRequest` parameter causing 422) with a `_check_rate_limit` FastAPI dependency using a sliding-window counter keyed by `X-User-Id`. Removed slowapi imports from `main.py`. Rate limit: `settings.rate_limit_per_min` requests per 60s window, 429 on exceed. |
| F37 | `tests/test_score_explainer.py`, `tests/factories.py` | **List-format test coverage:** added 5 tests exercising `parse_xgboost_drivers`, `_parse_blob` (bare list + `top_drivers` wrapper), and `get_score_explanation_from_mock` with `user-C` (xgboost list-format fixture). Fixed indentation in `mock_score_fixtures()`. Test count: 28 (was 23). |

---

## 6.6 Chat history passthrough (frontend-managed conversation context)

The frontend owns the message list and sends it with every request — no
server-side session store, no DB writes, no `xgboost_service` impact. The
agent accepts the list and injects it into the synthesis prompt as
multi-turn context.

| ID | File | Change |
|---|---|---|
| F38 | `app/models/schemas.py` | New `ChatMessage` model (`role: Literal["user","assistant"]` — never `system` — + `content` stripped, `min_length=1`, `max_length=4000`). `ChatRequest.history: list[ChatMessage] = Field(default_factory=list)`. Empty/unset history is byte-identical to the pre-feature request, so existing tests stay green. |
| F38 | `app/services/agent.py` | `run(question, history=None)` forwards `history` to `synthesize` on both the initial call and the guardrail-regen call. `synthesize` builds the LLM message list **system-first**, then the history dicts (`{"role": m.role, "content": m.content}`), then the current user turn — still `list[dict]`, preserving the §4 "LLM call shape" invariant. `classify_intent` is NOT given history (per-question routing stays cheap). The off-topic path returns its template before the LLM is consulted, so history is unused there. |
| F38 | `app/api/routes.py` | Caps `body.history` at `settings.history_max_turns` before calling `agent.run`; logs `history_len` in the audit line. |
| F38 | `app/core/config.py`, `.env.example` | New `history_max_turns` setting (default `10`); added `HISTORY_MAX_TURNS=10` to `.env.example`. |
| F38 | `tests/test_agent_golden.py` | New `test_history_is_injected_into_synthesis` — FakeLLM asserts system-first ordering and that history dicts appear between system and the current user turn. Test count: 29 (was 28). |

**Frontend counterpart (cross-window, documented for completeness):** the
`Qredi_Frontend` chat exposes `POST /api/chat` (a Next 16 Route Handler
under `app/api/chat/route.ts`) that proxies to `AGENT_SERVICE_URL/chat`,
injects `X-User-Id: $AGENT_DEV_USER_ID` (dev auth seam), forwards
`{question, history}` (last `HISTORY_MAX_TURNS` turns), and returns just
`{answer}`. The chatbot page (`app/(b2c)/myqredi/chatbot/page.tsx`) keeps
`messages[]` in a `lib/chat-history.ts` `useSyncExternalStore` store backed
by `localStorage` (survives reload; cross-tab sync; hydration-safe server
snapshot = greeting). No CORS was added to the agent service — the Next
Route Handler is the only allowed client, so the browser never calls the
agent directly. When real auth lands, `AGENT_DEV_USER_ID` inside the Route
Handler is replaced by the session's real UUID; the chatbot page and the
agent stay unchanged.

---

## 6.7 Relaxed smalltalk routing + plain-text output (general intent + markdown stripping)

Two related "make the bot less restrictive for development" changes, both
**always-on** (not dev-gated): greetings/smalltalk no longer fall through to
the off-topic refusal template, and answers never contain markdown the
frontend can't render.

| ID | File | Change |
|---|---|---|
| F39 | `app/models/schemas.py` | `Intent` extended to `Literal["metrics","score","improve","general","off_topic"]` (added `general`). |
| F39 | `app/services/prompts.py` | New `GENERAL_TEMPLATE` (warm short greeting, no disclaimer). `SYSTEM_PROMPT` rule 6 forbids markdown formatting (`**bold**`, `*italic*`, `__underline__`, `` `code` ``, `#` headers, `-`/`*`/`+` bullets, `1.` lists, `[text](url)` links) — the frontend renders plain text. `INTENT_CLASSIFIER_PROMPT` gained a `general` label (greetings/smalltalk/thanks). |
| F39 | `app/services/guardrails.py` | New `strip_markdown(text)` (idempotent regex sanitizer: strips the modifiers above, leaves single `_` inside words intact). New `general` branch in `validate` (template-marker check, mirrors `off_topic`, bypasses R2/R3/R4). |
| F39 | `app/services/agent.py` | `_KEYWORDS["general"]` (halo/hai/selamat/terima kasih/etc.) checked **last** in `_keyword_intent` so substantive intents win. `classify_intent` allowed-labels add `general`; final fallback changed `off_topic` → `general` (uncategorizable → friendly help, not refusal). `tool_dispatch` returns `[]` for `general`. `synthesize` returns `GENERAL_TEMPLATE` for `general` (no LLM call). `run` calls `strip_markdown` after each `synthesize` and skips `inject_disclaimer` for `general` (and `off_topic`). Final fallback selects `GENERAL_TEMPLATE` for `general`. |
| F39 | `tests/test_agent_golden.py` | New: `test_greeting_routes_to_general` (keyword route, no LLM call, no disclaimer), `test_greeting_with_score_keyword_routes_to_score` (proves `general` doesn't shadow `score`), `test_markdown_is_stripped_from_answer` (FakeLLM emits markdown → asserts none survives, single `_` preserved, disclaimer still appended). |
| F39 | `tests/test_guardrails.py` | New: `test_general_template_passes`, `test_general_without_template_fails`, `test_strip_markdown_removes_bold_italic_code_headers_lists`, `test_strip_markdown_preserves_single_underscore`. Test count: 35 (was 29). |

**Net behavior:** "halo" / "terima kasih" / "apa kabar" now get the
`GENERAL_TEMPLATE` greeting instead of the off-topic refusal. Dangerous
topics (loans, deletes, other users' data) still refuse via the `off_topic`
keywords, which take precedence in `_keyword_intent`. No DB/session/table
changes, no `xgboost_service` impact, no new Settings (always-on per
design decision; revisit if strictness is later required in prod).

---

## 7. TODO / known issues (deferred — pick these up next)

### Scoring integration — ✅ DONE
The scoring agent integration with xgboost_service is complete. F27-F35 fixed
all identified mismatches. The agent correctly handles all three SHAP formats
(shape-A dict, xgboost bare list, xgboost `technical_explanation` wrapper).
Feature map (18 features) verified as an exact match with `ALL_FEATURES`.
Score range (0-100) aligned to xgboost. Sign convention (positive shap = PD
up = hurts) aligned to xgboost.

> **Remaining concern:** The `scores` table persistence layer is a separate
> integration (neither xgboost_service nor agent_service writes `Score` rows).
> Until a persistence layer exists that calls `POST /api/v1/scores/` with
> xgboost's output, the `score_provider="db"` path returns `"no score row
> found"` (503) at runtime. The agent tests use `score_provider="mock"`.

### P2-12 (Python version alignment)
`Dockerfile` pins `python:3.11-slim` but the dev venv is cpython-3.14, which
emits ~870 deprecation warnings and uses APIs slated for 3.16 removal. Pin
prod (and dev) to **python:3.12-slim** — the stability sweet spot for the
pydantic 2.x / SQLAlchemy 2.x / langchain ecosystem. Update Dockerfile +
recreate the venv.

### P2-13 (pytest-asyncio bump)
`pytest-asyncio==0.23.7` (in `requirements.txt`) is the source of the
`asyncio.iscoroutinefunction` / `get_event_loop_policy` deprecation flood on
Python 3.14. Bump to 0.24+ (and pytest if needed) once the Python target is
settled (P2-12).

### P2-14 (duplicate import)
`app/api/routes.py` previously imported `get_settings` at module top *and*
inside `_rate_limit`. Already removed in this pass (F2 rewrite) — verify and
delete this line if still present.

### P2-15 (audit log)
`app/api/routes.py` `chat()` only `log.info`s the audit line. The comment
claims a fire-and-forget `audit_log` row write. Implement as a FastAPI
`BackgroundTasks` write to the `audit_log` table (which the `agent_readonly`
role currently does NOT have access to — coordinate with the DB role
provisioning). Left as TODO by request.

### P2-16 (optional — keyword matching)
`agent._keyword_intent` (`app/services/agent.py:74`) uses bare substring
matches: `"better"` matches inside `"betterment"`, etc. Low risk (LLM
classifier is the fallback) but for precision switch English keywords to
word-boundary regex (`re.search(rf"\b{kw}\b", low)`) and keep Bahasa
substring matches.

### Open question (real auth)
`app/services/scoping.py::auth_dep` is a DEV-ONLY `X-User-Id` header seam
that hard-refuses `env != "dev"` and validates UUID format (F11). Real
auth = a FastAPI dependency that validates a JWT, fetches the user, asserts
`role == "umkm"`, and returns the same `AuthContext` shape with a UUID
`user_id`. Only `auth_dep` changes — every tool, the graph, and the
validators depend on `AuthContext`, not on how it was produced.

---

## 8. Test conventions

- `asyncio_mode = auto` (`pytest.ini`) — async tests do not need
  `@pytest.mark.asyncio` strictly, but the suite uses it explicitly.
- Mock SHAP fixtures live in `tests/factories.py` (`SHAP_BLOB_A/B` (shape-A),
  `SHAP_BLOB_XGBOOST_LIST` (xgboost list), `SHAP_BLOB_BAD_LEN`,
  `SHAP_BLOB_BAD_DIR`, `mock_score_fixtures()` with `user-A`/`user-B`/`user-C`).
- `FakeLLM` (`test_agent_golden.py`) records calls and returns canned
  responses; the keyword pre-classifier means the LLM is only called for
  synthesis in the golden tests.
- Golden tests create `AuthContext` directly (bypassing `auth_dep` UUID
  validation), so `"user-A"` etc. are fine as mock user IDs. Live DB tests
  (`test_transactions_tools.py`) use UUID-format strings to match the real
  `user_id` column type.
- When you add a tool, add: a `test_*` in `test_transactions_tools.py`
  (gated by `QREDI_TEST_DB=1`), and a golden agent test with the tool
  monkeypatched. Fake tool functions must accept `**kwargs` to absorb the
  `table_name` and `transaction_type` keyword arguments passed by the agent.
- Chat-history injection is covered by
  `test_history_is_injected_into_synthesis` (golden): it passes a 2-turn
  `ChatMessage` history and asserts the recorded `FakeLLM.calls[0]` is
  ordered system → history… → current user turn. When you change
  `synthesize`'s message construction, update this assertion.
- General smalltalk routing is covered by
  `test_greeting_routes_to_general` (keyword route → `general`, no LLM call,
  no disclaimer) and `test_greeting_with_score_keyword_routes_to_score`
  (proves `general` doesn't shadow substantive intents). Markdown stripping
  is covered by `test_markdown_is_stripped_from_answer` (golden, end-to-end)
  and `test_strip_markdown_*` (unit, in `test_guardrails.py`). When you add a
  new prompt/output path, ensure `strip_markdown` still runs after it and
  that the `general`/`off_topic` templates contain no markdown (sanitizer is
  a no-op there, but keep them clean).

---

> §9 (LLM call shape) was folded into &sect;4 as the "LLM call shape" invariant
> bullet. The full rationale is there; this stub kept the old section anchor
> stable so external references don't break.
