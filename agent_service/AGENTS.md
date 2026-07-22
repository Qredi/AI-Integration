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
of the `scores.shap_values` JSON blob this service *consumes*. The cross-
service contract lives in `AI-Integration/shared/schemas.py`.

> **Status:** the scoring system (xgboost_service) is **now available**.
> It exposes `POST /acs/{user_id}/score` and produces scores on a **0-100**
> scale with SHAP explanations. The live DB score path reads from
> `scores.shap_values` which the xgboost_service writes. The agent_service
> is the CONSUMER; the xgboost_service is the PRODUCER and is the source
> of truth for feature names, score range, and SHAP sign convention.
>
> The cross-service contract lives in `AI-Integration/shared/schemas.py`
> which documents both Shape-A (parallel arrays) and xgboost list-of-objects
> SHAP formats. The agent's `score_explainer.py` handles both via
> `parse_shape_a` and `parse_xgboost_drivers`.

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
      routes.py                POST /chat; rate limiter; session lifecycle
    core/
      config.py                pydantic-settings Settings + singleton
      logging.py               stdlib logging wrapper
    models/
      schemas.py               ALL pydantic I/O types (tools return these)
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
        score_explainer.py     shape-A adapter + mock/db score providers
  tests/
    conftest.py                puts AI-Integration/ + agent_service/ on sys.path
    factories.py               mock SHAP blobs + mock_score_fixtures()
    test_guardrails.py
    test_agent_golden.py       end-to-end with a FakeLLM (no DB, no network)
    test_score_explainer.py
    test_transactions_tools.py live DB tests (gated by QREDI_TEST_DB=1)
  shared/  (sibling of agent_service, on sys.path via pytest.ini)
    __init__.py
    schemas.py                 ShapEnvelopeShapeA — the cross-service contract
```

> **Sibling: scoring system (xgboost_service).** This service *consumes* the
> `scores.shap_values` JSON blob that the `xgboost_service` *produces*. Its
> repo/docs live in the sibling `AI-Integration/xgboost_service/` directory
> (shared contract: `AI-Integration/shared/schemas.py`). To check its current
> status before touching the score path: look for `xgboost_service/` in the
> workspace root, and confirm with the team whether the scoring system has
> landed. Until it does, `score_provider == "mock"` is the only exercised
> path (see F17 in &sect;6).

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
The mock-based suite (23 tests) must stay green. 2 tests are skipped — they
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
1. `pytest -q` is green — the 23 mock tests pass. (Skipping the 2 live-DB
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
  mis-route). The LLM classifier is the fallback and overrides.
- **Score explainer shape-A contract.** `shared/schemas.ShapEnvelopeShapeA`
  enforces equal-length parallel arrays and `score_direction ==
  "higher_is_better"`. Adapter: `score_explainer.parse_shape_a`. Sign:
  positive ``shap`` pushes probability-of-default UP (hurts ACS score),
  negative ``shap`` pushes PD DOWN (helps score). This matches the
  xgboost model's native SHAP output. The agent also handles the
  xgboost list-of-objects format via `parse_xgboost_drivers`.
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
| `acs_score` | `Float` | 0-100, higher is better |
| `shap_values` | `JSON` | shape-A envelope per `shared/schemas.py` |
| `model_version` | `String(50)` | nullable |
| `created_at` | `DateTime` | score computation timestamp |

Columns **not** accessed: `id`, `risk_level`, `confidence_score`,
`prediction_label`, `top_features`, `rag_context`.

---

## 5. Settings reference (`app/core/config.py`)

| Setting | Default | Notes |
|---|---|---|
| `env` | `dev` | `auth_dep` refuses when != `dev` |
| `database_url` | `postgresql+asyncpg://agent_ro:...` | read-only DSN |
| `transactions_table` | `qris_transactions` | |
| `scores_table` | `scores` | |
| `analytics_transaction_type` | `PAYMENT` | PG enum label (uppercase); filters all txn tool queries |
| `llm_provider` | `deepseek` | `deepseek` \| `anthropic` \| `openai_compatible` |
| `llm_model` | `deepseek-chat` | |
| `deepseek_api_key` | `replace-me` | |
| `anthropic_api_key` | `None` | |
| `openai_compatible_api_key` | `None` | API key for OpenAI-compatible endpoint (e.g. OpenCode Zen) |
| `openai_compatible_base_url` | `None` | e.g. `https://opencode.ai/zen/v1` |
| `rate_limit_per_min` | `10` | slowapi, keyed by `X-User-Id` |
| `max_tokens_per_turn` | `1500` | |
| `statement_timeout_s` | `5` | per-connection PG setting |
| `max_regen_attempts` | `2` | guardrail regeneration retries |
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

## 7. TODO / known issues (deferred — pick these up next)

### P0-4 — ✅ DONE (see F17)
**Score-explainer failure handling.** `agent._call_score_explanation`
(`app/services/agent.py:174`) is now wrapped in resilient try/except
(matching `_pick_txn_tools`). A `ShapParseError` or DB error returns
`None` for `improve`/`metrics` intents (best-effort skip) and raises
`HTTPException(503)` for `score` intent. NULL or missing `shap_values`
raises a clear `ShapParseError`. Two golden tests cover both branches.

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
- Mock SHAP fixtures live in `tests/factories.py` (`SHAP_BLOB_A/B`,
  `SHAP_BLOB_BAD_LEN`, `SHAP_BLOB_BAD_DIR`, `mock_score_fixtures()`).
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

---

> §9 (LLM call shape) was folded into &sect;4 as the "LLM call shape" invariant
> bullet. The full rationale is there; this stub kept the old section anchor
> stable so external references don't break.