# MLOps Continuous Training for an RL Energy-Trading Agent

A PPO reinforcement-learning agent trades five energy stocks (XOM, CVX, SHEL,
BP, NEE). A continuous-training (CT) loop around it watches the agent's
risk-adjusted performance, retrains it when performance decays, and swaps in
the new model only if it beats the old one on unseen data. Nobody has to step
in, and serving never stops.

> Final-year BSc Informatics and Computer Science project, Strathmore
> University. Caleb Kipchirchir (169391), supervised by Mr. Allan Vikiru.

**The contribution is the architecture, not the returns.** The agent trains
and is tested in simulation on daily prices. Simulation leaves out real
slippage, liquidity and tick-level effects, so no result here shows a
profitable strategy. What the project shows is a pipeline that notices its
own decay and recovers from it without breaking.

---

## How it works

![System architecture: yfinance feeds DataOps ingestion, RLOps training, FastAPI serving and the React dashboard. The CT orchestrator reads serving telemetry and retrains on recent data, closing the loop.](docs/architecture.png)

1. **Ingest:** every weekday at 21:30 UTC, the system fetches daily prices
   and VIX, adjusts them for splits and dividends, adds indicators
   (SMA-20, RSI-14) and z-scores them using only past data.
2. **Check:** every 5 minutes, the CT loop replays the active model over the
   last 30 trading days and computes its Sharpe ratio.
3. **Retrain:** if the Sharpe ratio falls below 1.0, a new candidate trains
   in a separate process while the current model keeps serving. Retraining
   waits when VIX is at crisis level or nothing has changed since the last
   attempt.
4. **Gate:** the candidate replaces the current model only if it scores a
   higher Sharpe ratio on the same window. Every candidate is logged,
   whether it is promoted or rejected.
5. **Serve:** `/predict` returns BUY, SELL, HOLD or LIQUIDATE per stock. A VIX
   fail-safe runs before the model is ever called and forces capital
   preservation.

Every decision traces back to the model version, training run, data window
and hyperparameters that produced it.

### Also included

- **Paper trading:** a daily cycle sends the agent's decisions to an Alpaca
  *paper* account. The live trading endpoint does not exist in the code.
- **Operator override:** an operator can halt trading, pause retraining or
  paper trading, or roll back to an earlier model. Each change is logged with
  who made it, when and why.
- **Sign-in:** email and password, Google or GitHub, limited to an email
  allowlist.
- **Pipeline assistant:** an AI chat (Groq) that answers questions about the
  pipeline using read-only database tools. Its charts come from the database,
  never from the model.
- **Market news:** headlines are shown for context only. An import rule
  stops any decision-making code from reading them.

## Dashboard

Screenshots from the deployed system.

### Overview

![Overview: pipeline status, active model, US market, last ingest, ingestion and fail-safe tiles; portfolio equity against buy and hold; rolling Sharpe; maximum drawdown; pipeline activity](docs/screenshots/overview.png)

The loop at a glance. The equity curve is the CT loop's replay of the serving
model over recent days next to buy-and-hold. It shows the loop working, not
a trading result (see [Results in brief](#results-in-brief)).

### Pipeline

![Pipeline: operator controls for trading halt, retraining pause and paper-trading pause; model rollback; rolling Sharpe against the 1.00 retrain threshold; cycle history](docs/screenshots/pipeline.png)

Operator controls (halt, pauses, rollback), the rolling Sharpe ratio against
the 1.0 retrain threshold, and how many candidates were promoted or held back.

### Decisions

![Decisions: the autonomous decision log with timestamp, ticker, raw weight, action, VIX and fail-safe columns](docs/screenshots/decisions.png)

Every action the agent took, traced to the model version, training run and
data window that produced it.

### Trading

![Trading: daily candles with paper fills, the Alpaca paper account, open positions and market news](docs/screenshots/trading.png)

Daily candles with paper fills, the Alpaca paper account and its open
positions, and market news for context (the agent never reads it). The paper
account trades simulated money, and a few weeks of paper P&L carry no
statistical weight.

If the backend can't be reached, the dashboard falls back to example data and
labels it clearly as such.

## Results in brief

Measured, with the full detail in the thesis (Chapter 5):

- **The CT loop works as designed.** It was observed detecting decay,
  retraining on its own and rejecting candidates that didn't beat the
  current model. On the deployed VM it paper-traded every weekday cycle
  checked (4–12 November 2026), with no missed or duplicate orders.
- **The learner itself has no proven edge.** Across 18 walk-forward windows
  and 10 seeds, no window's best result survives the deflated Sharpe ratio
  correction (0 of 18 above 0.5). The average seed trails buy-and-hold.
  A2C, SAC and TD3 do no better than PPO.
- **Serving performance:** 98–99% of `/predict` calls finish within 20 ms
  (NFR-01 met). No requests failed during retraining (NFR-03 met).
  Latency rises 3–28% while a retrain runs, against a 10% limit, so NFR-02
  is **not** met (an extra 0.3–1.5 ms).

## Quick start

Requires Python 3.12, Node 22 and Docker.

```bash
git clone https://github.com/C-Sawe/mlops-energy-trader.git
cd mlops-energy-trader

python3 -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt -c backend/constraints.txt  # always use the constraints
cp .env.example .env
docker compose up -d postgres

cd backend
python scripts/run_ingestion.py --start 2015-01-01 --end $(date +%F)   # backfill prices and VIX
uvicorn src.serving.api:app --port 8000     # API, CT loop and schedulers
# optional: python scripts/train_agent.py   # walk-forward seed study, logged to MLflow

cd ../frontend && npm install && npm run dev           # http://localhost:5173
```

You don't need to promote a model by hand. With no active model, the first CT
check trains one and promotes it (`POST /ct/evaluate` runs a check right away).

**Tests** need no network and no database:

```bash
cd backend && python -m pytest      # includes the import-layering contracts
cd frontend && npm test
```

### Configuration

Everything comes from environment variables (see `.env.example` and
`backend/src/config.py`). The ones you're most likely to change:

| Variable | Default | Purpose |
|---|---|---|
| `TARGET_SHARPE_THRESHOLD` | `1.0` | Rolling Sharpe below this triggers a retrain |
| `VIX_CRITICAL_THRESHOLD` | `35.0` | VIX at or above this forces capital preservation |
| `CT_EVALUATION_INTERVAL_SECONDS` | `300` | How often the CT loop checks the model |
| `INGESTION_TIME_UTC` | `21:30` | Daily fetch time (weekdays) |
| `PAPER_TRADING_ENABLED` | `false` | Daily Alpaca paper cycle (needs `ALPACA_API_KEY`/`ALPACA_SECRET_KEY`) |
| `PASSWORD_LOGIN`, `GOOGLE_CLIENT_ID`, `GITHUB_CLIENT_ID`, `ALLOWED_EMAILS`, `SESSION_SECRET` | off | Dashboard sign-in |
| `GROQ_API_KEY` | unset | Turns on the pipeline assistant |
| `SIMULATION_ENABLED` | `false` | Local sandbox that replays history through the pipeline |

### Deployment

The full stack (Postgres, the backend, the dashboard behind Caddy, and daily
backups) runs on one Linux VM under Docker Compose. GitHub Actions deploys
it on every push to `main`. Setup, secrets, the first-deploy bootstrap and
restoring from backup are covered in
[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## Repository layout

```
backend/
  src/dataops/        ingestion, features, Postgres repository, news feed
  src/rlops/          Gymnasium trading environment, PPO agent, baselines, MLflow registry
  src/orchestration/  CT orchestrator, Sharpe evaluator, schedulers, paper trader
  src/serving/        FastAPI app, inference + VIX fail-safe, sign-in, assistant, operator controls
  src/execution/      Alpaca paper broker, order sizing
  src/simulation/     sandboxed replay of the pipeline (local demo only)
  scripts/            ingestion, training, baselines, statistical analyses, NFR measurements
  tests/
frontend/             React dashboard, hand-drawn SVG charts, no UI framework
deploy/               production Compose file, Caddyfile, backup script
docs/                 deployment guide, UML diagrams
.github/workflows/    CI (tests) and deploy
```

Dependencies only flow one way: the FastAPI app (`serving/api.py`) →
`orchestration` → inference (`serving/inference.py`) → `rlops` → `dataops`.
`backend/.importlinter` enforces this, and the test suite checks it.

## Design notes

- **No look-ahead.** Rolling windows look only backward. Each evaluation
  window starts strictly after its training window ends, and a database
  CHECK constraint enforces this too. Gaps are forward-filled and flagged,
  never back-filled.
- **The reward penalises *new* drawdown,** not the drawdown level. That way
  the agent isn't billed again and again for one past loss.
- **The VIX fail-safe lives in the serving layer,** not in the model, so a
  model promotion can't remove it.
- **Training runs on the CPU.** For this 14.7K-parameter network, the CPU
  benchmarked about 12× faster than Apple MPS.
- **Our own environment instead of FinRL.** FinRL's reward has no override
  hook and its actions are share counts. A cross-check matched its
  accounting to within $0.0001 on a $100K portfolio
  (`scripts/finrl_crosscheck.py`).

<details>
<summary><b>Requirement traceability</b> (requirement → code → test)</summary>

| Requirement | Implementation | Test |
|---|---|---|
| FR-01 | `ingestion.fetch_market_data`; `ingestion_scheduler` runs it daily | *(live, manual)* |
| FR-01 (gaps) | `ingestion_scheduler._fetch_start` anchors the window to the last stored bar | `test_ingestion_tick_backfills_a_gap_longer_than_its_window` |
| FR-02 | `processing.impute_missing`, `adjust_corporate_actions` | `test_missing_rows_are_forward_filled_and_flagged` |
| FR-03 | `processing.compute_indicators`, `attach_vix` | `test_sma_matches_manual_calculation`, `test_rsi_bounded_and_correct_on_monotonic_series` |
| FR-04 | `processing.normalize_rolling` | `test_zscore_uses_only_backward_looking_window` |
| FR-05 | `repository.MarketRepository.persist` | `test_persist_and_reload_roundtrip` |
| FR-06 | `rlops.environment.TradingEnvironment` | `test_conforms_to_gymnasium_api`, `test_observation_and_action_space_shapes` |
| FR-07 | `TradingEnvironment._reward` (drawdown increment); `PPOAgent.train` | `test_drawdown_penalty_applies_to_increment_not_level`, `test_agent_trains_without_error` |
| FR-08 | `ModelRegistry.log_run` | `test_log_run_records_hyperparameters_in_mlflow` |
| FR-09 | `ModelRegistry.register_version` | `test_register_version_links_to_its_run` |
| FR-10 | `serving.api.predict` | `test_predict_succeeds_with_an_active_model_and_normal_vix` |
| FR-11 | `InferenceService._discretize` | `test_discretize_maps_weight_to_action_at_configured_thresholds` |
| FR-12 | `InferenceService.predict` (fail-safe before inference) | `test_failsafe_triggers_above_vix_threshold` |
| FR-13 | `CTOrchestrator.evaluate` (30-day Sharpe via `evaluator.sharpe_ratio`) | `test_evaluate_persists_snapshots_and_computes_rolling_sharpe` |
| FR-14 | `CTOrchestrator.evaluate` → `_trigger_retrain` | `test_evaluate_triggers_retrain_when_no_incumbent` |
| FR-15 | retrain in a child process (`orchestration/retrain_worker.py`) | `test_evaluate_is_non_blocking`, `test_subprocess_retrain_promotes_end_to_end` |
| FR-16 | `InferenceService.reload` | `test_reload_picks_up_a_newly_promoted_version` |
| FR-17 | promote-or-retain gate in `_retrain_and_maybe_promote`; every candidate logged | `test_retrain_retains_incumbent_when_candidate_does_not_beat_it` |
| FR-18 | `list_snapshots` → `/telemetry`; buy-and-hold benchmark on the same window | `test_telemetry_returns_recorded_snapshots`, `test_evaluate_persists_a_buy_and_hold_benchmark_on_the_same_window` |
| FR-19 | `list_decisions` → `/decisions` | `test_decisions_endpoint_paginates` |
| FR-20 | `CTOrchestrator.status` → `/ct-status`; `pipeline_event` → `/events` → `Activity.jsx` | `test_ct_status_reflects_active_version`, `test_pipeline_events.py`, `Activity.test.jsx` |
| FR-21 | `src/serving/auth.py` (password, Google, GitHub), `api._verify_token`, `frontend/src/Auth.jsx` | `test_allowlisted_sign_in_opens_the_api_until_sign_out`, `test_correct_password_signs_in_until_sign_out`, `Auth.test.jsx` |
| FR-22 | allowlist re-checked per request (`auth.current_user`); accounts only via `scripts/create_dashboard_user.py` | `test_removing_an_email_from_the_allowlist_revokes_its_session`, `test_an_account_not_on_the_allowlist_cannot_sign_in`, `test_create_dashboard_user_script` |
| FR-23 | `src/serving/oversight.py`, halt in `InferenceService.predict`, pause in `_trigger_retrain`, `CTOrchestrator.rollback`, `/oversight`, `Oversight.jsx` | `test_oversight.py`, `test_cycle_skips_without_trading_while_an_operator_has_paused_it` |
| DR-02 | `ingestion._flatten_single_symbol` refuses a multi-symbol frame | `test_batched_multiindex_is_rejected_not_merged` |
| DR-03 | `processing.adjust_corporate_actions` | `test_corporate_action_adjustment_preserves_ratios` |
| DR-04 | `is_imputed` column | `test_imputation_flag_survives_persistence` |
| DR-05 | composite key on `market_observation` | `test_reingestion_is_idempotent_not_duplicating` |
| DR-06 | `partition_chronological`, `ck_eval_after_train` | `test_partition_rejects_overlapping_windows`, `test_model_run_rejects_evaluation_overlapping_training` |
| DR-07 | backward-looking `rolling()`; observation built from past data only | `test_zscore_uses_only_backward_looking_window`, `test_observation_contains_no_future_information` |
| DR-08 | `ModelRegistry.log_run` → `model_run` partition columns | `test_log_run_persists_exact_partition_boundaries` |
| IR-01 / IR-02 | `_fetch_one` backoff; `strict=True` aborts the whole batch | *(live, manual)* |
| IR-07 | `App.jsx` example-data and stale fallbacks | `App.render.test.jsx` |
| NFR-01 | `InferenceService` caches the normalised frame | `test_second_predict_reuses_the_cached_frame`; measured by `scripts/nfr_reliability_check.py` |
| NFR-02 / NFR-03 | training out of the serving process | measured by `scripts/nfr_reliability_check.py` |
| NFR-04 | `restart: unless-stopped`; state only in volumes | measured by `scripts/measure_nfr04_cold.py` |
| NFR-05 | crash in a retrain leaves the incumbent serving | `test_retrain_survives_a_genuine_crash_and_leaves_incumbent_active` |
| NFR-06 | `backend/.importlinter` layer and forbidden-import contracts | `test_no_circular_dependencies_between_packages` |
| NFR-07 | `trading_decision → model_version → model_run`; `model_run.trigger_reason` | `test_decision_traces_back_to_run_and_partition`, `test_list_decisions_includes_run_and_partition` |
| NFR-08 | `PredictRequest` validation | `test_predict_rejects_positions_missing_a_ticker` |
| NFR-10 | `DatabaseConfig.__repr__` masks the password; deploy writes `.env` from GitHub secrets | — |
| NFR-11 | fail-safe decisions logged with their VIX | `test_failsafe_decision_is_logged_with_its_trigger_value` |
| NFR-12 | scrypt hashes, identical failure responses, per-email throttle, cookie flags | `test_password_hash_is_salted_and_verifies_only_the_right_password`, `test_failed_password_logins_look_the_same`, `test_repeated_failures_are_throttled_even_for_the_right_password` |
| — (no FR) | pipeline assistant `src/serving/assistant.py`; market news `src/dataops/news.py`; simulation `src/simulation/` | `test_assistant.py`, `test_news.py`, `test_simulation.py` |

</details>

## Diagrams and references

UML diagrams: [use case](docs/diagrams/use_case_diagram.md),
[class](docs/diagrams/class_diagram.md),
[sequence: one CT cycle](docs/diagrams/sequence_diagram.md),
[activity: one trading decision](docs/diagrams/activity_diagram.md),
[system architecture and deployment](docs/diagrams/system_architecture_diagram.md).

- Bailey & López de Prado (2014). *The Deflated Sharpe Ratio.* Journal of Portfolio Management.
- Espiga-Fernández et al. (2024). *A Systematic Approach to Portfolio Optimization.* Algorithms, 17(12).
- Kreuzberger et al. (2023). *MLOps: Overview, Definition, and Architecture.* IEEE Access.
- Li et al. (2021). *FinRL-Podracer: High Performance and Scalable DRL for Quantitative Finance.* ACM.
- Meng & Chen (2026). *AI-Driven Alpha Decay.* arXiv:2605.23905.
- Xia et al. (2026). *Agentic Trading: When LLM Agents Meet Financial Markets.* arXiv:2605.19337.

---

*Submitted in partial fulfilment of the requirements for the BSc in
Informatics and Computer Science, Strathmore University, School of Computing
and Engineering Sciences.*
