# Class Diagram

The main classes in `backend/src`, grouped by package, with the methods other
code calls. Modules that are plain functions rather than classes are shown
with the `«module»` stereotype. Dependencies point one way only (NFR-06), in
this order: `serving/api.py` (the FastAPI app, which wires everything up) →
`orchestration` → `serving/inference.py` → `rlops` → `dataops`. `execution`
never imports `serving` or `orchestration`, and no decision-making code
imports the news feed. `backend/.importlinter` checks all of this.

## 1. The continuous-training loop

```mermaid
classDiagram
    direction TB
    class CTOrchestrator {
        +status CTStatus
        +evaluate(as_of, source) CTStatus
        +rollback(version_id) str
        -_trigger_retrain(as_of, reason, ...)
        -_retrain_and_maybe_promote(...)
    }
    class CTStatus {
        <<enumeration>>
        SERVING
        EVALUATING
        RETRAINING
    }
    class retrain_worker {
        <<module>>
        +train_and_evaluate_candidate(...) dict
    }
    class evaluator {
        <<module>>
        +sharpe_ratio(returns) float
        +max_drawdown(equity) float
        +deflated_sharpe_ratio(...) float
    }
    class InferenceService {
        +controls OperatorControls
        +predict(positions, cash_weight) dict
        +reload() str
        +invalidate_cache()
        +active_version_id() str
        -_discretize(weight) str
        -_failsafe_decisions() list
    }
    class OperatorControls {
        +is_on(name) bool
        +get(name) dict
        +set(name, enabled, reason, set_by)
    }
    class ModelRegistry {
        +log_run(agent, partition, metrics, status, trigger_reason) str
        +register_version(run_id, artifact_uri) str
    }
    class RLAgent {
        +train(total_timesteps) RLAgent
        +predict(observation) ndarray
        +evaluate(env) dict
        +save(path)
        +load(path) RLAgent
    }
    class PPOAgent
    class TradingEnvironment {
        +reset(seed, options)
        +step(action)
        +current_weights() ndarray
        -_rebalance(target_weights)
        -_reward(step_return, equity) float
    }
    class MarketRepository {
        +load_partition(start, end, tickers) DataFrame
        +record_decision(...) str
        +record_snapshot(...)
        +get_active_version() dict
        +promote_version(version_id)
        +get_controls() list
        +set_control(name, enabled, reason, set_by)
        +record_event(...)
    }

    CTOrchestrator --> CTStatus
    CTOrchestrator ..> evaluator : 30-day Sharpe (FR-13)
    CTOrchestrator ..> retrain_worker : spawned process (FR-14, FR-15)
    CTOrchestrator --> ModelRegistry : logs every candidate (FR-08)
    CTOrchestrator --> InferenceService : reload() after promotion (FR-16)
    InferenceService *-- OperatorControls : owns (I5, FR-23)
    retrain_worker ..> PPOAgent : trains
    retrain_worker ..> TradingEnvironment : evaluates
    RLAgent <|-- PPOAgent
    InferenceService ..> PPOAgent : loads the active model
    ModelRegistry ..> RLAgent : saves the artifact (FR-09)
    CTOrchestrator --> MarketRepository
    InferenceService --> MarketRepository
    ModelRegistry --> MarketRepository
```

## 2. Data, paper trading and the assistant

```mermaid
classDiagram
    direction TB
    class IngestionState {
        +status IngestionStatus
        +run(repo, tickers, window_days, end, source) int
    }
    class ingestion {
        <<module>>
        +fetch_market_data(tickers, start, end) IngestionResult
    }
    class processing {
        <<module>>
        +build_feature_frame(raw, vix) DataFrame
        +normalize_rolling(df, window) DataFrame
        +partition_chronological(df, ...)
        +walk_forward_splits(...)
    }
    class MarketRepository {
        +persist(df) int
        +latest_ingest_info() dict
        +list_decisions(page, page_size) dict
        +get_cycle_stats(since) dict
        +record_paper_cycle(...)
    }
    class PaperTrader {
        +run_cycle(broker, now, source) str
        +sync(broker, now)
    }
    class InferenceService {
        +predict(positions, cash_weight) dict
    }
    class AlpacaBroker {
        +get_account() dict
        +get_positions() list
        +submit_notional_order(ticker, side, notional) dict
        +close_position(ticker) dict
    }
    class rebalance {
        <<module>>
        +plan_rebalance(...) list~OrderIntent~
        +liquidate_all(holdings) list~OrderIntent~
    }
    class PipelineTools {
        +run(name, args) ToolOutcome
    }
    class NewsFeed {
        +headlines(ticker, days, limit) list
    }

    IngestionState ..> ingestion : fetch (FR-01)
    IngestionState ..> processing : features (FR-02 to FR-04)
    IngestionState --> MarketRepository : persist (FR-05)
    PaperTrader --> InferenceService : predict() with real weights
    PaperTrader ..> rebalance : weights to long-only orders
    PaperTrader ..> AlpacaBroker : paper orders
    PaperTrader --> MarketRepository : one cycle per signal date
    PipelineTools --> MarketRepository : read only
    PipelineTools ..> NewsFeed : headlines
```

## Classes

| Class | Package | Responsibility |
|---|---|---|
| `MarketRepository` | dataops | The only class that talks to PostgreSQL: market data, decisions, snapshots, model versions, operator controls, pipeline events, paper orders |
| `ingestion`, `processing` | dataops | Fetch from yfinance; adjust, forward-fill, add SMA-20 / RSI-14 / VIX, z-score with backward-looking windows; split train and evaluation chronologically |
| `NewsFeed` | dataops | Alpaca headlines for the dashboard and assistant. An import contract stops decision-making code from importing it |
| `TradingEnvironment` | rlops | Gymnasium MDP: continuous target weights in [-1, 1], transaction costs, reward that penalises *new* drawdown |
| `RLAgent`, `PPOAgent` | rlops | Stable Baselines3 PPO on the CPU: train, predict, evaluate, save, load |
| `ModelRegistry` | rlops | Logs every run to MLflow and `model_run` with its exact data partition; registers versions |
| `CTOrchestrator` | orchestration | The CT loop: replay, Sharpe check, deferrals, background retrain, acceptance gate, promotion, rollback |
| `retrain_worker` | orchestration | The CPU-heavy part of a retrain, run in a `spawn`ed child process so serving keeps its speed |
| `IngestionState` | orchestration | Runs the daily ingestion tick and reports its status to the dashboard |
| `PaperTrader` | orchestration | Daily paper cycle: predict with the account's real weights, size long-only orders, send to Alpaca; once per signal date |
| `InferenceService` | serving | `/predict`: operator halt and VIX fail-safe before any model call, weight-to-action mapping, hot reload under a lock |
| `OperatorControls` | serving | The three switches (halt trading, pause retraining, pause paper trading), stored in the database first |
| `PipelineTools` | serving | The assistant's read-only tools; their rows are what the charts draw |
| `AlpacaBroker`, `rebalance` | execution | Thin client for Alpaca's *paper* API (fixed URL) and the pure order-sizing maths |
