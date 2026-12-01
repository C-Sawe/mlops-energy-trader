# Sequence Diagram

One continuous-training cycle, from the scheduled check to a promotion or a
rejection. `/predict` keeps answering from the current model the whole time
(FR-15, NFR-03): training runs in a separate process, and the only moment the
two touch is the hot swap under `InferenceService`'s lock.

```mermaid
sequenceDiagram
    autonumber
    participant S as Scheduler<br/>(every 300 s)
    participant O as CTOrchestrator
    participant R as MarketRepository
    participant E as TradingEnvironment
    participant W as Child process<br/>(retrain_worker)
    participant M as ModelRegistry<br/>(MLflow)
    participant I as InferenceService

    S->>O: evaluate(as_of)
    activate O
    alt no model is serving yet
        O->>O: _trigger_retrain("ct_bootstrap")
        Note right of O: any first candidate clears the gate
    else a model is serving
        O->>R: load_partition(recent window)
        O->>E: replay the serving model
        O->>E: replay buy-and-hold on the same window
        O->>R: record_snapshot() for each new day (FR-18)
        O->>O: Sharpe of the last 30 trading days (FR-13)
        alt Sharpe ≥ 1.0
            O->>R: event "evaluation", model kept serving
        else Sharpe < 1.0 and VIX ≥ 35
            O->>R: event "retrain_deferred" (volatility)
        else Sharpe < 1.0 and same model, same last bar as the last decision
            O->>R: event "retrain_deferred" (no new data)
        else Sharpe < 1.0, otherwise
            O->>O: _trigger_retrain("ct_decay") (FR-14)
        end
    end
    deactivate O

    Note over O: _trigger_retrain: if an operator has paused retraining,<br/>record "retrain_deferred" and stop (FR-23)

    O->>R: event "retrain_started"
    activate O
    O->>W: train_and_evaluate_candidate(...) in a spawned process
    activate W
    W->>R: load train and evaluation partitions<br/>(evaluation strictly after training, DR-06)
    W->>W: train a PPO candidate on the CPU
    W->>E: evaluate the candidate on the trigger's 30 trading days
    W-->>O: candidate Sharpe, metrics, artifact
    deactivate W
    O->>E: evaluate the serving model on the same 30 days

    alt candidate wins, but retraining was paused meanwhile
        O->>M: log_run(status = WITHHELD)
        O->>R: event "candidate_withheld"
    else candidate Sharpe > serving model's Sharpe (FR-17)
        O->>M: log_run(status = COMPLETED)
        O->>M: register_version()
        O->>R: promote_version()
        O->>I: reload() — hot swap under the lock (FR-16)
        O->>R: event "candidate_promoted"
    else candidate does not win
        O->>M: log_run(status = REJECTED)
        O->>R: event "candidate_rejected"
        Note right of O: the serving model stays active
    end
    deactivate O

    Note over O,I: If training crashes, the error is logged and recorded as<br/>"retrain_failed", and the serving model keeps serving (NFR-05)
```

## Points the diagram shows

- **The gate compares like with like.** Both models are scored on the same 30
  trading days that triggered the retrain. Every candidate is logged with its
  data partition and trigger, whether promoted or not (NFR-07).
- **Retraining doesn't run when it would be pointless or unsafe.** It waits
  while VIX is at or above 35, while nothing has changed since the last
  decision (otherwise the same deterministic candidate is trained again every
  5 minutes), and while an operator has paused it.
- **Training runs out of process.** The child is started with `spawn`, never
  `fork`. The FR-17 decision, `log_run` and promotion stay in the serving
  process.
