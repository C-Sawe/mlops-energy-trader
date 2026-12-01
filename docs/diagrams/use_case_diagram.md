# Use Case Diagram

Who uses the system and what it does for them. The operator works through the
dashboard; everything the Scheduler starts runs without a person.

```mermaid
flowchart LR
    OP(["👤 Operator<br/>(quantitative analyst)"])
    SCH(["⏱ Scheduler<br/>(in the backend)"])

    subgraph SYS["MLOps continuous-training platform"]
        direction LR
        subgraph DASH["Through the dashboard"]
            direction TB
            UC_SIGN(["Sign in"])
            UC_ASK(["Ask the pipeline assistant"])
            UC_CTX(["View market context<br/>(prices, paper fills, headlines)"])
            UC_PERF(["Monitor portfolio performance"])
            UC_STATUS(["Monitor pipeline status and activity"])
            UC_PROV(["Inspect a decision's provenance"])
            UC_OVR(["Override the loop: halt trading,<br/>pause retraining or paper trading,<br/>roll back a model"])
            UC_FORCE(["Request an evaluation now"])
        end
        subgraph AUTO["Started by the Scheduler"]
            direction TB
            UC_EVAL(["Evaluate the serving model"])
            UC_RETRAIN(["Retrain a candidate"])
            UC_GATE(["Apply the acceptance gate"])
            UC_ING(["Ingest market data"])
            UC_PAPER(["Run the paper-trading cycle"])
            UC_EXEC(["Make a trading decision"])
            UC_FS(["Apply the fail-safe"])
        end
    end

    subgraph EXT["External systems"]
        direction TB
        IDP(["Identity provider<br/>(Google, GitHub)"])
        LLM(["Language model (Groq)"])
        ALP(["Alpaca<br/>(paper broker, news)"])
        MD(["Market data (yfinance)"])
    end

    OP --- DASH
    SCH --- AUTO

    UC_FORCE -. "«include»" .-> UC_EVAL
    UC_RETRAIN -. "«extend»: Sharpe below 1.0,<br/>VIX below 35, new data, not paused" .-> UC_EVAL
    UC_RETRAIN -. "«include»" .-> UC_GATE
    UC_PAPER -. "«include»" .-> UC_EXEC
    UC_EXEC -. "«include»" .-> UC_FS

    UC_SIGN --- IDP
    UC_ASK --- LLM
    UC_CTX --- ALP
    UC_PAPER --- ALP
    UC_ING --- MD
```

## Actors

| Actor | Role |
|---|---|
| **Operator** | Signs in to the dashboard (allowlisted email only) and watches, questions or overrides the loop |
| **Scheduler** | Background tasks in the backend: ingestion on weekdays at 21:30 UTC, a model check every 5 minutes, the paper cycle at 22:00 UTC |
| **Market data (yfinance)** | Daily OHLCV for XOM, CVX, SHEL, BP and NEE, plus the VIX |
| **Alpaca** | Paper-trading account (simulated money; no live endpoint exists in the code) and the news feed |
| **Identity provider** | Google or GitHub sign-in; email and password is the third option |
| **Language model (Groq)** | Writes the assistant's answers from read-only database tools |

## Use cases

| Use case | Requirement | What happens |
|---|---|---|
| Sign in | FR-21, FR-22, NFR-12 | Password, Google or GitHub; the email must be on the allowlist, checked on every request |
| Monitor portfolio performance | FR-18 | Equity against buy-and-hold, rolling Sharpe, maximum drawdown |
| Monitor pipeline status and activity | FR-20 | Serving / evaluating / retraining, plus a timeline of what the loop did |
| Inspect a decision's provenance | FR-19, NFR-07 | Each decision traced to its model version, training run and data window |
| View market context | none | Candles with paper fills, the paper account and headlines; the agent never reads the news |
| Ask the pipeline assistant | none | Questions answered from read-only tools; charts come from the database |
| Request an evaluation now | FR-13 | The same check the Scheduler runs, started by hand |
| Override the loop | FR-23 | Halt trading, pause retraining or paper trading, or roll back to a model that served before; each recorded with who, when and why |
| Ingest market data | FR-01 to FR-05 | Fetch, adjust, forward-fill, add indicators, z-score, store |
| Evaluate the serving model | FR-13 | Replay the serving model over the last 30 trading days and compute its Sharpe ratio |
| Retrain a candidate | FR-14, FR-15 | Train in a separate process while the current model keeps serving |
| Apply the acceptance gate | FR-16, FR-17 | Promote and hot-swap only if the candidate beats the current model on the same window |
| Run the paper-trading cycle | none (deviation) | Turn the day's decisions into Alpaca paper orders, long-only, once per signal date |
| Make a trading decision | FR-10, FR-11 | Target weight per stock mapped to BUY, SELL or HOLD |
| Apply the fail-safe | FR-12, FR-23, NFR-11 | An operator halt or VIX at 35 or above turns every decision into LIQUIDATE |
