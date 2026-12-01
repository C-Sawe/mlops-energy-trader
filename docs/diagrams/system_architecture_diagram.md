# System Architecture Diagram

The layers of the system, the closed loop that is the project's contribution,
and how it is deployed. The activity diagram that used to live in this file is
now in [activity_diagram.md](activity_diagram.md).

## Layers and the closed loop

![System architecture: yfinance feeds DataOps ingestion, RLOps training, FastAPI serving and the React dashboard. The CT orchestrator reads serving telemetry and retrains on recent data, closing the loop.](../architecture.png)

Data flows left to right, from yfinance through ingestion, training and
serving to the dashboard. The green loop is the project's contribution: the
CT orchestrator replays the serving model every 5 minutes, retrains in the
background when its 30-day Sharpe ratio falls below 1.0, and hot-swaps a
candidate in only if it beats the current model on the same days. Paper
trading, the assistant, sign-in and operator controls sit on top of these
layers; the [class diagram](class_diagram.md) shows where each lives.

## Packages

| Package | Holds | Requirements |
|---|---|---|
| `dataops/` | Ingestion, feature processing, the PostgreSQL repository, the news feed | FR-01 to FR-05, DR-01 to DR-10 |
| `rlops/` | Trading environment, PPO agent, baselines, model registry | FR-06 to FR-09 |
| `orchestration/` | CT orchestrator, retrain worker, Sharpe evaluator, ingestion scheduler, paper trader | FR-13 to FR-17 |
| `serving/` | FastAPI app, inference with the fail-safe, operator controls, sign-in, assistant | FR-10 to FR-12, FR-18 to FR-23 |
| `execution/` | Alpaca paper client and order sizing | deviation (paper trading) |
| `frontend/` | React dashboard, hand-drawn SVG charts | FR-18 to FR-20, IR-07 |

Imports run one way: `serving/api.py` → `orchestration` → `serving/inference.py`
→ `rlops` → `dataops` (NFR-06, checked by `backend/.importlinter`).

## Deployment

```mermaid
flowchart LR
    U([Browser]) -->|HTTPS 443| CADDY

    subgraph VM["Single Linux VM (OCI, arm64) · Docker Compose"]
        CADDY["caddy<br/>TLS, gzip"] --> FE["frontend<br/>nginx: static React app,<br/>/api/ proxied"]
        FE -->|"/api/"| BE["backend<br/>FastAPI + CT loop +<br/>schedulers + paper trader"]
        BE --> DB[("postgres:16<br/>volume pgdata")]
        BE --> ML[("MLflow store and artifacts<br/>volume mlruns")]
        BK["backup<br/>daily pg_dump +<br/>mlruns snapshot"] --> DB
        BK --> ML
    end

    GH["GitHub Actions<br/>tests → build images →<br/>roll out over SSH"] -.->|on push to main| VM
    BE -.-> EXT[(yfinance, Alpaca,<br/>Groq, Google, GitHub)]
```

Every push to `main` runs the tests, builds the images and rolls them out.
Setup, secrets and restoring a backup are in
[`docs/DEPLOYMENT.md`](../DEPLOYMENT.md).
