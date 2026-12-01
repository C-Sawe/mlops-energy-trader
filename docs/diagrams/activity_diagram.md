# Activity Diagram

How the system makes a trading decision: one call to `POST /predict`. The
daily paper-trading cycle uses the same call, so its orders follow the same
rules. The fail-safe sits in the serving layer, not in the model, so promoting
a new model can never remove it (I5).

```mermaid
flowchart TD
    A([POST /predict<br/>positions and cash weight]) --> B{Signed-in session<br/>or bearer token?}
    B -- no --> B1[Return 401]
    B -- yes --> C{Payload valid?<br/>exactly the five tickers,<br/>weights in -1 to 1}
    C -- no --> C1[Return 422 with field errors<br/>NFR-08]
    C -- yes --> D[Load the latest normalised<br/>market state and VIX<br/>cached until a new bar arrives]
    D --> E{Operator has<br/>halted trading?}
    E -- yes --> F[Skip the model<br/>every ticker: LIQUIDATE<br/>reason: operator<br/>FR-23]
    E -- no --> G{VIX at or<br/>above 35?}
    G -- yes --> H[Skip the model<br/>every ticker: LIQUIDATE<br/>reason: vix<br/>FR-12]
    G -- no --> I{Active model<br/>loaded?}
    I -- no --> I1[Return 503]
    I -- yes --> J[Build the 46-value observation<br/>8 features x 5 stocks,<br/>positions, cash]
    J --> K[Model returns a target weight<br/>per stock]
    K --> L{Weight}
    L -- "above 0.5" --> L1[BUY]
    L -- "below -0.5" --> L2[SELL]
    L -- otherwise --> L3[HOLD]
    F & H & L1 & L2 & L3 --> M[Record each decision with its<br/>model version, VIX and<br/>fail-safe reason<br/>NFR-07, NFR-11]
    M --> N([Return the decisions,<br/>each with its decision_id])

    classDef stop fill:#fdecea,stroke:#c62828,color:#7f1d1d
    classDef safe fill:#fff4e0,stroke:#b26a00,color:#5c3700
    class B1,C1,I1 stop
    class F,H safe
```

## Decision points

| Check | Condition | Result |
|---|---|---|
| Authentication | No session and no valid bearer token | 401, nothing else runs |
| Validation | Missing or extra ticker, or a weight outside [-1, 1] | 422; malformed input is rejected, never crashes |
| Operator halt | `halt_trading` is on | Every decision is LIQUIDATE. Holds even if market data can't be read |
| Volatility fail-safe | VIX ≥ 35 | Every decision is LIQUIDATE; the model is never called |
| Action mapping | Target weight above 0.5 / below -0.5 / between | BUY / SELL / HOLD (FR-11) |

The halt is checked before VIX, so when both apply the decision names the
operator as the reason. Either way the decision is logged with the VIX value
at the time.
