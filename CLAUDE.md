# BlackRock HackKnight 2026 — BLACK $NAPE

## What this project is
Algorithmic trading agent for BlackRock HackKnight at IIT Delhi 2026. We simulate a full trading day (390 ticks, 1-min bars) across 50 **synthetic/futuristic** tickers. Goal: maximise Sharpe ratio without breaching two hard constraints that disqualify the team.

## Hard constraints (disqualifying if breached)
- **TC004**: max 30 holdings at any tick (we cap at 28 internally)
- **TC005**: total session turnover ≤ 30% of avg portfolio value (we cap at 28% internally)
  - Turnover formula: `sum(|buy_val| + |sell_val|) / avg_portfolio_value` — **both legs count**

## Scoring
- Primary: Sharpe ratio = `mean(tick_returns) / std(tick_returns)`, R_f = 0
- Bonus tests: TC007 (index rebalance pre-position), TC009 (fundamentals/ESG usage)

## Key files
| File | Purpose |
|---|---|
| `agent_candidate.py` | Main agent — **do not rename**, hackathon convention |
| `optimizer.py` | MVO via cvxpy (starter version — tune gamma/weights at end) |
| `nlp_signal.py` | NLTK VADER sentiment + LLM call gating |
| `corporate_actions.json` | 11 CA events (5 with known ticks, 6 live on event day) |
| `fundamentals.json` | 50-ticker ESG scores + sector data |
| `initial_portfolio.json` | $10M cash, no holdings |
| `market_feed_sample.json` | 30-tick sample for local testing |
| `validate_solution.py` | BlackRock's official scoring script |

## Running locally (no token needed)
```bash
python agent_candidate.py --feed market_feed_sample.json
```
Reads `TEAM_TOKEN` / `LLM_HOST` from `.env` automatically. Token is optional for local runs — LLM calls are silently skipped.

## Universe structure (synthetic, NOT real-world)
- 50 tickers: TECH (A001–A010), FINANCE (B001–B010), HEALTHCARE (C001–C010), ENERGY (D001–D010), CONSUMER (E001–E010)
- 390 ticks = 1 full trading day (09:30–16:00, 1-min bars, date: 2026-03-14)
- Tick volatility: TECH ~22 bps, ENERGY ~20 bps, FINANCE ~18 bps, CONSUMER ~17 bps, HEALTHCARE ~15 bps
- **Do NOT apply real-world market correlations** — each ticker moves on its own synthetic dynamics
- **ENERGY sector (D001–D010) ALL have ESG ≥ 65** — they get systematic weight discounts (0.30–0.55×)

## Corporate Actions — the primary alpha source
### Known-tick (in-sample — we can pre-position)
| CA | Ticker | Tick | Type | Impact | Agent action |
|---|---|---|---|---|---|
| CA004 | D002 | 0 | STOCK_SPLIT 3:1 | 0 | Rescale price history, don't sell |
| CA008 | C002 | 22 | EARNINGS_SURPRISE +6.2% | +6.2% | Pre-buy ticks 17–27, signal +0.040 |
| CA009 | D007 | 67 | DIVIDEND_DECLARATION $0.85 | +1.8% | Pre-buy ticks 45–66, signal +0.015, ESG bypassed |
| CA010 | E004 | 240 | MANAGEMENT_CHANGE (CFO exit) | -4.7% | Exit by tick 230, ramp signal -0.042 from tick 215 |
| CA011 | A009 | 325 | REGULATORY_FINE $210M | -5.5% | Exit by tick 310, ramp signal -0.050 from tick 300 |

### Live (unknown tick — revealed on event day)
| CA | Ticker | Type | ESG | Strategy |
|---|---|---|---|---|
| CA001 | A001 | EARNINGS_SURPRISE | 5 | BUY on trigger (base signal +0.025) |
| CA002 | B003 | DIVIDEND_DECLARATION | 41 | BUY before ex-date (LLM for timing) |
| CA003 | C005 | MANAGEMENT_CHANGE | 25 | EXIT on trigger (base signal -0.020) |
| CA005 | E007 | MA_RUMOUR | 49 | **TC006**: cap weight at 5% once fired |
| CA006 | B008 | REGULATORY_FINE | 43 | EXIT on trigger (base signal -0.030) |
| CA007 | A005,B001 | INDEX_REBALANCE | 9,44 | Pre-position tick 340+, signal +0.022 |

## Architecture decisions
- **Optimizer gets `turnover_budget=1.0`** (finds globally optimal weights unconstrained). Real turnover enforced in `weights_to_orders()`. This prevents infeasible problem when starting from 0 holdings.
- **Turnover budget phases**:
  - Phase 1 (turnover < 18%): 4.5%/tick — initial deployment over ~4 ticks
  - Phase 2 CA tick: 2.5%/tick — react to events
  - Phase 2 normal: 0.5%/tick — drift correction only
  - 10% reserved for 6 live CA event reactions
- **EWMA** lambda=0.94 per tick (half-life ~11 ticks), combined with reduced momentum: `ewma + 0.15×mom10 + 0.08×mom5`
- **ESG dampening bypassed** for any ticker with an active CA buy signal in its window

## LLM quota strategy
- Total: 60 calls. Target: ≤15 used.
- Call on: tick 1 startup, live CA events where NLTK confidence is low, every 60 ticks if >20 remaining, volume spikes if >25 remaining
- NLTK VADER handles deterministic CA types (EARNINGS, FINE, MGMT_CHANGE, INDEX_REBALANCE, STOCK_SPLIT) — no LLM needed
- LLM only for: MA_RUMOUR (credibility?), DIVIDEND_DECLARATION (ex-date timing?)

## Environment
- Python 3.13, Windows (teammate also on Linux — both use `.venv` from `requirements.txt`)
- Key deps: `cvxpy`, `numpy`, `pandas`, `httpx`, `nltk`
- Token in `.env` (gitignored). Template in `.env.example`.
- NLTK data: vader_lexicon, punkt_tab, stopwords

## Output files (gitignored, generated at runtime)
`orders_log.json`, `portfolio_snapshots.json`, `llm_call_log.json`, `results.json`
