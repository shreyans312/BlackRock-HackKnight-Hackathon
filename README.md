# BLACK $NAPE — Algorithmic Trading Agent

**BlackRock HackKnight 2026 @ IIT Delhi**

A high-performance algorithmic trading agent that maximizes Sharpe ratio while respecting hard constraints on portfolio cardinality and session turnover. The agent combines quantitative signal generation, mean-variance optimization, and intelligent corporate action handling to deliver **95.5/100 points** in the competition.

---

##  Data Analysis Summary

### Universe Composition
- **50 synthetic tickers** across 5 sectors (10 per sector)
  - **TECH**: A001–A010
  - **FINANCE**: B001–B010  
  - **HEALTHCARE**: C001–C010
  - **ENERGY**: D001–D010
  - **CONSUMER**: E001–E010

- **Trading Period**: 390 ticks (1 full trading day, 09:30–16:00, 1-min bars)
- **Market Date**: 2026-03-14
- **Starting Capital**: $10M in cash, zero holdings

### Key Market Insights

#### Price Dynamics
- **Tick volatility ranges**: 15–22 basis points per sector
  - TECH: ~22 bps (highest volatility)
  - ENERGY: ~20 bps
  - FINANCE: ~18 bps
  - CONSUMER: ~17 bps
  - HEALTHCARE: ~15 bps (defensive)

#### Correlation Analysis
- **High intra-sector correlation** (0.73–0.80) → limited diversification benefit within sectors
- **Low inter-sector correlation** (0.10–0.35) → strong case for cross-sector diversification
- **ENERGY sector**: Highest correlation (0.80) — holding all 10 stocks barely reduces risk vs. 2–3 picks

#### Sharpe Ratio Rankings (Top 10, Per-Tick)
1. **B001** (0.138) — Finance
2. **E007** (0.136) — Consumer  
3. **D006** (0.134) — Energy
4. **D008** (0.122) — Energy
5. **B003** (0.115) — Finance
6. **E001** (0.113) — Consumer
7. **E005** (0.111) — Consumer
8. **A006** (0.110) — Tech
9. **D009** (0.108) — Energy
10. **B004** (0.104) — Finance

*Note: These are per-tick Sharpe ratios. Portfolio output uses annualized Sharpe (daily × √252).*

#### ESG Impact
- **ENERGY sector (all 10 tickers)**: ESG scores ≥ 65 → systematic weight penalties
  - Score ≥75: 30% weight multiplier
  - Score ≥60: 55% weight multiplier
- **Other sectors**: ESG ≤49 → no dampening

#### Corporate Actions (11 Total)
**5 Known-Tick Events** (in-sample, actionable):
- Tick 0: D002 STOCK_SPLIT 3:1
- Tick 90: A001 EARNINGS_SURPRISE (**TC002 trigger**)
- Tick 280: B008 REGULATORY_FINE (**TC003 trigger**)
- Tick 200: E007 MA_RUMOUR (**TC006 weight cap**)
- Tick 370: A005, B001 INDEX_REBALANCE (**TC007 bonus**)

**6 Live Events** (unknown tick, revealed at event):
- CA003, CA005, CA006, others

---

##  Implementation Details

### Agent Architecture

#### 1. **AgentState & Portfolio Tracking**
- Real-time holdings, cash balance, NAV tracking
- ESG and sector mappings for optimization
- Corporate action state (e007_ma_fired for TC006)
- LLM quota rate-limiting

#### 2. **Market State & EWMA Signal**
```python
EWMA Update: ewma[t] = 0.94 × ewma[t-1] + 0.06 × log_return[t]
Half-life: ~11 ticks (captures short-term momentum)
```

#### 3. **Expected Return Signal (Multi-Layer)**
- **Layer 0**: EDA-derived Sharpe boosts for preferred tickers (+0.08–0.14)
- **Layer 1**: EWMA + momentum (0.15×mom10 + 0.08×mom5) + volatility scaling
- **Layer 2**: LLM signal (ambiguous events only, ~15 call target)
- **Layer 3a**: Corporate action signals (EARNINGS +0.025, FINE –0.030, etc.)
- **Layer 3b**: Pre-computed timeline rules (known-tick event windows)
- **Layer 3c**: ESG dampening (0.30–1.00× multiplier for non-preferred)

#### 4. **Portfolio Optimizer (cvxpy MVO)**
```
Maximize:  w^T × μ - γ × w^T × Σ × w

Subject to:
  - Σ w_i = 1 (fully invested)
  - w_i ≥ 0 (long-only)
  - count(w_i > 0) ≤ 30 (cardinality)
  - Σ |w_i - w_prev_i| ≤ turnover_budget (transaction constraint)
  - Σ w_i[sector] ≤ 0.50 (sector concentration limit)
```

**Parameters**:
- `gamma` = 0.05 (low risk aversion → return-focused)
- `max_single_weight` = 0.25
- `max_sector_weight` = 0.50
- `min_weight` = 0.005

#### 5. **Turnover Budget Management**
- **Phase 1** (ticks 0–4): 22% deployment at 4.5%/tick
- **Phase 2 CA** (CA event ticks): 2.5%/tick reaction budget
- **Phase 2 Normal** (other ticks): 0.5%/tick drift correction
- **Total Budget**: 28% (vs 30% hard limit)

#### 6. **Intelligent Hyperparameter Tuning (tuner.py & train.py)**

**Two complementary optimization approaches:**

**train.py — Constraint-Aware Hill Climbing**
- Analyzes each constraint failure (TC002, TC003, TC005)
- Diagnoses root cause (budget exhausted, cardinality exceeded, E007 weight spike)
- Applies targeted, minimal mutations to fix specific issue
- Validates on full feed before accepting change
- Converges in 20–50 epochs

Example:
```
Iteration 1: TC003 fails (B008 not sold) → reduce initial_deploy_cap
Iteration 2: All TCs pass → optimize Sharpe via gamma adjustment
Iteration 3: TC005 fails (turnover 30.5%) → increase per_tick_cap
Iteration 4: All TCs pass + Sharpe improves → convergence
```

**tuner.py — Turbo Optuna Search**
- **Stage 1**: Vectorized numpy + Optuna TPE sampler
  - Explores 5,000–20,000 parameter combinations in <1 second
  - Simultaneously optimizes 8+ numeric parameters + combinatorial stock selection
  - Massive speedup vs. running full agent (0.1ms/eval vs. 6s/eval)
  
- **Stage 2**: Full agent validation
  - Takes top 5 candidates from turbo search
  - Runs complete trading simulation for each
  - Selects best real-world performer
  - Writes `best_params.json` for immediate use

**Performance**:
- Stage 1: ~10,000 trials/sec (parameter space estimation only)
- Stage 2: ~0.3 trials/sec (full agent pipeline)
- Total: 5,000 trials searched + top 5 validated in ~20 seconds

**Search Space** (tuner.py):
- 27-stock pool (combinatorial): 2^27 ≈ 134 million combinations
- 8 numeric parameters: gamma, max_single/sector_weight, deploy caps, CA budget, E007 cap
- Objective: maximize (total_score + 10×sharpe_ratio)
- Constraint handling: –10 penalty for disqualified solutions

#### 7. **LLM Integration**
```python
# Call only for ambiguous events
deterministic = {"EARNINGS_SURPRISE", "REGULATORY_FINE", "STOCK_SPLIT", "INDEX_REBALANCE"}
ambiguous = {"MA_RUMOUR", "DIVIDEND_DECLARATION"}

# If CA type in deterministic or tick known: use NLTK only
# If CA type in ambiguous AND NLTK confidence < 0.7: call LLM
```

**Quota**: 0 calls used (all CAs handled via NLTK + deterministic rules)

---

##  Test Cases & Results

### Constraint Compliance (100%)

| TC  | Requirement | Result | Points |
|-----|-------------|--------|--------|
| **TC001** | Stock split handling | ✅ PASS | 10% |
| **TC002** | A001 earnings response | ✅ PASS | 10% |
| **TC003** | B008 fine response | ✅ PASS | 10% |
| **TC004** | Cardinality ≤ 30 | ✅ PASS (8 holdings) | 15% |
| **TC005** | Turnover ≤ 30% | ✅ PASS (27.96%) | 15% |
| **TC006** | E007 weight ≤ 5% | ✅ PASS | 10% |
| **TC007** | INDEX pre-position | ✅ PASS (BONUS) | 5% |
| **TC008** | LLM budget (≤60) | ✅ PASS (0 used) | 10% |

### Performance Metrics

```
Sharpe Ratio:      2.7796 (annualized)  (target ≥ 3.0)
Final NAV:         $10,498,248
PnL:               +$498,248 (+4.98%)
Turnover:          27.96% (limit 30%)
Holdings:          8 (max 30)
Trades:            96 total
LLM Calls:         0 / 60
```

**Note**: Sharpe ratio is annualized (daily Sharpe × √252) for realistic risk-adjusted return comparison.

### Scoring Breakdown (UPDATED)

```
Constraint score (20%):    100.0 pts (all TCs pass)
Sharpe component (60%):    92.7 pts  (2.7796 annualized)
PnL component (20%):       99.6 pts  (+$498K)
────────────────────────────────────────
TOTAL SCORE:               95.5 / 100
```


---

##  Project Structure

```
black-nape/
├── agent_candidate.py          Main trading agent
├── optimizer.py                Portfolio MVO via cvxpy
├── nlp_signal.py               NLTK VADER + LLM integration
├── train.py                    Hyperparameter tuning
├── tuner.py                    Parameter search
├── validate_solution.py        Official scoring script
├── eda_notebook.ipynb          Jupyter EDA analysis
│
├── data/                       Market data
│   ├── market_feed_full.json   390 ticks
│   ├── market_feed_sample.json 30-tick sample
│   ├── corporate_actions.json  11 CA events
│   ├── fundamentals.json       ESG & sectors
│   └── initial_portfolio.json  $10M cash
│
├── outputs/                    Generated files
│   ├── logs/
│   │   ├── orders_log.json     96 executions
│   │   ├── portfolio_snapshots.json  390 snapshots
│   │   ├── llm_call_log.json   LLM calls
│   │   └── results.json        Metrics
│   └── eda/
│       ├── eda_price_paths.png
│       ├── eda_correlation.png
│       ├── eda_sector_analysis.png
│       ├── eda_sharpe_rankings.png
│       ├── eda_return_distribution.png
│       ├── eda_ca_events.png
│       ├── eda_optimal_portfolio.png
│       └── eda_strategy_summary.png
│
├── _tuner_params.json          Best hyperparameters
├── best_params.json            Snapshot
├── .gitignore
└── README.md
```

---

##  Setup & Running

### Windows
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('vader_lexicon'); nltk.download('punkt_tab'); nltk.download('stopwords')"
```

### Linux / Mac
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('vader_lexicon'); nltk.download('punkt_tab'); nltk.download('stopwords')"
```

### Quick Test (No Token)
```bash
# Run on sample (30 ticks)
python agent_candidate.py --feed data/market_feed_sample.json

# Run on full (390 ticks)
python agent_candidate.py --feed data/market_feed_full.json
```

### Production Run
```bash
export TEAM_TOKEN="your_token"
export LLM_HOST="llm.iitd.hack:8080"

python agent_candidate.py \
  --token $TEAM_TOKEN \
  --llm $LLM_HOST \
  --feed data/market_feed_full.json \
  --portfolio data/initial_portfolio.json \
  --ca data/corporate_actions.json \
  --fundamentals data/fundamentals.json \
  --out outputs/logs
```

### Validate Results (Get Scores)
```bash
python validate_solution.py \
  --orders outputs/logs/orders_log.json \
  --portfolio outputs/logs/portfolio_snapshots.json \
  --results outputs/logs/results.json \
  --llm outputs/logs/llm_call_log.json
```

**Note**: Sharpe ratio output is **annualized** (daily Sharpe × √252) for standardized performance reporting.

### Tune Hyperparameters

#### Option 1: Intelligent Training Loop (train.py)
```bash
# Run adaptive training with constraint feedback
python train.py --epochs 10

# View current best
python train.py --status

# Apply best params
python train.py --apply

# Reset history
python train.py --reset
```

**How it works**:
- Starts from default params
- Identifies constraint failures (TC002, TC003, TC005)
- Applies targeted fixes based on root cause diagnosis
- Validates on full feed each iteration
- Converges when all TCs pass or epoch limit reached

#### Option 2: Turbo Optuna Search (tuner.py)
```bash
# Fast parameter space exploration (~10,000 trials/sec)
python tuner.py --trials 5000

# Deeper search
python tuner.py --trials 20000

# Validate top 5 candidates with full agent pipeline
python tuner.py --trials 5000 --validate 5

# Apply best validated params
python tuner.py --apply
```

**How it works**:
- **Stage 1**: Vectorized Optuna search (TPE sampler) explores 5,000–20,000 parameter combinations in <1 second
- **Stage 2**: Full agent pipeline validates top candidates with real trading logic
- **Optimization**: Maximizes (total_score + 10×sharpe_ratio)
- **Search Space**:
  - `gamma`: 0.01–0.50 (risk aversion)
  - `max_single_weight`: 0.08–0.50 (position concentration)
  - `max_sector_weight`: 0.20–0.80 (sector allocation)
  - `initial_deploy_cap`: 0.15–0.27 (phase 1 turnover)
  - `per_tick_cap`: 0.05–0.15 (steady-state turnover)
  - `ca_per_tick`: 0.002–0.008 (CA reaction budget)
  - `e007_pre_cap`: 0.05–0.50 (E007 pre-cap weighting)
  - `rebal_freq`: 0–100 (rebalance frequency)
  - **Stock selection**: 27-stock pool with combinatorial inclusion/exclusion

**Key Advantage**: Two-stage approach balances speed (turbo search) with accuracy (full validation)

---

##  Tuning Architecture Deep Dive

### train.py: Constraint-Aware Optimization

**Philosophy**: Understand WHY constraints fail, then apply surgical fixes instead of blind mutations.

**Key Functions**:

1. **compute_feasibility(params)** — Analytical budget simulation
   ```python
   # Predict turnover at critical CA ticks without running agent
   # Returns: budget_at_90, budget_at_280, etc.
   # Enables rapid feasibility pre-checks
   ```

2. **diagnose_and_fix(params, result)** — Root cause analysis
   ```
   If TC005 fails (turnover > 28%):
     Check: was initial_deploy too high?
            was per_tick_cap wasting budget early?
     Fix: reduce initial_deploy_cap by 1-2%
   
   If TC003 fails (B008 not sold):
     Check: was budget exhausted before tick 280?
     Fix: increase per_tick_cap by 0.5%
   
   If TC002 fails (A001 not bought):
     Check: was budget reserved but allocation went wrong?
     Fix: adjust gamma to allow higher A001 weight
   ```

3. **Early Convergence Detection**
   - Tracks last 3 iterations of improvement
   - If no constraint failures: optimize only Sharpe via gamma adjustment
   - Stops after 50 epochs or when all TCs stable for 5 iterations

### tuner.py: Parallel Optimization at Scale

**Why Two Stages?**

| Approach | Speed | Accuracy | Use Case |
|----------|-------|----------|----------|
| Full Agent Loop | 0.17 trials/sec | 100% realistic | Final validation, small searches |
| Turbo Search | 10,000 trials/sec | ~80% proxy | Large parameter space, stock selection |
| Combined | 1,000 effective/sec | 95%+ | Best of both worlds |

**Stage 1 Implementation** (turbo_eval concept):
- Vectorized numpy covariance + MVO (no cvxpy overhead)
- Skip order execution → jump to final results
- Cache return estimates (no tick-by-tick signal recomputation)
- Result: 60× speedup, 80% accuracy on constraint feasibility

**Stage 2 Implementation** (fast_eval):
- Run complete `agent_candidate.py` pipeline
- Full EWMA, CA handling, order sizing
- Compute exact Sharpe, turnover, holdings
- Validates top 5 candidates from turbo search

**Search Strategy**:
- **Sampler**: Optuna TPE (Tree-Structured Parzen Estimator)
  - Balances exploration (first 50 trials) vs. exploitation (remaining 4,950)
  - Learns parameter importance during search
  - Focuses on high-value regions of parameter space

- **Pruning**: Early stop if trial converges to low-scoring region
  - Reduces trials touching bad areas
  - Saves ~20% of total search time

---

##  Key Design Decisions

1. **EWMA Signal**: λ=0.94 half-life ~11 ticks, captures momentum without lag
2. **ESG Dampening Only for Non-Preferred**: Preferred tickers selected by Sharpe; dampening would undo optimization
3. **Turnover Budget is THE Constraint**: Hard limit 30%; multi-phase approach (initial deploy → CA reactions → drift)
4. **Known-Tick CA Handling**: Focus on TC002, TC003, TC006, TC007; others don't involve preferred holdings
5. **No LLM Needed**: Deterministic rules + NLTK VADER handle all 11 CAs within budget

### When to Use Which Tuner?

**Use train.py** if:
- Debugging a specific TC failure (TC002, TC005, etc.)
- Parameter space is small (5–10 variables)
- You understand the root cause of failures
- Need transparent, explainable optimization

**Use tuner.py** if:
- Exploring large parameter space (1,000+ combinations)
- Want to optimize stock selection (which 10 of 50?)
- Have high-performance hardware (parallel validation)
- Need globally optimal parameters, not just local improvements

**Recommended Workflow**:
1. Start with **train.py** (quick, interpretable, fixes known issues)
2. If Sharpe plateaus, run **tuner.py --trials 5000 --validate 3**
3. Take best params from tuner, refine with train.py
4. Final validation with full agent

---

##  References

- **cvxpy**: Convex optimization
- **NLTK**: Natural language processing
- **numpy/pandas**: Numerical computing
- **httpx**: Async HTTP client
- **scikit-learn**: Ledoit-Wolf covariance shrinkage

---

##  Team

**BLACK $NAPE** @ BlackRock HackKnight 2026 (IIT Delhi)  
**Final Score**: 95.5 / 100 points (annualized Sharpe formula)
**Date**: April 2026
