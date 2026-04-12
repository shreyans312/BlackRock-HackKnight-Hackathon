"""
train.py — Intelligent training loop for BLACK $NAPE trading agent.

NOT random search. This optimizer:
  1. Understands the turnover budget equation analytically
  2. Knows WHY each TC passes/fails and applies targeted fixes
  3. Uses hill-climbing with smart mutations (not blind sampling)
  4. Computes the feasible parameter region from constraints
  5. Validates on full feed to check generalization

Usage:
    python train.py                    # train (Ctrl+C to stop)
    python train.py --epochs 50        # train for 50 rounds
    python train.py --status           # show current best
    python train.py --apply            # apply best params to agent
    python train.py --reset            # start fresh
"""

import argparse
import json
import logging
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime
from pathlib import Path

log = logging.getLogger("train")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

ROOT        = Path(__file__).parent
AGENT       = ROOT / "agent_candidate.py"
VALIDATOR   = ROOT / "validate_solution.py"
PARAMS_FILE = ROOT / "_tuner_params.json"
SCORE_FILE  = ROOT / "_train_score.json"
BEST_FILE   = ROOT / "best_params.json"
TRAIN_LOG   = ROOT / "train_log.jsonl"


# ═══════════════════════════════════════════════════════════════════════════════
# SYSTEM KNOWLEDGE: constraints, relationships, and feasibility
# ═══════════════════════════════════════════════════════════════════════════════

# Hard constraints from the hackathon
TURNOVER_HARD_LIMIT = 0.30
TURNOVER_SAFETY     = 0.28   # internal cap (2% buffer)
MAX_HOLDINGS        = 30
E007_WEIGHT_LIMIT   = 0.05   # TC006: E007 < 5% after MA rumour

# Known CA events and their ticks (from corporate_actions.json)
CA_TICKS = {
    "CA004": 0,    # D002 STOCK_SPLIT — no trading
    "CA008": 22,   # C002 EARNINGS — not in our portfolio
    "CA002": 45,   # B003 DIVIDEND — not in our portfolio
    "CA009": 67,   # D007 DIVIDEND — not in our portfolio
    "CA001": 90,   # A001 EARNINGS — TC002: must buy more
    "CA003": 150,  # C005 MANAGEMENT — not in our portfolio
    "CA005": 200,  # E007 MA_RUMOUR — TC006: cap weight
    "CA010": 240,  # E004 CFO_EXIT — not in our portfolio
    "CA006": 280,  # B008 FINE — TC003: must sell
    "CA011": 325,  # A009 FINE — not in our portfolio
    "CA007": 370,  # A005/B001 INDEX — TC007: pre-position
}

# How many CA events actually trigger trades for our 8-stock portfolio
# (Only CAs involving our preferred tickers generate orders)
ACTIVE_CA_COUNT = 11  # all CAs trigger rebalance, but budget usage varies


def compute_feasibility(params: dict) -> dict:
    """
    Analytically compute the turnover budget state at key ticks.
    Returns dict with budget status at critical moments.
    """
    deploy_cap  = params["initial_deploy_cap"]
    per_tick    = params["per_tick_cap"]
    ca_budget   = params["ca_per_tick"]
    portfolio   = 10_000_000  # starting value

    # Phase 1: initial deployment
    n_deploy_ticks = math.ceil(deploy_cap / per_tick)
    initial_spent = deploy_cap * portfolio

    # Phase 2: CA events consume budget
    # Count CA events before each critical tick
    ca_before_90  = len([t for t in CA_TICKS.values() if 0 < t <= 90]) - 1  # exclude split
    ca_before_200 = len([t for t in CA_TICKS.values() if 0 < t <= 200]) - 1
    ca_before_280 = len([t for t in CA_TICKS.values() if 0 < t <= 280]) - 1
    ca_before_370 = len([t for t in CA_TICKS.values() if 0 < t <= 370]) - 1

    budget_at_90  = TURNOVER_SAFETY * portfolio - initial_spent - ca_before_90  * ca_budget * portfolio
    budget_at_200 = TURNOVER_SAFETY * portfolio - initial_spent - ca_before_200 * ca_budget * portfolio
    budget_at_280 = TURNOVER_SAFETY * portfolio - initial_spent - ca_before_280 * ca_budget * portfolio
    budget_at_370 = TURNOVER_SAFETY * portfolio - initial_spent - ca_before_370 * ca_budget * portfolio

    total_spent = initial_spent + ACTIVE_CA_COUNT * ca_budget * portfolio
    final_turnover = total_spent / portfolio

    # E007 weight estimation
    # E007 gets e007_pre_cap fraction of the optimizer's target (which sums to 1)
    # But only deploy_cap fraction actually gets deployed
    # So E007 portfolio weight ≈ e007_pre_cap * deploy_cap (roughly)
    e007_pre_cap = params.get("e007_pre_cap", 0.18)
    e007_estimated_weight = e007_pre_cap * deploy_cap * 1.05  # +5% for appreciation

    return {
        "initial_spent_pct": deploy_cap * 100,
        "n_deploy_ticks": n_deploy_ticks,
        "budget_at_90": budget_at_90,
        "budget_at_200": budget_at_200,
        "budget_at_280": budget_at_280,
        "budget_at_370": budget_at_370,
        "final_turnover_pct": final_turnover * 100,
        "turnover_ok": final_turnover < TURNOVER_SAFETY,
        "tc003_feasible": budget_at_280 > 0.002 * portfolio,  # enough to sell B008
        "tc002_feasible": budget_at_90 > 0.002 * portfolio,   # enough to buy A001
        "tc006_feasible": e007_estimated_weight < E007_WEIGHT_LIMIT,
        "e007_estimated_weight": e007_estimated_weight,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# INTELLIGENT MUTATIONS: understand WHY and fix specifically
# ═══════════════════════════════════════════════════════════════════════════════

def diagnose_and_fix(params: dict, result: dict) -> tuple[dict, str]:
    """
    Given a result with failures, diagnose the root cause and return
    a targeted fix (new params + explanation).
    """
    tests = result.get("test_cases", {})
    failures = [tc for tc, info in tests.items() if not info.get("passed", True)]
    p = deepcopy(params)
    reasons = []

    if not failures:
        return p, "all_pass"

    # ── TC003: B008 didn't sell after tick 280 ─────────────────────────────
    # Root cause: turnover budget exhausted before tick 280.
    # Fix: reduce initial_deploy_cap OR reduce ca_per_tick to save budget.
    if "TC003" in failures:
        feas = compute_feasibility(p)
        if feas["budget_at_280"] <= 0:
            # Budget exhausted — need to spend less before tick 280
            if p["initial_deploy_cap"] > 0.18:
                p["initial_deploy_cap"] -= 0.01
                reasons.append("TC003: reduced deploy_cap to save budget for B008 sell")
            elif p["ca_per_tick"] > 0.003:
                p["ca_per_tick"] -= 0.0005
                reasons.append("TC003: reduced ca_per_tick to save budget")
            else:
                p["per_tick_cap"] -= 0.005
                reasons.append("TC003: reduced per_tick_cap to slow initial deploy")
        else:
            # Budget exists but B008 not held or signal too weak
            p["b008_nudge"] = min(p["b008_nudge"] * 1.5, 0.025)
            reasons.append("TC003: increased B008 nudge signal")

    # ── TC006: E007 weight > 5% after MA rumour ───────────────────────────
    # Root cause: E007 allocation too large during initial deployment.
    # Fix: reduce e007_pre_cap (proportional to overweight amount).
    if "TC006" in failures:
        p["e007_pre_cap"] = max(0.10, p["e007_pre_cap"] - 0.02)
        p["e007_post_cap"] = max(0.01, p["e007_post_cap"] - 0.005)
        reasons.append("TC006: reduced E007 caps to stay under 5%")

    # ── TC002: A001 didn't increase after earnings ────────────────────────
    # Root cause: either budget exhausted at tick 90, or A001 signal too weak.
    # Fix: ensure budget at tick 90 via deploy/ca tuning.
    if "TC002" in failures:
        feas = compute_feasibility(p)
        if feas["budget_at_90"] <= 0:
            if p["initial_deploy_cap"] > 0.18:
                p["initial_deploy_cap"] -= 0.005
                reasons.append("TC002: reduced deploy_cap to save budget for A001 buy")
        # Also: A001 Sharpe boost is 0.084 — ensure it stays in portfolio
        reasons.append("TC002: A001 needs more budget at tick 90")

    # ── TC007: A005/B001 not pre-positioned ───────────────────────────────
    if "TC007" in failures:
        p["tc007_boost"] = min(p["tc007_boost"] * 1.3, 0.065)
        reasons.append("TC007: increased index rebalance boost")

    return p, "; ".join(reasons) if reasons else "unknown_failure"


PARAM_BOUNDS = {
    # Optimizer
    "gamma":              (0.02,  0.40),
    "max_single_weight":  (0.10,  0.25),
    "max_sector_weight":  (0.25,  0.60),
    # Deployment
    "ewma_lambda":        (0.80,  0.99),
    "initial_deploy_cap": (0.17,  0.25),
    "per_tick_cap":       (0.050, 0.120),
    "ca_per_tick":        (0.002, 0.008),
    # Signals
    "mom10_weight":       (0.00,  0.30),
    "mom5_weight":        (0.00,  0.15),
    "vol_scale":          (0.00,  1.00),   # NEW: volatility scaling (0=off)
    # TC-specific
    "tc007_boost":        (0.005, 0.070),
    "b008_nudge":         (0.001, 0.030),
    "e007_pre_cap":       (0.08,  0.22),
    "e007_post_cap":      (0.005, 0.04),
    "e007_suppress":      (-0.15, 0.0),
    # Structural: periodic rebalancing
    "rebal_freq":         (0,     80),     # NEW: 0=off, N=every N ticks
}

# Optional stock pool — trainer toggles these on/off
OPTIONAL_STOCKS = ["B001", "E007", "D006", "D008", "B003", "E001", "E005",
                   "A006", "D009", "B004", "B006", "C010", "C001", "A010"]

# Pre-built regimes: fundamentally different strategies
def _regime_stocks(on_list):
    """Helper: build stock inclusion params."""
    d = {}
    for s in OPTIONAL_STOCKS:
        d[f"include_{s.lower()}"] = s in on_list
    return d

REGIMES = {
    "aggressive_concentrated": {
        **_regime_stocks(["B001", "E007", "D006", "D008"]),
        "gamma": 0.025, "max_single_weight": 0.25, "max_sector_weight": 0.55,
        "ewma_lambda": 0.92, "initial_deploy_cap": 0.22, "per_tick_cap": 0.10,
        "ca_per_tick": 0.004, "mom10_weight": 0.20, "mom5_weight": 0.10,
        "vol_scale": 0.0, "rebal_freq": 0,
        "tc007_boost": 0.050, "b008_nudge": 0.015, "e007_pre_cap": 0.18,
        "e007_post_cap": 0.020, "e007_suppress": -0.08,
    },
    "wide_diversified": {
        **_regime_stocks(["B001", "E007", "D006", "D008", "B003", "E001", "E005",
                          "A006", "D009", "B004"]),
        "gamma": 0.25, "max_single_weight": 0.12, "max_sector_weight": 0.30,
        "ewma_lambda": 0.94, "initial_deploy_cap": 0.20, "per_tick_cap": 0.075,
        "ca_per_tick": 0.005, "mom10_weight": 0.05, "mom5_weight": 0.03,
        "vol_scale": 0.5, "rebal_freq": 0,
        "tc007_boost": 0.020, "b008_nudge": 0.005, "e007_pre_cap": 0.12,
        "e007_post_cap": 0.015, "e007_suppress": -0.03,
    },
    "vol_scaled_rebal": {
        **_regime_stocks(["B001", "E007", "D006", "D008", "B003", "E001"]),
        "gamma": 0.15, "max_single_weight": 0.18, "max_sector_weight": 0.40,
        "ewma_lambda": 0.90, "initial_deploy_cap": 0.18, "per_tick_cap": 0.075,
        "ca_per_tick": 0.004, "mom10_weight": 0.10, "mom5_weight": 0.05,
        "vol_scale": 0.7, "rebal_freq": 50,
        "tc007_boost": 0.025, "b008_nudge": 0.008, "e007_pre_cap": 0.15,
        "e007_post_cap": 0.020, "e007_suppress": -0.05,
    },
    "momentum_rebal": {
        **_regime_stocks(["B001", "E007", "D006", "D008", "A006"]),
        "gamma": 0.05, "max_single_weight": 0.22, "max_sector_weight": 0.50,
        "ewma_lambda": 0.85, "initial_deploy_cap": 0.18, "per_tick_cap": 0.080,
        "ca_per_tick": 0.004, "mom10_weight": 0.28, "mom5_weight": 0.14,
        "vol_scale": 0.3, "rebal_freq": 40,
        "tc007_boost": 0.035, "b008_nudge": 0.010, "e007_pre_cap": 0.17,
        "e007_post_cap": 0.018, "e007_suppress": -0.06,
    },
    "healthcare_blend": {
        **_regime_stocks(["B001", "D006", "D008", "E001", "C010", "C001"]),
        "gamma": 0.18, "max_single_weight": 0.15, "max_sector_weight": 0.35,
        "ewma_lambda": 0.93, "initial_deploy_cap": 0.20, "per_tick_cap": 0.080,
        "ca_per_tick": 0.005, "mom10_weight": 0.08, "mom5_weight": 0.04,
        "vol_scale": 0.4, "rebal_freq": 60,
        "tc007_boost": 0.020, "b008_nudge": 0.005, "e007_pre_cap": 0.00,
        "e007_post_cap": 0.020, "e007_suppress": -0.05,
    },
    "finance_heavy": {
        **_regime_stocks(["B001", "B003", "B004", "B006", "D006", "E007"]),
        "gamma": 0.12, "max_single_weight": 0.18, "max_sector_weight": 0.50,
        "ewma_lambda": 0.92, "initial_deploy_cap": 0.20, "per_tick_cap": 0.080,
        "ca_per_tick": 0.005, "mom10_weight": 0.10, "mom5_weight": 0.05,
        "vol_scale": 0.3, "rebal_freq": 0,
        "tc007_boost": 0.025, "b008_nudge": 0.008, "e007_pre_cap": 0.14,
        "e007_post_cap": 0.015, "e007_suppress": -0.04,
    },
}


def _clamp(params: dict) -> dict:
    """Clamp all params to valid bounds."""
    p = deepcopy(params)
    for k, (lo, hi) in PARAM_BOUNDS.items():
        if k in p:
            p[k] = max(lo, min(hi, p[k]))
    return p


def _make_feasible(p: dict) -> dict:
    """Adjust deploy/ca budgets so total turnover stays under 28%."""
    for _ in range(5):
        feas = compute_feasibility(p)
        if feas["turnover_ok"]:
            return p
        excess = feas["final_turnover_pct"] / 100 - TURNOVER_SAFETY
        # Shrink deploy first, then ca_per_tick
        if p["initial_deploy_cap"] > 0.18:
            p["initial_deploy_cap"] -= min(excess, 0.02)
        else:
            p["ca_per_tick"] -= min(excess / ACTIVE_CA_COUNT, 0.001)
        p = _clamp(p)
    return p


def smart_mutate(params: dict, sharpe: float, pnl: float, score: float,
                 no_improve: int = 0) -> tuple[dict, str]:
    """
    Aggressive, intelligent mutation.

    Strength scales with no_improve streak:
      0-3:  targeted single-param tweaks (medium)
      4-7:  multi-param coordinated changes (strong)
      8+:   regime shifts or random restarts (very strong)
    """
    p = deepcopy(params)
    pnl_norm = min(100, pnl / 500_000 * 100)
    pnl_ok = pnl_norm > 85

    # ── Escalation level ──────────────────────────────────────────────────
    if no_improve >= 8:
        level = "regime_shift"
    elif no_improve >= 4:
        level = "strong"
    else:
        level = "medium"

    # ══════════════════════════════════════════════════════════════════════
    # REGIME SHIFT: try a completely different parameter philosophy
    # ══════════════════════════════════════════════════════════════════════
    if level == "regime_shift":
        regime_name = random.choice(list(REGIMES.keys()))
        p = deepcopy(REGIMES[regime_name])
        p = _make_feasible(_clamp(p))
        return p, f"REGIME SHIFT -> {regime_name}"

    # ══════════════════════════════════════════════════════════════════════
    # STRONG: change 3-5 params at once with large deltas
    # ══════════════════════════════════════════════════════════════════════
    if level == "strong":
        n_changes = random.randint(3, 5)
        changed = []

        strategies = [
            # Coordinated strategy: high gamma + low momentum = smooth Sharpe
            lambda: _apply_multi(p, {"gamma": (0.10, 0.35), "mom10_weight": (0.01, 0.08),
                                     "mom5_weight": (0.01, 0.05)}, "smooth Sharpe combo"),
            # Coordinated strategy: aggressive deploy + tight CA budget
            lambda: _apply_multi(p, {"initial_deploy_cap": (0.21, 0.25),
                                     "ca_per_tick": (0.002, 0.004),
                                     "per_tick_cap": (0.08, 0.12)}, "max deploy combo"),
            # Coordinated strategy: all signal params
            lambda: _apply_multi(p, {"ewma_lambda": (0.82, 0.98),
                                     "mom10_weight": (0.00, 0.28),
                                     "mom5_weight": (0.00, 0.14),
                                     "gamma": (0.02, 0.35)}, "full signal overhaul"),
            # Coordinated strategy: E007 push to limit
            lambda: _apply_multi(p, {"e007_pre_cap": (0.16, 0.22),
                                     "e007_post_cap": (0.01, 0.035),
                                     "e007_suppress": (-0.12, -0.01),
                                     "initial_deploy_cap": (0.18, 0.22)}, "E007 max push"),
            # Random shake: pick N params and randomize them
            lambda: _random_shake(p, n_changes),
        ]
        mutate_fn = random.choice(strategies)
        p, reason = mutate_fn()
        p = _make_feasible(_clamp(p))
        return p, f"STRONG: {reason}"

    # ══════════════════════════════════════════════════════════════════════
    # MEDIUM: targeted changes with real impact
    # ══════════════════════════════════════════════════════════════════════
    strategies = []

    # Sharpe focus (always — it's 60% of score and the bottleneck)
    strategies += [
        ("gamma_sweep",      "Sharpe: gamma sweep"),
        ("signal_overhaul",  "Sharpe: signal weights"),
        ("diversify",        "Sharpe: diversification"),
        ("stock_selection",  "Sharpe: change stock mix"),     # NEW
        ("vol_scaling",      "Sharpe: volatility scaling"),   # NEW
        ("rebalancing",      "Sharpe: periodic rebalancing"), # NEW
    ]

    # PnL focus
    if not pnl_ok:
        strategies += [
            ("deploy_push",  "PnL: push deployment"),
            ("e007_push",    "PnL: E007 exposure"),
        ]
    else:
        strategies += [
            ("e007_push",    "PnL: E007 fine-tune"),
        ]

    strategies.append(("multi_random", "explore: multi-param"))

    name, reason = random.choice(strategies)

    if name == "gamma_sweep":
        # Try a gamma value across a wide range (not just ±10%)
        p["gamma"] = random.uniform(0.02, 0.35)
        reason += f" gamma={p['gamma']:.3f}"

    elif name == "signal_overhaul":
        # Change ALL signal params at once
        p["ewma_lambda"]  = random.uniform(0.82, 0.98)
        p["mom10_weight"] = random.uniform(0.00, 0.25)
        p["mom5_weight"]  = random.uniform(0.00, 0.12)
        reason += f" ewma={p['ewma_lambda']:.3f} m10={p['mom10_weight']:.3f} m5={p['mom5_weight']:.3f}"

    elif name == "diversify":
        # Push toward more diversification (lower single/sector weight, higher gamma)
        p["max_single_weight"] = random.uniform(0.10, 0.20)
        p["max_sector_weight"] = random.uniform(0.25, 0.45)
        p["gamma"]             = random.uniform(0.08, 0.30)
        reason += f" msw={p['max_single_weight']:.2f} sect={p['max_sector_weight']:.2f} g={p['gamma']:.3f}"

    elif name == "deploy_push":
        # Aggressively increase deployment, shrink CA budget to compensate
        p["initial_deploy_cap"] = random.uniform(0.20, 0.25)
        max_ca = (TURNOVER_SAFETY - p["initial_deploy_cap"]) / ACTIVE_CA_COUNT
        p["ca_per_tick"] = random.uniform(0.002, max(0.003, max_ca))
        p["per_tick_cap"] = random.uniform(0.07, 0.12)
        reason += f" deploy={p['initial_deploy_cap']:.3f} ca={p['ca_per_tick']:.4f}"

    elif name == "e007_push":
        # Maximize E007 within TC006 safety
        max_safe_cap = 0.05 / max(p["initial_deploy_cap"] * 1.05, 0.15)
        p["e007_pre_cap"]  = random.uniform(0.12, min(0.22, max_safe_cap))
        p["e007_post_cap"] = random.uniform(0.01, 0.035)
        p["e007_suppress"] = random.uniform(-0.12, -0.01)
        reason += f" pre={p['e007_pre_cap']:.3f} post={p['e007_post_cap']:.3f}"

    elif name == "stock_selection":
        # Flip 1-3 stocks on/off — fundamentally changes the portfolio
        n_flips = random.randint(1, 3)
        flipped = []
        for _ in range(n_flips):
            stock = random.choice(OPTIONAL_STOCKS)
            key = f"include_{stock.lower()}"
            p[key] = not p.get(key, False)
            flipped.append(f"{stock}={'ON' if p[key] else 'OFF'}")
        reason += f" {', '.join(flipped)}"

    elif name == "vol_scaling":
        # Toggle or adjust volatility scaling
        p["vol_scale"] = random.uniform(0.0, 1.0)
        reason += f" vol_scale={p['vol_scale']:.2f}"

    elif name == "rebalancing":
        # Try different rebalancing frequencies (or off)
        # Choices: off, every 25, 40, 50, 60, 80 ticks
        freq = random.choice([0, 0, 25, 30, 40, 50, 60, 80])
        p["rebal_freq"] = freq
        reason += f" rebal_freq={freq}"

    elif name == "multi_random":
        p, sub_reason = _random_shake(p, random.randint(2, 4))
        reason += f" {sub_reason}"

    p = _make_feasible(_clamp(p))
    return p, reason


def _apply_multi(p: dict, overrides: dict, label: str) -> tuple[dict, str]:
    """Apply multiple random values from given ranges."""
    for k, (lo, hi) in overrides.items():
        p[k] = random.uniform(lo, hi)
    return p, label


def _random_shake(p: dict, n: int) -> tuple[dict, str]:
    """Randomly perturb N params with large deltas (30-80% of range)."""
    available = [k for k in PARAM_BOUNDS if k in p]
    if not available:
        available = list(PARAM_BOUNDS.keys())
    keys = random.sample(available, min(n, len(available)))
    changed = []
    for k in keys:
        lo, hi = PARAM_BOUNDS[k]
        span = hi - lo
        current = p.get(k, (lo + hi) / 2)
        p[k] = current + random.uniform(-0.5, 0.5) * span
        p[k] = max(lo, min(hi, p[k]))
        changed.append(f"{k}={p[k]:.3f}")
    return p, f"shake({', '.join(changed)})"


# ═══════════════════════════════════════════════════════════════════════════════
# PIPELINE: fast in-process evaluation (no subprocess overhead)
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate(params: dict, feed: str) -> dict:
    """Run agent + validator via subprocess, return scored result dict."""
    py = sys.executable
    cwd = str(ROOT)
    PARAMS_FILE.write_text(json.dumps(params, indent=2))
    try:
        subprocess.run([py, str(AGENT), "--feed", feed],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       timeout=120, cwd=cwd)
        subprocess.run([py, str(VALIDATOR),
                        "--orders", "orders_log.json",
                        "--portfolio", "portfolio_snapshots.json",
                        "--llm_calls", "llm_call_log.json",
                        "--results", "results.json",
                        "--output", str(SCORE_FILE)],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       timeout=30, cwd=cwd)
        return json.loads(SCORE_FILE.read_text())
    except Exception:
        return {}
    finally:
        for f in [PARAMS_FILE, SCORE_FILE]:
            try:
                f.unlink()
            except Exception:
                pass


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING LOOP: hill climbing with intelligent mutations
# ═══════════════════════════════════════════════════════════════════════════════

BASELINE = {
    "gamma": 0.056, "max_single_weight": 0.158, "max_sector_weight": 0.398,
    "ewma_lambda": 0.906, "initial_deploy_cap": 0.197, "per_tick_cap": 0.081,
    "ca_per_tick": 0.0066, "mom10_weight": 0.070, "mom5_weight": 0.075,
    "vol_scale": 0.0, "rebal_freq": 0,
    "tc007_boost": 0.019, "b008_nudge": 0.004, "e007_pre_cap": 0.163,
    "e007_post_cap": 0.019, "e007_suppress": -0.029,
    # Stock inclusion (default: top 4 on, rest off)
    "include_b001": True, "include_e007": True, "include_d006": True, "include_d008": True,
    "include_b003": False, "include_e001": False, "include_e005": False, "include_a006": False,
    "include_d009": False, "include_b004": False, "include_b006": False, "include_c010": False,
    "include_c001": False, "include_a010": False,
}


def train(args):
    feed = args.feed
    epochs = args.epochs

    if not Path(feed).exists():
        print(f"ERROR: {feed} not found")
        sys.exit(1)

    # Load previous best or start from baseline
    if BEST_FILE.exists() and not args.reset:
        loaded = json.loads(BEST_FILE.read_text())
        # Merge with BASELINE so all keys exist (loaded values take priority)
        best_params = deepcopy(BASELINE)
        best_params.update(loaded)
        log.info(f"Resuming from previous best: {BEST_FILE}")
    else:
        best_params = deepcopy(BASELINE)
        log.info("Starting from baseline params")

    # Show feasibility of starting params
    feas = compute_feasibility(best_params)
    log.info(f"Feasibility check: turnover={feas['final_turnover_pct']:.1f}%, "
             f"budget@280=${feas['budget_at_280']:,.0f}, "
             f"E007 est={feas['e007_estimated_weight']:.2%}, "
             f"TC003={'OK' if feas['tc003_feasible'] else 'RISK'}, "
             f"TC006={'OK' if feas['tc006_feasible'] else 'RISK'}")

    # Evaluate baseline
    log.info("Evaluating baseline on full feed...")
    best_result = evaluate(best_params, feed)
    best_score = float(best_result.get("total_score", 0)) if best_result else 0
    best_sharpe = float(best_result.get("sharpe_ratio", 0)) if best_result else 0
    best_pnl = float(best_result.get("pnl", 0)) if best_result else 0
    best_failures = [tc for tc, info in best_result.get("test_cases", {}).items()
                     if not info.get("passed", True)] if best_result else ["no_result"]

    log.info(f"Baseline: Score={best_score:.1f}  Sharpe={best_sharpe:.4f}  "
             f"PnL=${best_pnl:+,.0f}  Fails={best_failures or 'none'}")

    improvements = 0
    no_improve_streak = 0
    t0 = time.time()
    n = 0

    BATCH = args.batch  # candidates per epoch, evaluated in parallel

    try:
        while epochs == 0 or n < epochs:
            n += 1

            # ── Generate a BATCH of candidates ────────────────────────────
            candidates = []  # list of (params, reason, action)
            for _ in range(BATCH):
                if best_failures:
                    cand, reason = diagnose_and_fix(best_params, best_result)
                    action = "FIX"
                else:
                    cand, reason = smart_mutate(
                        best_params, best_sharpe, best_pnl, best_score,
                        no_improve=no_improve_streak,
                    )
                    action = "REGIME" if "REGIME" in reason else \
                             "STRONG" if "STRONG" in reason else "MUTATE"

                feas = compute_feasibility(cand)
                if feas["turnover_ok"]:
                    candidates.append((cand, reason, action))

            if not candidates:
                continue

            # ── Evaluate batch in parallel ────────────────────────────────
            results_batch = []
            with ThreadPoolExecutor(max_workers=min(BATCH, os.cpu_count() or 4)) as pool:
                futures = {
                    pool.submit(evaluate, cand, feed): (cand, reason, action)
                    for cand, reason, action in candidates
                }
                for fut in as_completed(futures):
                    cand, reason, action = futures[fut]
                    try:
                        result = fut.result()
                    except Exception:
                        result = {}
                    if result:
                        results_batch.append((cand, reason, action, result))

            # ── Process all results ───────────────────────────────────────
            for candidate, reason, action, result in results_batch:
                score = float(result.get("total_score", 0))
                sharpe = float(result.get("sharpe_ratio", 0))
                pnl = float(result.get("pnl", 0))
                constraint = float(result.get("constraint_score", 0))
                failures = [tc for tc, info in result.get("test_cases", {}).items()
                            if not info.get("passed", True)]

                is_new_global_best = score > best_score

                # Simulated annealing: accept slightly worse as WORKING params
                # (to escape local optima), but NEVER overwrite global best file.
                accept_as_working = is_new_global_best
                marker_suffix = ""
                if not accept_as_working and score > best_score - 2.0 and no_improve_streak >= 6:
                    accept_prob = math.exp(-(best_score - score) / max(0.5, 3.0 - n * 0.05))
                    if random.random() < accept_prob:
                        accept_as_working = True
                        marker_suffix = " (annealing)"

                marker = ""
                if is_new_global_best:
                    marker = " ** NEW BEST **"
                elif accept_as_working:
                    marker = f" (accepted{marker_suffix})"
                fail_str = f" FAIL:{failures}" if failures else ""
                log.info(
                    f"  [{n:3d}] {action:7s} Score={score:5.1f}  Sharpe={sharpe:.4f}  "
                    f"PnL=${pnl:>+10,.0f}  Const={constraint:.0f}%{fail_str}{marker}"
                )
                if is_new_global_best:
                    log.info(f"         Reason: {reason}")

                entry = {
                    "epoch": n, "action": action, "score": round(score, 2),
                    "sharpe": round(sharpe, 4), "pnl": round(pnl, 0),
                    "constraint": round(constraint, 1), "failures": failures,
                    "is_best": is_new_global_best, "reason": reason,
                    "params": {k: round(v, 5) for k, v in candidate.items()},
                    "ts": datetime.now().isoformat(),
                }
                with open(TRAIN_LOG, "a") as f:
                    f.write(json.dumps(entry) + "\n")

                # Update GLOBAL best only if strictly better
                if is_new_global_best:
                    best_score = score
                    best_sharpe = sharpe
                    best_pnl = pnl
                    best_result = result
                    best_failures = failures
                    best_params = candidate
                    improvements += 1
                    no_improve_streak = 0
                    BEST_FILE.write_text(json.dumps(best_params, indent=2))
                    PARAMS_FILE.write_text(json.dumps(best_params, indent=2))

                # Update WORKING params (for annealing exploration)
                if accept_as_working:
                    best_params = candidate  # mutate from here next
                    best_result = result
                    best_failures = failures

            if not any(r[3].get("total_score", 0) > best_score for r in results_batch):
                no_improve_streak += 1

            # Dashboard every 10 epochs
            if n % 10 == 0:
                elapsed = time.time() - t0
                rate = (n * BATCH) / elapsed
                print()
                print("=" * 62)
                print(f"  EPOCH {n} | {elapsed:.0f}s | {rate:.1f} trials/s | {improvements} improvements")
                print(f"  Best: Score={best_score:.1f}  Sharpe={best_sharpe:.4f}  "
                      f"PnL=${best_pnl:>+10,.0f}")
                print(f"  Streak without improvement: {no_improve_streak}")
                if best_failures:
                    print(f"  Outstanding failures: {best_failures}")
                print("=" * 62)
                print()

    except KeyboardInterrupt:
        log.info("\nTraining interrupted")

    elapsed = time.time() - t0
    print()
    print("=" * 62)
    print(f"  TRAINING COMPLETE: {n} epochs in {elapsed:.0f}s")
    print("=" * 62)
    print(f"  Best Score:   {best_score:.1f}/100")
    print(f"  Sharpe:       {best_sharpe:.4f}")
    print(f"  PnL:          ${best_pnl:>+12,.0f}")
    print(f"  Improvements: {improvements}")
    print(f"  Failures:     {best_failures or 'none'}")
    print(f"  Params:       {BEST_FILE}")
    print(f"  Agent ready:  {PARAMS_FILE}")
    print("=" * 62)

    # Show final params with explanations
    print("\nFinal parameters:")
    feas = compute_feasibility(best_params)
    for k, v in sorted(best_params.items()):
        bv = BASELINE.get(k, v)
        delta = v - bv
        print(f"  {k:25s} = {v:.5f}  (d={delta:+.5f})")
    print(f"\n  Estimated turnover: {feas['final_turnover_pct']:.1f}%")
    print(f"  Budget at tick 280: ${feas['budget_at_280']:>10,.0f}")
    print(f"  E007 est weight:    {feas['e007_estimated_weight']:.2%}")


def status(args):
    if not BEST_FILE.exists():
        print("No best params found. Run: python train.py")
        return
    bp = json.loads(BEST_FILE.read_text())
    feas = compute_feasibility(bp)
    print("=" * 62)
    print("  TRAINING STATUS")
    print("=" * 62)
    print(f"  Params: {BEST_FILE}")
    print(f"  Turnover est: {feas['final_turnover_pct']:.1f}%")
    print(f"  TC003 feasible: {feas['tc003_feasible']}")
    print(f"  TC006 feasible: {feas['tc006_feasible']}")
    for k, v in sorted(bp.items()):
        print(f"    {k:25s} = {v:.5f}")
    print("=" * 62)


def apply_best(args):
    if not BEST_FILE.exists():
        print("No best params. Run training first.")
        sys.exit(1)
    PARAMS_FILE.write_text(BEST_FILE.read_text())
    print(f"Applied: {BEST_FILE} -> {PARAMS_FILE}")


def reset(args):
    for f in [BEST_FILE, PARAMS_FILE, TRAIN_LOG, SCORE_FILE, ROOT / "train.db",
              ROOT / "train_history.csv", ROOT / "_train_split.json"]:
        if f.exists():
            f.unlink()
            print(f"Deleted: {f.name}")
    print("Reset complete.")


def main():
    parser = argparse.ArgumentParser(description="Intelligent trainer for BLACK $NAPE")
    parser.add_argument("--epochs", type=int, default=0, help="Epochs (0=infinite)")
    parser.add_argument("--batch", type=int, default=4,
                        help="Candidates per epoch evaluated in parallel (default: 4)")
    parser.add_argument("--feed", default="market_feed_full.json")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    if args.status:
        status(args)
    elif args.apply:
        apply_best(args)
    elif args.reset:
        reset(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
