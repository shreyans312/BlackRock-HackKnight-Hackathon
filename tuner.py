"""
tuner.py — Turbo-speed Optuna optimizer (~10,000 trials/sec).

Uses turbo_eval (vectorized numpy) for rapid search, then validates
top candidates with the full agent pipeline.

Usage:
    python tuner.py                     # 5000 trials in ~1 sec
    python tuner.py --trials 20000      # deeper search
    python tuner.py --validate 5        # validate top 5 with full pipeline
    python tuner.py --apply             # apply best params
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("tuner")

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    print("pip install optuna")
    sys.exit(1)

import warnings
warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent
BEST_FILE = ROOT / "best_params.json"
PARAMS_FILE = ROOT / "_tuner_params.json"

STOCK_POOL = [
    "B001", "E007", "D006", "D008", "A005", "B003", "E001", "E005",
    "A006", "D009", "B004", "B006", "C010", "D002", "C001", "A010",
    "A003", "B010", "D010", "C007", "C009", "E010", "E009", "B009",
    "D007", "A001", "B008",
]


def objective(trial):
    from turbo_eval import turbo_evaluate

    # Stock selection
    included = []
    for stock in STOCK_POOL:
        if trial.suggest_categorical(f"inc_{stock}", [True, False]):
            included.append(stock)
    if len(included) < 3:
        for s in ["B001", "D006", "E007"]:
            if s not in included:
                included.append(s)

    params = {
        "gamma":              trial.suggest_float("gamma", 0.01, 0.50, log=True),
        "max_single_weight":  trial.suggest_float("max_single_weight", 0.08, 0.50),
        "max_sector_weight":  trial.suggest_float("max_sector_weight", 0.20, 0.80),
        "initial_deploy_cap": trial.suggest_float("initial_deploy_cap", 0.15, 0.27),
        "per_tick_cap":       trial.suggest_float("per_tick_cap", 0.05, 0.15),
        "ca_per_tick":        trial.suggest_float("ca_per_tick", 0.002, 0.008),
        "e007_pre_cap":       trial.suggest_float("e007_pre_cap", 0.05, 0.50),
        "rebal_freq":         trial.suggest_int("rebal_freq", 0, 100),
    }
    for stock in STOCK_POOL:
        params[f"include_{stock.lower()}"] = stock in included

    r = turbo_evaluate(params)
    if r.get("disqualified"):
        return -10.0

    score = r["total_score"]
    sharpe = r["sharpe_ratio"]

    # Objective: total score + sharpe bonus
    return score + sharpe * 10


def main():
    parser = argparse.ArgumentParser(description="Turbo optimizer (~10K trials/sec)")
    parser.add_argument("--trials", type=int, default=5000)
    parser.add_argument("--validate", type=int, default=3,
                        help="Validate top N with full pipeline")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    if args.apply:
        if BEST_FILE.exists():
            PARAMS_FILE.write_text(BEST_FILE.read_text())
            print(f"Applied: {BEST_FILE} -> {PARAMS_FILE}")
        else:
            print("No best_params.json found")
        return

    log.info(f"Turbo search: {args.trials} trials")

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=min(50, args.trials // 10)),
    )

    t0 = time.time()
    study.optimize(objective, n_trials=args.trials, show_progress_bar=True)
    elapsed = time.time() - t0

    log.info(f"Search complete: {args.trials} trials in {elapsed:.1f}s ({args.trials/elapsed:.0f}/sec)")

    # Top results from turbo search
    top = sorted(
        [t for t in study.trials if t.value is not None and t.value > 0],
        key=lambda t: t.value, reverse=True
    )[:max(args.validate, 5)]

    print(f"\n{'='*65}")
    print(f"TURBO SEARCH: {args.trials} trials in {elapsed:.1f}s")
    print(f"{'='*65}")
    for i, t in enumerate(top[:5]):
        stocks = [s for s in STOCK_POOL if t.params.get(f"inc_{s}", False)]
        print(f"  #{i+1}: obj={t.value:.2f}  gamma={t.params.get('gamma',0):.3f}  "
              f"deploy={t.params.get('initial_deploy_cap',0):.3f}  "
              f"stocks={len(stocks)}  rebal={t.params.get('rebal_freq',0)}")

    # ── Validate top candidates with FULL agent pipeline ──────────────────
    if args.validate > 0:
        log.info(f"\nValidating top {args.validate} with full agent pipeline...")
        from fast_eval import fast_evaluate

        best_real_score = 0
        best_real_params = None

        for i, t in enumerate(top[:args.validate]):
            # Build params dict
            p = {k: v for k, v in t.params.items() if not k.startswith("inc_")}
            for s in STOCK_POOL:
                p[f"include_{s.lower()}"] = t.params.get(f"inc_{s}", False)
            # Add defaults for params turbo doesn't set
            p.setdefault("ewma_lambda", 0.90)
            p.setdefault("mom10_weight", 0.07)
            p.setdefault("mom5_weight", 0.075)
            p.setdefault("vol_scale", 0.0)
            p.setdefault("tc007_boost", 0.019)
            p.setdefault("b008_nudge", 0.004)
            p.setdefault("e007_post_cap", 0.02)
            p.setdefault("e007_suppress", -0.05)
            p.setdefault("holdings_limit", 15)

            r = fast_evaluate(p)
            if not r:
                continue

            score = r.get("total_score", 0)
            sharpe = r.get("sharpe_ratio", 0)
            pnl = r.get("pnl", 0)
            fails = [tc for tc, info in r.get("test_cases", {}).items()
                     if not info.get("passed", True)]

            print(f"  Candidate {i+1}: REAL Score={score:.1f}  Sharpe={sharpe:.4f}  "
                  f"PnL=${pnl:+,.0f}  Fails={fails or 'none'}")

            if score > best_real_score:
                best_real_score = score
                best_real_params = p

        if best_real_params:
            BEST_FILE.write_text(json.dumps(best_real_params, indent=2))
            PARAMS_FILE.write_text(json.dumps(best_real_params, indent=2))
            print(f"\nBest VALIDATED score: {best_real_score:.1f}")
            print(f"Saved to: {BEST_FILE}")
            print(f"Agent ready: {PARAMS_FILE}")


if __name__ == "__main__":
    main()
