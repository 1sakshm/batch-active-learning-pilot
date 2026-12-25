"""CLI entry point for registered experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from amcpal.benchmarks.piecewise import PiecewiseSmooth2D
from amcpal.campaign import build_paired_setup, run_campaign
from amcpal.strategies.baselines import STRATEGIES
from amcpal.types import CampaignConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one AMCP-AL campaign")
    parser.add_argument("--method", required=True, choices=list(STRATEGIES))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget", type=int, default=20)
    parser.add_argument("--n-init", type=int, default=8)
    parser.add_argument("--pool-size", type=int, default=400)
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--heteroscedastic", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    landscape = PiecewiseSmooth2D(heteroscedastic=args.heteroscedastic)
    config = CampaignConfig(
        n_init=args.n_init,
        budget=args.budget,
        seed=args.seed,
        noise_std=args.noise_std,
        heteroscedastic=args.heteroscedastic,
    )
    pool, x_init, y_init, y_true_init = build_paired_setup(landscape, args.pool_size, config)
    log_path = args.output.parent / f"{args.method}_seed{args.seed}.jsonl"
    result = run_campaign(
        STRATEGIES[args.method],
        landscape,
        pool,
        x_init,
        y_init,
        y_true_init,
        config,
        log_path=log_path,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": args.method,
        "seed": args.seed,
        "metrics": result.metrics,
        "verification": landscape.verify_optimum_grid(),
        "n_obs": len(result.xs),
    }
    args.output.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
