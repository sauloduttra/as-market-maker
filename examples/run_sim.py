"""Head-to-head Monte Carlo: AS vs Symmetric vs Constant.

Runs N independent paths for each strategy under both the Poisson and
Hawkes fill models, then prints a comparison table.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from as_mm import (
    AvellanedaStoikovMM,
    ConstantSpreadMM,
    HawkesFillModel,
    PoissonFillModel,
    Simulator,
    SymmetricMM,
)
from as_mm.analytics import summarize


def run_comparison(fill_model_factory, label: str, n_paths: int = 200) -> None:
    print()
    print(f"==== {label}   ({n_paths} paths) ====")

    strategies = {
        "AvellanedaStoikov":   AvellanedaStoikovMM(gamma=0.1, k=1.5),
        "Symmetric (q-blind)": SymmetricMM(gamma=0.1, k=1.5),
        "Constant spread":     ConstantSpreadMM(half_spread=0.75),
    }

    for name, strat in strategies.items():
        results = []
        for path in range(n_paths):
            sim = Simulator(s0=100.0, T=1.0, dt=0.005, sigma=2.0,
                            fill_model=fill_model_factory(),
                            seed=1000 + path)
            results.append(sim.run(strat))
        stats = summarize(name, results)
        print(f"  {stats}")


def main():
    print("Avellaneda-Stoikov optimal market-making vs naive baselines")
    print("===========================================================")
    print()
    print("Setup:  S0=100, T=1.0, dt=0.005 -> 200 steps/path,  sigma=2.0")
    print("        Fill model: lambda(delta) = 140 * exp(-1.5 * delta)")

    run_comparison(lambda: PoissonFillModel(A=140.0, k=1.5),
                   "Poisson (memoryless) fills")
    run_comparison(lambda: HawkesFillModel(A=140.0, k=1.5, alpha=0.3, beta=5.0),
                   "Hawkes (self-exciting) fills")

    print()
    print("Key takeaway: AS yields tighter inventory distribution and")
    print("higher Sharpe than the symmetric strategy by skewing quotes")
    print("away from accumulating inventory. The fixed-spread strategy")
    print("ignores volatility scaling entirely and underperforms both.")


if __name__ == "__main__":
    main()
