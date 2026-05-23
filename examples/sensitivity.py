"""Sensitivity analysis: Sharpe ratio of the AS market maker as a function
of risk aversion gamma.

There is an interior optimum: gamma too small -> ignore inventory ->
volatile P&L; gamma too big -> over-skew quotes -> miss fills.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np

from as_mm import AvellanedaStoikovMM, PoissonFillModel, Simulator
from as_mm.analytics import summarize


def main(out_path: str = "as_sensitivity.png", n_paths: int = 100) -> None:
    gammas = np.geomspace(0.005, 5.0, 25)
    sharpes = np.zeros_like(gammas)
    mean_pnls = np.zeros_like(gammas)
    mean_abs_inv = np.zeros_like(gammas)

    for i, g in enumerate(gammas):
        strat = AvellanedaStoikovMM(gamma=g, k=1.5)
        results = []
        for path in range(n_paths):
            sim = Simulator(s0=100.0, T=1.0, dt=0.005, sigma=2.0,
                            fill_model=PoissonFillModel(A=140.0, k=1.5),
                            seed=2000 + path)
            results.append(sim.run(strat))
        stats = summarize(f"gamma={g:.4f}", results)
        sharpes[i] = stats.sharpe
        mean_pnls[i] = stats.mean_pnl
        mean_abs_inv[i] = stats.mean_abs_inv
        print(f"  gamma={g:7.4f}  PnL={stats.mean_pnl:+6.2f}  "
              f"Sharpe={stats.sharpe:5.2f}  <|q|>={stats.mean_abs_inv:5.2f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(gammas, sharpes, "o-", color="steelblue")
    ax1.set_xscale("log")
    ax1.set_xlabel(r"risk aversion $\gamma$")
    ax1.set_ylabel("Sharpe (per run)")
    ax1.set_title("Sharpe ratio vs $\\gamma$")
    ax1.grid(alpha=0.3)
    # mark the maximum
    i_max = int(np.argmax(sharpes))
    ax1.axvline(gammas[i_max], color="darkorange", lw=1, ls="--",
                label=fr"max @ $\gamma$={gammas[i_max]:.3f}")
    ax1.legend()

    ax2.plot(gammas, mean_abs_inv, "o-", color="seagreen")
    ax2.set_xscale("log")
    ax2.set_xlabel(r"risk aversion $\gamma$")
    ax2.set_ylabel(r"$\langle |q_t| \rangle$")
    ax2.set_title(r"Average inventory $|q|$ vs $\gamma$")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"\n  [+] saved {out_path}")
    print(f"      optimal gamma (this fill model) = {gammas[i_max]:.4f}")
    print(f"      Sharpe at optimum = {sharpes[i_max]:.2f}")


if __name__ == "__main__":
    main()
