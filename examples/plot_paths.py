"""Replicate Figure 2 of Avellaneda-Stoikov (2008): single path of the
mid + bid/ask quotes + inventory trajectory under the AS strategy."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np

from as_mm import AvellanedaStoikovMM, PoissonFillModel, Simulator


def main(out_path: str = "as_paths.png", seed: int = 7) -> None:
    sim = Simulator(s0=100.0, T=1.0, dt=0.005, sigma=2.0,
                    fill_model=PoissonFillModel(A=140.0, k=1.5),
                    seed=seed)
    strat = AvellanedaStoikovMM(gamma=0.1, k=1.5)
    res = sim.run(strat)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 9), sharex=True)

    # Top panel: mid + bid/ask quotes
    ax1.plot(res.times, res.mids, color="black", lw=1.0, label="mid $S_t$")
    ax1.plot(res.times, res.bids, color="seagreen", lw=0.7, alpha=0.7, label="bid")
    ax1.plot(res.times, res.asks, color="firebrick", lw=0.7, alpha=0.7, label="ask")
    ax1.set_ylabel("price")
    ax1.set_title(f"Avellaneda-Stoikov MM:  $\\gamma$=0.1, $k$=1.5, $\\sigma$=2.0,  T=1.0")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3)

    # Middle panel: inventory
    ax2.plot(res.times, res.inventory, color="navy", lw=1.2)
    ax2.axhline(0, color="grey", lw=0.5, ls="--")
    ax2.set_ylabel("inventory $q_t$")
    ax2.grid(alpha=0.3)
    inv_range = max(1, int(np.max(np.abs(res.inventory))))
    ax2.set_ylim(-1.2 * inv_range, 1.2 * inv_range)

    # Bottom panel: cumulative P&L
    ax3.plot(res.times, res.pnl, color="darkorange", lw=1.2)
    ax3.axhline(0, color="grey", lw=0.5, ls="--")
    ax3.set_ylabel("P&L  $x_t + q_t S_t$")
    ax3.set_xlabel("time t")
    ax3.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"  [+] saved {out_path}")
    print(f"      terminal P&L = {res.terminal_pnl:.3f}")
    print(f"      max |inventory| = {int(np.max(np.abs(res.inventory)))}")
    print(f"      final inventory = {int(res.inventory[-1])}")


if __name__ == "__main__":
    main()
