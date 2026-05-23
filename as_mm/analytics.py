"""Performance statistics across Monte Carlo simulations of a strategy."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from as_mm.simulator import SimulationResult


@dataclass
class StrategyStats:
    name:            str
    n_paths:         int
    mean_pnl:        float
    std_pnl:         float
    sharpe:          float           # mean / std  (per-run, not annualized)
    mean_abs_inv:    float           # average |inventory| over the path
    std_terminal_q:  float
    fill_rate:       float           # avg fills per step

    def __str__(self) -> str:
        return (f"{self.name:22s}  "
                f"PnL = {self.mean_pnl:+7.3f} +/- {self.std_pnl:6.3f}   "
                f"Sharpe = {self.sharpe:5.2f}   "
                f"<|q|> = {self.mean_abs_inv:5.2f}   "
                f"fill/step = {self.fill_rate:.3f}")


def summarize(name: str, results: list[SimulationResult]) -> StrategyStats:
    pnls = np.array([r.terminal_pnl for r in results])
    mean = float(pnls.mean())
    std = float(pnls.std(ddof=1)) if len(pnls) > 1 else 0.0
    sharpe = mean / std if std > 0 else float("nan")

    mean_abs_inv = float(np.mean([np.mean(np.abs(r.inventory)) for r in results]))
    std_terminal_q = float(np.std([r.inventory[-1] for r in results], ddof=1)) \
        if len(results) > 1 else 0.0

    # Fill rate: count of nonzero inventory changes / number of steps
    fills = 0
    steps = 0
    for r in results:
        di = np.diff(r.inventory)
        fills += int(np.count_nonzero(di))
        steps += len(di)
    fill_rate = fills / steps if steps else 0.0

    return StrategyStats(
        name=name, n_paths=len(results),
        mean_pnl=mean, std_pnl=std, sharpe=sharpe,
        mean_abs_inv=mean_abs_inv, std_terminal_q=std_terminal_q,
        fill_rate=fill_rate,
    )
