"""Three competing market-making strategies.

All implement the same `quote(s, q, t, T, sigma) -> (bid, ask)` interface so
the simulator can swap them freely for head-to-head comparison.
"""
from __future__ import annotations

from dataclasses import dataclass

from as_mm.model import optimal_quotes


@dataclass
class AvellanedaStoikovMM:
    """Closed-form HJB-optimal market maker (the paper)."""
    gamma: float = 0.1   # risk aversion
    k:     float = 1.5   # liquidity / fill-rate decay

    def quote(self, s: float, q: float, t: float, T: float,
              sigma: float) -> tuple[float, float]:
        return optimal_quotes(s, q, t, T, self.gamma, sigma, self.k)


@dataclass
class SymmetricMM:
    """Risk-neutral baseline: place quotes symmetric around the MID
    (ignores inventory completely).  Uses the AS spread formula but with
    no inventory skew, so it's identical to AS at q=0 but never re-skews."""
    gamma: float = 0.1
    k:     float = 1.5

    def quote(self, s: float, q: float, t: float, T: float,
              sigma: float) -> tuple[float, float]:
        from as_mm.model import optimal_spread_total
        half = 0.5 * optimal_spread_total(t, T, self.gamma, sigma, self.k)
        return s - half, s + half


@dataclass
class ConstantSpreadMM:
    """Even simpler baseline: fixed half-spread around the mid, no
    adjustment for time-to-expiry, volatility, or inventory.  Useful to
    show what the inventory-aware AS strategy buys you."""
    half_spread: float = 0.5

    def quote(self, s: float, q: float, t: float, T: float,
              sigma: float) -> tuple[float, float]:
        return s - self.half_spread, s + self.half_spread
