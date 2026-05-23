"""Event-driven simulator with Poisson and Hawkes fill models.

The mid is discretized:  S_{t+dt} = S_t + sigma * sqrt(dt) * Z,  Z ~ N(0,1).

At each step the strategy posts (bid, ask) quotes.  A fill on the bid side
occurs with probability  1 - exp(-lambda^b(delta^b) * dt)  where delta^b is
the distance of the bid below mid (the "edge" the maker collects).
Symmetric for asks.

Two fill models:

  PoissonFillModel       lambda(delta) = A * exp(-k * delta)
                         independent across time -- the AS paper assumption.

  HawkesFillModel        lambda(t, delta) = A * exp(-k * delta) * (1 + sum_{t_i < t}
                                                 alpha * exp(-beta * (t - t_i)))
                         Self-exciting: each fill raises the rate, decays
                         with rate beta.  Captures order-flow clustering
                         (Bacry-Muzy 2015).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
#  Fill models
# ---------------------------------------------------------------------------

@dataclass
class PoissonFillModel:
    """Memoryless fill intensity:  lambda(delta) = A * exp(-k * delta)."""
    A: float = 140.0
    k: float = 1.5

    def fill_prob(self, delta: float, dt: float, *, side: str = "bid",
                  t: float = 0.0) -> float:
        if delta <= 0:
            # The maker is quoting through the mid (crossing) -> always filled.
            return 1.0
        intensity = self.A * np.exp(-self.k * delta)
        return 1.0 - np.exp(-intensity * dt)

    def record_fill(self, side: str, t: float) -> None:
        pass  # Poisson is memoryless


@dataclass
class HawkesFillModel:
    """Self-exciting (Hawkes) fill model.

    Maintains a per-side decaying excitation that bumps up the base rate
    after each fill.  Captures the empirical fact that order arrivals
    cluster in time (Bacry, Mastromatteo & Muzy, 2015).
    """
    A: float = 140.0
    k: float = 1.5
    alpha: float = 0.3       # excitation jump per fill
    beta: float = 5.0        # decay rate

    # Internal state: most recent fill time per side; we keep just one
    # because the excitation decays exponentially -> a single accumulator
    # is sufficient if you bump and decay it at every step.
    _excite_bid: float = 0.0
    _excite_ask: float = 0.0
    _last_t: float = 0.0

    def _decay_to(self, t: float) -> None:
        if t <= self._last_t:
            return
        dec = np.exp(-self.beta * (t - self._last_t))
        self._excite_bid *= dec
        self._excite_ask *= dec
        self._last_t = t

    def fill_prob(self, delta: float, dt: float, *, side: str = "bid",
                  t: float = 0.0) -> float:
        self._decay_to(t)
        if delta <= 0:
            return 1.0
        excite = self._excite_bid if side == "bid" else self._excite_ask
        intensity = self.A * np.exp(-self.k * delta) * (1.0 + excite)
        return 1.0 - np.exp(-intensity * dt)

    def record_fill(self, side: str, t: float) -> None:
        self._decay_to(t)
        if side == "bid":
            self._excite_bid += self.alpha
        else:
            self._excite_ask += self.alpha


# ---------------------------------------------------------------------------
#  Simulator
# ---------------------------------------------------------------------------

@dataclass
class SimulationResult:
    times:        np.ndarray
    mids:         np.ndarray
    bids:         np.ndarray
    asks:         np.ndarray
    inventory:    np.ndarray       # q_t over time
    cash:         np.ndarray       # x_t over time
    pnl:          np.ndarray       # cash + q * mid

    @property
    def terminal_pnl(self) -> float:
        return float(self.pnl[-1])

    def inventory_variance(self) -> float:
        return float(np.var(self.inventory))


class Simulator:
    """Discrete-time event-driven Avellaneda-Stoikov simulator."""

    def __init__(self, s0: float = 100.0, T: float = 1.0, dt: float = 0.005,
                 sigma: float = 2.0, fill_model=None, seed: int = 0) -> None:
        self.s0 = s0
        self.T = T
        self.dt = dt
        self.sigma = sigma
        self.fill_model = fill_model if fill_model is not None else PoissonFillModel()
        self.rng = np.random.default_rng(seed)

    def run(self, strategy) -> SimulationResult:
        n_steps = int(round(self.T / self.dt))
        times = np.linspace(0.0, self.T, n_steps + 1)

        mids = np.empty(n_steps + 1)
        bids = np.empty(n_steps + 1)
        asks = np.empty(n_steps + 1)
        q = np.zeros(n_steps + 1)
        x = np.zeros(n_steps + 1)

        mids[0] = self.s0
        # Initial quote at t=0 with empty inventory
        bids[0], asks[0] = strategy.quote(s=self.s0, q=0.0, t=0.0,
                                          T=self.T, sigma=self.sigma)

        for i in range(n_steps):
            t = times[i]
            s = mids[i]
            qi = q[i]
            xi = x[i]

            # 1) Quote the book according to current state.
            bid, ask = strategy.quote(s=s, q=qi, t=t, T=self.T, sigma=self.sigma)
            bids[i + 1] = bid
            asks[i + 1] = ask

            # 2) Fill model: probability each side fills in this dt
            delta_b = max(s - bid, 0.0)    # distance below mid
            delta_a = max(ask - s, 0.0)    # distance above mid

            p_b = self.fill_model.fill_prob(delta_b, self.dt, side="bid", t=t)
            p_a = self.fill_model.fill_prob(delta_a, self.dt, side="ask", t=t)

            # 3) Sample fills (1 share per side per step at most)
            qi_new = qi
            xi_new = xi
            if self.rng.random() < p_b:
                qi_new += 1
                xi_new -= bid
                self.fill_model.record_fill("bid", t)
            if self.rng.random() < p_a:
                qi_new -= 1
                xi_new += ask
                self.fill_model.record_fill("ask", t)

            # 4) Advance the mid (arithmetic BM)
            mids[i + 1] = s + self.sigma * np.sqrt(self.dt) * self.rng.standard_normal()
            q[i + 1] = qi_new
            x[i + 1] = xi_new

        pnl = x + q * mids
        return SimulationResult(times=times, mids=mids, bids=bids, asks=asks,
                                inventory=q, cash=x, pnl=pnl)
