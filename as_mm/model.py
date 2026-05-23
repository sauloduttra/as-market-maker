"""Closed-form solution of the Avellaneda-Stoikov (2008) HJB problem.

The trader maximizes the expected exponential utility of terminal wealth

    max  E[ -exp(-gamma * W_T) ]

subject to

    dS_t  = sigma * dW_t                                (mid-price BM)
    dq_t  = filled limit orders at the chosen bid/ask
    dx_t  = + ask_quote * dq^a_t  - bid_quote * dq^b_t  (cash from fills)

where fills arrive as Poisson processes with intensity that decays with the
distance from mid:  lambda(delta) = A * exp(-k * delta).

Avellaneda-Stoikov solve the resulting HJB equation and arrive at a
closed-form approximation valid in the high-frequency limit.  The two key
quantities are:

  1. The *reservation price* r(s, q, t): the trader's indifference price
     given they currently hold q shares of inventory.

         r = s  -  q * gamma * sigma^2 * (T - t)                  [eq. 9]

  2. The *total* optimal half-spread (sum of ask side + bid side):

         delta^a + delta^b
           = gamma * sigma^2 * (T - t)  +  (2/gamma) * ln(1 + gamma/k)   [eq. 10]

In their high-frequency limit they place the symmetric half-spreads around
the reservation price, NOT around the mid.  So the inventory skew enters
through r, not through asymmetric half-spreads.

References
----------
Avellaneda, M. & Stoikov, S. (2008).  "High-frequency trading in a limit
order book."  Quantitative Finance 8(3): 217-224.
"""
from __future__ import annotations

import math


def reservation_price(s: float, q: float, t: float, T: float,
                      gamma: float, sigma: float) -> float:
    """Inventory-adjusted "fair value".

    Long inventory (q > 0) -> r < s  -> trader wants to sell, so they
    quote lower than the public mid.
    """
    if t > T:
        raise ValueError("t must be <= T")
    return s - q * gamma * sigma * sigma * (T - t)


def optimal_spread_total(t: float, T: float, gamma: float, sigma: float,
                         k: float) -> float:
    """The full *quoted* spread  delta^a + delta^b  around the reservation price.

    Decomposes into two terms:
      - gamma * sigma^2 * (T-t):  diffusion / inventory-risk term
      - (2/gamma) * ln(1 + gamma/k):  liquidity / competition term
    """
    if t > T:
        raise ValueError("t must be <= T")
    if k <= 0:
        raise ValueError("k must be > 0")
    if gamma <= 0:
        raise ValueError("gamma must be > 0  (use SymmetricMM for risk-neutral)")
    return gamma * sigma * sigma * (T - t) + (2.0 / gamma) * math.log(1.0 + gamma / k)


def optimal_quotes(s: float, q: float, t: float, T: float, gamma: float,
                   sigma: float, k: float) -> tuple[float, float]:
    """Return (bid_quote, ask_quote) for the Avellaneda-Stoikov optimal MM.

    Quotes are SYMMETRIC about the reservation price (NOT about the mid).
    All inventory skew lives in r.
    """
    r = reservation_price(s, q, t, T, gamma, sigma)
    total = optimal_spread_total(t, T, gamma, sigma, k)
    half = 0.5 * total
    return r - half, r + half


# ---------------------------------------------------------------------------
#  Limiting cases (useful for tests and for building intuition)
# ---------------------------------------------------------------------------

def spread_diffusion_term(t: float, T: float, gamma: float, sigma: float) -> float:
    """Risk-aversion piece of the spread.  -> 0 as t -> T (no terminal risk)."""
    return gamma * sigma * sigma * (T - t)


def spread_liquidity_term(gamma: float, k: float) -> float:
    """Competition / liquidity piece.  In the limit k -> infinity this -> 0
    (markets are infinitely competitive) and the spread becomes the pure
    risk-aversion piece."""
    return (2.0 / gamma) * math.log(1.0 + gamma / k)
