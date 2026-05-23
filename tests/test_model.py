"""Closed-form sanity checks of the Avellaneda-Stoikov formulas."""
from __future__ import annotations

import math

import pytest

from as_mm.model import (
    optimal_quotes,
    optimal_spread_total,
    reservation_price,
    spread_diffusion_term,
    spread_liquidity_term,
)


# ---------------------------------------------------------------------------
#  Reservation price
# ---------------------------------------------------------------------------

def test_reservation_at_zero_inventory_equals_mid():
    """With no inventory there is no skew: r == s."""
    assert reservation_price(s=100.0, q=0, t=0.0, T=1.0,
                             gamma=0.1, sigma=2.0) == 100.0


def test_long_inventory_lowers_reservation():
    """If you are long, you want to sell -> quote lower -> r < s."""
    r = reservation_price(s=100.0, q=+10, t=0.0, T=1.0, gamma=0.1, sigma=2.0)
    assert r < 100.0


def test_short_inventory_raises_reservation():
    """If you are short, you want to buy back -> quote higher -> r > s."""
    r = reservation_price(s=100.0, q=-10, t=0.0, T=1.0, gamma=0.1, sigma=2.0)
    assert r > 100.0


def test_reservation_skew_scales_linearly_with_inventory():
    """Eq. 9 is linear in q -> doubling inventory doubles the skew."""
    s = 100.0
    skew_1 = s - reservation_price(s, 1, 0.0, 1.0, 0.1, 2.0)
    skew_2 = s - reservation_price(s, 2, 0.0, 1.0, 0.1, 2.0)
    assert math.isclose(skew_2, 2 * skew_1)


def test_reservation_skew_shrinks_to_zero_at_terminal():
    """As t -> T, (T-t) -> 0  ->  r -> s (no inventory risk left)."""
    r = reservation_price(100.0, 10, t=0.999, T=1.0, gamma=0.1, sigma=2.0)
    assert abs(r - 100.0) < 0.01


# ---------------------------------------------------------------------------
#  Spread decomposition
# ---------------------------------------------------------------------------

def test_total_spread_is_sum_of_two_terms():
    diff = spread_diffusion_term(0.0, 1.0, 0.1, 2.0)
    liq  = spread_liquidity_term(0.1, 1.5)
    tot  = optimal_spread_total(0.0, 1.0, 0.1, 2.0, 1.5)
    assert math.isclose(diff + liq, tot)


def test_diffusion_term_vanishes_at_terminal():
    """At t = T the risk-aversion piece vanishes (no future to hedge)."""
    assert spread_diffusion_term(1.0, 1.0, 0.1, 2.0) == 0.0


def test_higher_volatility_widens_spread():
    """Spread is monotone in sigma."""
    s1 = optimal_spread_total(0.0, 1.0, 0.1, sigma=1.0, k=1.5)
    s2 = optimal_spread_total(0.0, 1.0, 0.1, sigma=3.0, k=1.5)
    assert s2 > s1


def test_higher_liquidity_tightens_spread():
    """Larger k means fills arrive even at thin distances -> tighter spread."""
    s1 = optimal_spread_total(0.0, 1.0, 0.1, 2.0, k=0.5)
    s2 = optimal_spread_total(0.0, 1.0, 0.1, 2.0, k=5.0)
    assert s2 < s1


def test_invalid_t_raises():
    with pytest.raises(ValueError):
        reservation_price(100.0, 0, t=1.5, T=1.0, gamma=0.1, sigma=2.0)
    with pytest.raises(ValueError):
        optimal_spread_total(t=1.5, T=1.0, gamma=0.1, sigma=2.0, k=1.5)


def test_invalid_gamma_raises():
    with pytest.raises(ValueError):
        optimal_spread_total(0.0, 1.0, gamma=0.0, sigma=2.0, k=1.5)


# ---------------------------------------------------------------------------
#  Quote placement
# ---------------------------------------------------------------------------

def test_quotes_symmetric_about_reservation():
    bid, ask = optimal_quotes(100.0, q=5, t=0.0, T=1.0,
                              gamma=0.1, sigma=2.0, k=1.5)
    r = reservation_price(100.0, 5, 0.0, 1.0, 0.1, 2.0)
    # equidistant from r
    assert math.isclose(r - bid, ask - r, rel_tol=1e-9, abs_tol=1e-9)


def test_quotes_at_zero_inventory_centered_on_mid():
    bid, ask = optimal_quotes(100.0, q=0, t=0.0, T=1.0,
                              gamma=0.1, sigma=2.0, k=1.5)
    mid_of_quotes = 0.5 * (bid + ask)
    assert math.isclose(mid_of_quotes, 100.0, abs_tol=1e-9)


def test_long_inventory_skews_quotes_down():
    bid, ask = optimal_quotes(100.0, q=+10, t=0.0, T=1.0,
                              gamma=0.1, sigma=2.0, k=1.5)
    # midpoint of quotes lies BELOW the public mid -> trader will hit asks faster
    assert 0.5 * (bid + ask) < 100.0


def test_short_inventory_skews_quotes_up():
    bid, ask = optimal_quotes(100.0, q=-10, t=0.0, T=1.0,
                              gamma=0.1, sigma=2.0, k=1.5)
    assert 0.5 * (bid + ask) > 100.0
