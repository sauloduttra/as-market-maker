"""as-market-maker - Avellaneda & Stoikov (2008) optimal market making.

Implements the closed-form HJB solution from
"High-frequency trading in a limit order book" along with:
  - Poisson and Hawkes process fill models
  - Three competing strategies (AS / Symmetric / Constant)
  - Monte Carlo simulator with inventory + cash + P&L tracking
"""
from as_mm.model import (
    optimal_quotes,
    optimal_spread_total,
    reservation_price,
)
from as_mm.simulator import (
    HawkesFillModel,
    PoissonFillModel,
    Simulator,
    SimulationResult,
)
from as_mm.strategies import (
    AvellanedaStoikovMM,
    ConstantSpreadMM,
    SymmetricMM,
)

__all__ = [
    "reservation_price",
    "optimal_spread_total",
    "optimal_quotes",
    "PoissonFillModel",
    "HawkesFillModel",
    "Simulator",
    "SimulationResult",
    "AvellanedaStoikovMM",
    "SymmetricMM",
    "ConstantSpreadMM",
]

__version__ = "0.1.0"
