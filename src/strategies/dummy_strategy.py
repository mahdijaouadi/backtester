"""Dummy strategy for testing backtest engine."""

from typing import Dict, Tuple
from datetime import datetime
from .strategy_interface import StrategyInterface


class DummyStrategy(StrategyInterface):
    """
    Dummy strategy that does nothing.
    Used for testing that the backtest engine works correctly.
    Should produce a flat equity curve.
    """
    
    def get_updated_stop_loss(
        self,
        ticker: str,
        current_date: datetime,
        current_budget: float,
        current_positions: Dict,
        current_price: float
    ) -> float | None:
        """Return None to keep current stop loss."""
        return None
    
    def get_updated_take_profit(
        self,
        ticker: str,
        current_date: datetime,
        current_budget: float,
        current_positions: Dict,
        current_price: float
    ) -> float | None:
        """Return None to keep current take profit."""
        return None
    
    def get_out(
        self,
        ticker: str,
        current_date: datetime,
        current_budget: float,
        current_positions: Dict,
        current_price: float
    ) -> int:
        """Return 0 to never exit."""
        return 0
    
    def get_trading_signal(
        self,
        ticker: str,
        current_date: datetime,
        current_budget: float,
        current_positions: Dict,
        current_price: float
    ) -> Tuple[int, int]:
        """Return (0, 0) to never enter."""
        return (0, 0)

