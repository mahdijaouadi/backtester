"""Strategy interface that all strategies must implement."""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Any
from datetime import datetime


class StrategyInterface(ABC):
    """Base interface for all trading strategies."""
    
    @abstractmethod
    def get_updated_stop_loss(
        self,
        ticker: str,
        current_date: datetime,
        current_budget: float,
        current_positions: Dict[str, Any],
        current_price: float
    ) -> float | None:
        """
        Get updated stop loss for a position.
        
        Args:
            ticker: Stock ticker symbol
            current_date: Current date/time
            current_budget: Current available budget
            current_positions: Dictionary of current open positions
            current_price: Current price of the stock
            
        Returns:
            New stop loss value or None to keep current
        """
        pass
    
    @abstractmethod
    def get_updated_take_profit(
        self,
        ticker: str,
        current_date: datetime,
        current_budget: float,
        current_positions: Dict[str, Any],
        current_price: float
    ) -> float | None:
        """
        Get updated take profit for a position.
        
        Args:
            ticker: Stock ticker symbol
            current_date: Current date/time
            current_budget: Current available budget
            current_positions: Dictionary of current open positions
            current_price: Current price of the stock
            
        Returns:
            New take profit value or None to keep current
        """
        pass
    
    @abstractmethod
    def get_out(
        self,
        ticker: str,
        current_date: datetime,
        current_budget: float,
        current_positions: Dict[str, Any],
        current_price: float
    ) -> int:
        """
        Determine if we should exit a position.
        
        Args:
            ticker: Stock ticker symbol
            current_date: Current date/time
            current_budget: Current available budget
            current_positions: Dictionary of current open positions
            current_price: Current price of the stock
            
        Returns:
            1 to exit, 0 to hold
        """
        pass
    
    @abstractmethod
    def get_trading_signal(
        self,
        ticker: str,
        current_date: datetime,
        current_budget: float,
        current_positions: Dict[str, Any],
        current_price: float
    ) -> Tuple[int, int]:
        """
        Get trading signal for entering a position.
        
        Args:
            ticker: Stock ticker symbol
            current_date: Current date/time
            current_budget: Current available budget
            current_positions: Dictionary of current open positions
            current_price: Current price of the stock
            
        Returns:
            Tuple of (enter_flag, number_of_shares)
            enter_flag: 1 to enter, 0 to skip
            number_of_shares: Number of shares to buy
        """
        pass

