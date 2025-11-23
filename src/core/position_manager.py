"""Position manager for tracking open positions."""

from typing import Dict, List, Optional
from datetime import datetime
from dataclasses import dataclass, field


@dataclass
class Position:
    """Represents a single trading position."""
    ticker: str
    shares: int
    entry_price: float
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    entry_date: datetime = field(default_factory=datetime.now)


class PositionManager:
    """Manages all open trading positions."""
    
    def __init__(self) -> None:
        """Initialize position manager with empty positions."""
        self.positions: Dict[str, Position] = {}
    
    def add_position(
        self,
        ticker: str,
        shares: int,
        entry_price: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        entry_date: Optional[datetime] = None
    ) -> None:
        """
        Add a new position.
        
        Args:
            ticker: Stock ticker symbol
            shares: Number of shares
            entry_price: Entry price per share
            stop_loss: Stop loss price (optional)
            take_profit: Take profit price (optional)
            entry_date: Entry date/time (defaults to now)
            
        Raises:
            ValueError: If position already exists or shares <= 0
        """
        if ticker in self.positions:
            raise ValueError(f"Position for {ticker} already exists")
        if shares <= 0:
            raise ValueError("Shares must be positive")
        
        self.positions[ticker] = Position(
            ticker=ticker,
            shares=shares,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            entry_date=entry_date or datetime.now()
        )
    
    def close_position(self, ticker: str) -> Optional[Position]:
        """
        Close a position.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Closed position or None if not found
        """
        return self.positions.pop(ticker, None)
    
    def get_position(self, ticker: str) -> Optional[Position]:
        """
        Get a position by ticker.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Position or None if not found
        """
        return self.positions.get(ticker)
    
    def update_stop_loss(self, ticker: str, new_stop_loss: float) -> None:
        """
        Update stop loss for a position.
        
        Args:
            ticker: Stock ticker symbol
            new_stop_loss: New stop loss price
            
        Raises:
            ValueError: If position not found
        """
        if ticker not in self.positions:
            raise ValueError(f"Position for {ticker} not found")
        self.positions[ticker].stop_loss = new_stop_loss
    
    def update_take_profit(self, ticker: str, new_take_profit: float) -> None:
        """
        Update take profit for a position.
        
        Args:
            ticker: Stock ticker symbol
            new_take_profit: New take profit price
            
        Raises:
            ValueError: If position not found
        """
        if ticker not in self.positions:
            raise ValueError(f"Position for {ticker} not found")
        self.positions[ticker].take_profit = new_take_profit
    
    def check_exit_conditions(
        self,
        ticker: str,
        current_price: float
    ) -> Optional[str]:
        """
        Check if stop loss or take profit conditions are met.
        
        Args:
            ticker: Stock ticker symbol
            current_price: Current market price
            
        Returns:
            'stop_loss' if SL hit, 'take_profit' if TP hit, None otherwise
        """
        position = self.get_position(ticker)
        if not position:
            return None
        
        if position.stop_loss is not None and current_price <= position.stop_loss:
            return 'stop_loss'
        
        if position.take_profit is not None and current_price >= position.take_profit:
            return 'take_profit'
        
        return None
    
    def get_all_positions(self) -> Dict[str, Position]:
        """
        Get all open positions.
        
        Returns:
            Dictionary of all positions
        """
        return self.positions.copy()
    
    def has_position(self, ticker: str) -> bool:
        """
        Check if a position exists.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            True if position exists, False otherwise
        """
        return ticker in self.positions
    
    def get_positions_dict(self) -> Dict[str, Dict]:
        """
        Get all positions as dictionaries for strategy interface.
        
        Returns:
            Dictionary of position data
        """
        return {
            ticker: {
                'ticker': pos.ticker,
                'shares': pos.shares,
                'entry_price': pos.entry_price,
                'stop_loss': pos.stop_loss,
                'take_profit': pos.take_profit,
                'entry_date': pos.entry_date
            }
            for ticker, pos in self.positions.items()
        }

