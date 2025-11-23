"""Portfolio engine for tracking cash, equity, and P&L."""

from typing import List, Dict, Optional
from datetime import datetime
from dataclasses import dataclass, field


@dataclass
class Trade:
    """Represents a completed trade."""
    ticker: str
    entry_date: datetime
    exit_date: datetime
    shares: int
    entry_price: float
    exit_price: float
    pnl: float
    return_pct: float


class Portfolio:
    """Manages portfolio cash, equity, and trade history."""
    
    def __init__(self, starting_budget: float) -> None:
        """
        Initialize portfolio.
        
        Args:
            starting_budget: Initial cash amount
        """
        if starting_budget <= 0:
            raise ValueError("Starting budget must be positive")
        
        self.starting_budget = starting_budget
        self.cash = starting_budget
        self.equity_curve: List[Dict[str, float]] = []
        self.daily_pnl: List[float] = []
        self.trades: List[Trade] = []
        self.exposure: float = 0.0
    
    def update_after_trade(
        self,
        ticker: str,
        shares: int,
        price: float,
        is_buy: bool,
        trade_date: datetime
    ) -> None:
        """
        Update portfolio after a trade execution.
        
        Args:
            ticker: Stock ticker symbol
            shares: Number of shares
            price: Execution price
            is_buy: True for buy, False for sell
            trade_date: Trade execution date
        """
        cost = shares * price
        
        if is_buy:
            if cost > self.cash:
                raise ValueError(f"Insufficient cash: need {cost}, have {self.cash}")
            self.cash -= cost
            self.exposure += cost
        else:
            self.cash += cost
            self.exposure -= cost
    
    def record_trade(
        self,
        ticker: str,
        entry_date: datetime,
        exit_date: datetime,
        shares: int,
        entry_price: float,
        exit_price: float
    ) -> None:
        """
        Record a completed trade.
        
        Args:
            ticker: Stock ticker symbol
            entry_date: Entry date
            exit_date: Exit date
            shares: Number of shares
            entry_price: Entry price
            exit_price: Exit price
        """
        pnl = (exit_price - entry_price) * shares
        return_pct = ((exit_price - entry_price) / entry_price) * 100
        
        trade = Trade(
            ticker=ticker,
            entry_date=entry_date,
            exit_date=exit_date,
            shares=shares,
            entry_price=entry_price,
            exit_price=exit_price,
            pnl=pnl,
            return_pct=return_pct
        )
        
        self.trades.append(trade)
    
    def mark_to_market(
        self,
        positions: Dict[str, Dict],
        current_prices: Dict[str, float],
        timestamp: datetime
    ) -> float:
        """
        Mark portfolio to market and update equity.
        
        Args:
            positions: Dictionary of current positions
            current_prices: Dictionary of current prices by ticker
            timestamp: Current timestamp
            
        Returns:
            Current total equity
        """
        position_value = 0.0
        
        for ticker, pos_data in positions.items():
            if ticker in current_prices:
                current_price = current_prices[ticker]
                position_value += pos_data['shares'] * current_price
        
        total_equity = self.cash + position_value
        
        # Update equity curve
        self.equity_curve.append({
            'timestamp': timestamp,
            'equity': total_equity,
            'cash': self.cash,
            'exposure': position_value
        })
        
        # Calculate daily P&L
        if len(self.equity_curve) > 1:
            prev_equity = self.equity_curve[-2]['equity']
            daily_pnl = total_equity - prev_equity
            self.daily_pnl.append(daily_pnl)
        else:
            self.daily_pnl.append(0.0)
        
        return total_equity
    
    def get_current_budget(self) -> float:
        """
        Get current available cash.
        
        Returns:
            Current cash amount
        """
        return self.cash
    
    def get_total_equity(self) -> float:
        """
        Get total equity (cash + positions).
        
        Returns:
            Total equity value
        """
        if not self.equity_curve:
            return self.cash
        return self.equity_curve[-1]['equity']
    
    def get_trades(self) -> List[Trade]:
        """
        Get all completed trades.
        
        Returns:
            List of completed trades
        """
        return self.trades.copy()
    
    def get_equity_curve(self) -> List[Dict[str, float]]:
        """
        Get equity curve history.
        
        Returns:
            List of equity snapshots
        """
        return self.equity_curve.copy()

