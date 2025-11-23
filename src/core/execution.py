"""Execution engine for order fills and trade execution."""

from typing import Dict, Optional
from datetime import datetime
from .position_manager import PositionManager, Position
from .portfolio import Portfolio


class ExecutionEngine:
    """Handles order execution and fills."""
    
    def __init__(
        self,
        position_manager: PositionManager,
        portfolio: Portfolio
    ) -> None:
        """
        Initialize execution engine.
        
        Args:
            position_manager: Position manager instance
            portfolio: Portfolio instance
        """
        self.position_manager = position_manager
        self.portfolio = portfolio
    
    def execute_buy(
        self,
        ticker: str,
        shares: int,
        price: float,
        execution_date: datetime,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None
    ) -> bool:
        """
        Execute a buy order.
        
        Args:
            ticker: Stock ticker symbol
            shares: Number of shares to buy
            price: Execution price (next period open)
            execution_date: Execution date/time
            stop_loss: Stop loss price (optional)
            take_profit: Take profit price (optional)
            
        Returns:
            True if executed, False if insufficient funds
        """
        cost = shares * price
        
        if cost > self.portfolio.get_current_budget():
            return False
        
        # Update portfolio
        self.portfolio.update_after_trade(
            ticker=ticker,
            shares=shares,
            price=price,
            is_buy=True,
            trade_date=execution_date
        )
        
        # Add position
        self.position_manager.add_position(
            ticker=ticker,
            shares=shares,
            entry_price=price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            entry_date=execution_date
        )
        
        return True
    
    def execute_sell(
        self,
        ticker: str,
        price: float,
        execution_date: datetime,
        reason: str = 'manual'
    ) -> Optional[Position]:
        """
        Execute a sell order.
        
        Args:
            ticker: Stock ticker symbol
            price: Execution price (next period open)
            execution_date: Execution date/time
            reason: Reason for exit ('stop_loss', 'take_profit', 'manual')
            
        Returns:
            Closed position or None if position not found
        """
        position = self.position_manager.get_position(ticker)
        if not position:
            return None
        
        # Update portfolio
        self.portfolio.update_after_trade(
            ticker=ticker,
            shares=position.shares,
            price=price,
            is_buy=False,
            trade_date=execution_date
        )
        
        # Record trade
        self.portfolio.record_trade(
            ticker=ticker,
            entry_date=position.entry_date,
            exit_date=execution_date,
            shares=position.shares,
            entry_price=position.entry_price,
            exit_price=price
        )
        
        # Close position
        closed_position = self.position_manager.close_position(ticker)
        
        return closed_position
    
    def check_and_execute_exits(
        self,
        current_prices: Dict[str, float],
        execution_date: datetime
    ) -> Dict[str, str]:
        """
        Check exit conditions and execute exits if needed.
        
        Args:
            current_prices: Dictionary of current prices by ticker
            execution_date: Current execution date/time
            
        Returns:
            Dictionary of executed exits: {ticker: reason}
        """
        executed_exits: Dict[str, str] = {}
        positions = self.position_manager.get_all_positions()
        
        for ticker, position in positions.items():
            if ticker not in current_prices:
                continue
            
            current_price = current_prices[ticker]
            exit_reason = self.position_manager.check_exit_conditions(
                ticker, current_price
            )
            
            if exit_reason:
                # Execute exit at current price (simplified: using current price)
                self.execute_sell(ticker, current_price, execution_date, exit_reason)
                executed_exits[ticker] = exit_reason
        
        return executed_exits

