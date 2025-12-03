"""Main backtest orchestrator."""

from typing import List, Dict, Any, Optional
from datetime import datetime
from ib_insync import IB
from ..data.ibkr_data_fetcher import fetch_ohlcv
from ..utils.timeframes import get_bar_size_setting
from ..strategies.strategy_interface import StrategyInterface
from .position_manager import PositionManager
from .portfolio import Portfolio
from .execution import ExecutionEngine
from .scheduler import Scheduler
from .report import ReportBuilder


class BacktestRunner:
    """Main backtest orchestrator that runs the entire backtest."""
    
    def __init__(
        self,
        tickers: List[str],
        timeframe: str,
        starting_budget: float,
        strategy: StrategyInterface,
        ib: Optional[IB] = None
    ) -> None:
        """
        Initialize backtest runner.
        
        Args:
            tickers: List of ticker symbols to backtest
            timeframe: Timeframe string (e.g., '5m', '1h', '1d')
            starting_budget: Initial capital
            strategy: Strategy instance implementing StrategyInterface
            ib: Optional IBKR connection (will create if not provided)
        """
        if not tickers:
            raise ValueError("At least one ticker must be provided")
        if starting_budget <= 0:
            raise ValueError("Starting budget must be positive")
        
        self.tickers = tickers
        self.timeframe = timeframe
        self.starting_budget = starting_budget
        self.strategy = strategy
        self.ib = ib
        
        # Initialize components
        self.position_manager = PositionManager()
        self.portfolio = Portfolio(starting_budget)
        self.execution_engine = ExecutionEngine(
            self.position_manager,
            self.portfolio
        )
        self.report_builder = ReportBuilder(self.portfolio)
    
    async def run(self) -> Dict[str, Any]:
        """
        Run the backtest.
        
        Returns:
            Complete backtest report dictionary
        """
        # Fetch historical data
        historical_data = await self._fetch_historical_data()
        
        # Check if we got any data
        if not historical_data:
            raise ValueError(
                "No historical data fetched for any ticker. "
                "Check IBKR connection and data permissions."
            )
        
        # Prepare periods (last 2 years)
        scheduler = Scheduler(
            timeframe=self.timeframe,
            tickers=self.tickers,
            historical_data=historical_data
        )
        periods = scheduler.prepare_periods()
        
        if not periods:
            raise ValueError(
                "No periods available for backtesting. "
                "Check that historical data contains at least 2 years of data."
            )
        
        # Main backtest loop
        for period in periods:
            timestamp = period['timestamp']
            prices = period['prices']
            
            # Get current prices (using close price for simplicity)
            current_prices = {
                ticker: price_data['close']
                for ticker, price_data in prices.items()
            }
            
            # 1. Check exit conditions (SL/TP)
            executed_exits = self.execution_engine.check_and_execute_exits(
                current_prices, timestamp
            )
            
            # 2. Update existing positions (stop loss, take profit, exit signals)
            positions_dict = self.position_manager.get_positions_dict()
            for ticker in list(positions_dict.keys()):
                if ticker not in current_prices:
                    continue
                
                # Update stop loss
                new_sl = self.strategy.get_updated_stop_loss(
                    ticker=ticker,
                    current_date=timestamp,
                    current_budget=self.portfolio.get_current_budget(),
                    current_positions=positions_dict,
                    current_price=current_prices[ticker]
                )
                if new_sl is not None:
                    self.position_manager.update_stop_loss(ticker, new_sl)
                
                # Update take profit
                new_tp = self.strategy.get_updated_take_profit(
                    ticker=ticker,
                    current_date=timestamp,
                    current_budget=self.portfolio.get_current_budget(),
                    current_positions=positions_dict,
                    current_price=current_prices[ticker]
                )
                if new_tp is not None:
                    self.position_manager.update_take_profit(ticker, new_tp)
                
                # Check exit signal
                should_exit = self.strategy.get_out(
                    ticker=ticker,
                    current_date=timestamp,
                    current_budget=self.portfolio.get_current_budget(),
                    current_positions=positions_dict,
                    current_price=current_prices[ticker]
                )
                if should_exit == 1:
                    # Execute exit at next period open (simplified: using current close)
                    self.execution_engine.execute_sell(
                        ticker=ticker,
                        price=current_prices[ticker],
                        execution_date=timestamp,
                        reason='strategy_exit'
                    )
            
            # 3. Get trading signals for new positions
            positions_dict = self.position_manager.get_positions_dict()
            for ticker in self.tickers:
                # Skip if already in a position
                if self.position_manager.has_position(ticker):
                    continue
                
                if ticker not in current_prices:
                    continue
                
                # Get trading signal
                enter_flag, shares = self.strategy.get_trading_signal(
                    ticker=ticker,
                    current_date=timestamp,
                    current_budget=self.portfolio.get_current_budget(),
                    current_positions=positions_dict,
                    current_price=current_prices[ticker]
                )
                
                if enter_flag == 1 and shares > 0:
                    # Execute buy at next period open (simplified: using current close)
                    entry_price = current_prices[ticker]
                    
                    # Get initial stop loss and take profit from strategy
                    # (We'll set them after entry, but strategy can provide initial values)
                    self.execution_engine.execute_buy(
                        ticker=ticker,
                        shares=shares,
                        price=entry_price,
                        execution_date=timestamp,
                        stop_loss=None,  # Strategy will update these
                        take_profit=None
                    )
                    
                    # Set initial SL/TP if strategy provides them
                    if self.position_manager.has_position(ticker):
                        positions_dict = self.position_manager.get_positions_dict()
                        new_sl = self.strategy.get_updated_stop_loss(
                            ticker=ticker,
                            current_date=timestamp,
                            current_budget=self.portfolio.get_current_budget(),
                            current_positions=positions_dict,
                            current_price=current_prices[ticker]
                        )
                        if new_sl is not None:
                            self.position_manager.update_stop_loss(ticker, new_sl)
                        
                        new_tp = self.strategy.get_updated_take_profit(
                            ticker=ticker,
                            current_date=timestamp,
                            current_budget=self.portfolio.get_current_budget(),
                            current_positions=positions_dict,
                            current_price=current_prices[ticker]
                        )
                        if new_tp is not None:
                            self.position_manager.update_take_profit(ticker, new_tp)
            
            # 4. Mark to market
            positions_dict = self.position_manager.get_positions_dict()
            self.portfolio.mark_to_market(
                positions=positions_dict,
                current_prices=current_prices,
                timestamp=timestamp
            )
        
        # Build and return report
        report = self.report_builder.build_report()
        return report
    
    async def _fetch_historical_data(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        Fetch historical data for all tickers.
        
        Returns:
            Dictionary of historical data by ticker
        """
        if self.ib is None:
            raise ValueError(
                "IBKR connection required. Please provide 'ib' parameter "
                "or connect to IBKR first."
            )
        
        if not self.ib.isConnected():
            raise ValueError("IBKR connection is not active")
        
        historical_data: Dict[str, List[Dict[str, Any]]] = {}
        bar_size = get_bar_size_setting(self.timeframe)
        
        # Fetch 2+ years of data (IBKR requires 'Y' for durations > 365 days)
        duration = '2 Y'
        
        for ticker in self.tickers:
            try:
                data = await fetch_ohlcv(
                    ib=self.ib,
                    symbol=ticker,
                    endDateTime='',
                    durationStr=duration,
                    barSizeSetting=bar_size,
                    whatToShow='TRADES',
                    useRTH=True,
                    formatDate=1,
                    keepUpToDate=False
                )
                historical_data[ticker] = data
            except Exception as e:
                print(f"Warning: Failed to fetch data for {ticker}: {e}")
                continue
        
        return historical_data

