"""Scheduler for organizing backtest periods."""

from typing import List, Dict, Any
from datetime import datetime, timedelta
import pandas as pd
from ..utils.timeframes import get_timeframe_delta


class Scheduler:
    """Organizes historical data into discrete backtest periods."""
    
    def __init__(
        self,
        timeframe: str,
        tickers: List[str],
        historical_data: Dict[str, List[Dict[str, Any]]]
    ) -> None:
        """
        Initialize scheduler.
        
        Args:
            timeframe: Timeframe string (e.g., '5m', '1h', '1d')
            tickers: List of ticker symbols
            historical_data: Dictionary of historical data by ticker
        """
        self.timeframe = timeframe
        self.tickers = tickers
        self.historical_data = historical_data
        self.period_delta = get_timeframe_delta(timeframe)
    
    def prepare_periods(self) -> List[Dict[str, Any]]:
        """
        Prepare periods for backtesting (last 2 years).
        
        Returns:
            List of period dictionaries with timestamp and prices
        """
        # Convert all data to DataFrames
        dfs: Dict[str, pd.DataFrame] = {}
        
        for ticker in self.tickers:
            if ticker not in self.historical_data:
                continue
            
            data = self.historical_data[ticker]
            if not data:
                continue
            
            df = pd.DataFrame(data)
            
            # Check if required columns exist
            if 'date' not in df.columns:
                raise ValueError(
                    f"Missing 'date' column in data for {ticker}. "
                    f"Available columns: {list(df.columns)}"
                )
            
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')
            dfs[ticker] = df
        
        if not dfs:
            return []
        
        # Find common date range (intersection of all tickers)
        all_dates = []
        for df in dfs.values():
            all_dates.extend(df['date'].tolist())
        
        if not all_dates:
            return []
        
        # Get last 2 years
        max_date = max(all_dates)
        two_years_ago = max_date - timedelta(days=730)
        
        # Filter to last 2 years and create periods
        periods: List[Dict[str, Any]] = []
        
        # Get all unique timestamps in the last 2 years
        period_dates = set()
        for df in dfs.values():
            filtered = df[df['date'] >= two_years_ago]
            period_dates.update(filtered['date'])
        
        period_dates = sorted(list(period_dates))
        
        # Create periods
        for date in period_dates:
            prices: Dict[str, Dict[str, float]] = {}
            
            for ticker, df in dfs.items():
                # Find the closest bar for this timestamp
                filtered = df[df['date'] <= date]
                if not filtered.empty:
                    closest_bar = filtered.iloc[-1]
                    prices[ticker] = {
                        'open': float(closest_bar['open']),
                        'high': float(closest_bar['high']),
                        'low': float(closest_bar['low']),
                        'close': float(closest_bar['close']),
                        'volume': int(closest_bar['volume'])
                    }
            
            if prices:  # Only add period if we have data for at least one ticker
                periods.append({
                    'timestamp': date,
                    'prices': prices
                })
        
        return periods

