"""Scheduler for organizing backtest periods."""

from typing import List, Dict, Any
from datetime import datetime, timedelta
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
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
        Uses multithreading for parallel date processing.
        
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
        
        # Get all unique timestamps in the last 2 years
        period_dates = set()
        for df in dfs.values():
            filtered = df[df['date'] >= two_years_ago]
            period_dates.update(filtered['date'])
        
        period_dates = sorted(list(period_dates))
        
        if not period_dates:
            return []
        
        # Helper function to process a single date
        def process_date(date):
            """Process a single date and return period dict or None."""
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
            
            if prices:
                return {'timestamp': date, 'prices': prices}
            return None
        
        # Use thread pool for parallel processing
        max_workers = min(32, (os.cpu_count() or 4) * 4, len(period_dates))
        
        # Create a dict to store results with their original index for ordering
        results_dict = {}
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks with their index
            future_to_idx = {
                executor.submit(process_date, date): idx 
                for idx, date in enumerate(period_dates)
            }
            
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                result = future.result()
                if result is not None:
                    results_dict[idx] = result
        
        # Sort by original index to maintain chronological order
        periods = [results_dict[idx] for idx in sorted(results_dict.keys())]
        
        return periods
