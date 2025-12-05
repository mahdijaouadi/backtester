"""ML-based strategy using the trained spike prediction model."""

from typing import Dict, Tuple, Any, Optional
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import numpy as np
from ib_insync import IB

from .strategy_interface import StrategyInterface
from ..data_preparation.model_data_adapter import ModelDataAdapter
from ..data_preparation.model_inference import ModelInference


class LongVolumeSpikeStrategy(StrategyInterface):
    """
    Machine learning strategy using the trained MultiStreamLSTM model.
    
    The model predicts volume spike events. This strategy:
    - Uses model predictions as entry signals
    - Enters positions when prediction score exceeds threshold
    - Uses disk-based caching for scalability to 500+ tickers
    - Implements risk management via stop loss and take profit
    """
    
    # Cache directory for model inputs
    CACHE_DIR = Path(__file__).parent.parent / "tmp" / "model_inputs"
    
    def __init__(
        self,
        ib: IB,
        model_path: str,
        timeframe: str = '1d',
        prediction_threshold: float = 0.05,
        position_size_pct: float = 0.1,
        stop_loss_pct: float = 0.05,
        take_profit_pct: float = 0.15,
        device: str = 'cpu',
        clear_cache: bool = False
    ):
        """
        Initialize Long Volume Spike strategy.
        
        Args:
            ib: IBKR connection instance
            model_path: Path to the trained model file
            timeframe: Timeframe for data preparation (default '1d')
            prediction_threshold: Threshold for entry signal (default 0.5)
            position_size_pct: Percent of budget to allocate per trade (default 0.1)
            stop_loss_pct: Stop loss percentage below entry (default 0.05)
            take_profit_pct: Take profit percentage above entry (default 0.15)
            device: Device for model inference ('cpu' or 'cuda')
            clear_cache: If True, clear existing cache on init (default False)
        """
        self.adapter = ModelDataAdapter(ib=ib)
        self.model = ModelInference(model_path, device=device)
        self.timeframe = timeframe
        self.prediction_threshold = prediction_threshold
        self.position_size_pct = position_size_pct
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        
        # Ensure cache directory exists
        self.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        
        # Optionally clear cache
        if clear_cache:
            self._clear_cache()
        
        # Store entry prices for stop loss/take profit calculation
        self._entry_prices: Dict[str, float] = {}
        
        # Track which tickers have been prepared
        self._prepared_tickers: set = set()
    
    async def prepare_for_backtest(
        self,
        ticker: str,
        start_date: datetime,
        end_date: datetime
    ) -> None:
        """
        Pre-load and cache all necessary data for the backtest period.
        
        Saves model inputs to disk in src/tmp/model_inputs/{ticker}/
        for scalability with many tickers.
        
        Only computes and stores features for dates that don't already have
        cached files on disk. This enables incremental updates.
        
        Args:
            ticker: Stock ticker
            start_date: Backtest start date
            end_date: Backtest end date
        """
        ticker_cache_dir = self.CACHE_DIR / ticker
        ticker_cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Get existing cached dates
        existing_dates = set()
        if ticker_cache_dir.exists():
            for cache_file in ticker_cache_dir.glob("*.npz"):
                # Extract date from filename (e.g., "2023-01-15.npz" -> "2023-01-15")
                date_str = cache_file.stem
                try:
                    existing_dates.add(pd.Timestamp(date_str))
                except ValueError:
                    continue
        
        # Determine which dates need to be computed
        all_dates_in_range = pd.date_range(start=start_date, end=end_date, freq='D')
        missing_dates = set(all_dates_in_range) - existing_dates
        
        if not missing_dates:
            print(f"All dates already cached for {ticker}, skipping preparation")
            self._prepared_tickers.add(ticker)
            return
        
        print(f"Preparing data for {ticker}: {len(missing_dates)} new dates to cache "
              f"({len(existing_dates)} already cached)")
        
        # Load OHLCV data
        ohlcv_data = await self.adapter.load_ohlcv(
            ticker=ticker,
            timeframe=self.timeframe,
            end_date=end_date
        )
        
        # Compute features
        features_df = self.adapter.compute_features(ohlcv_data)
        
        # Load SPY features
        await self.adapter.load_spy_features(end_date)
        
        # Cache model inputs only for missing dates
        features_df['date'] = pd.to_datetime(features_df['date'])
        mask = (features_df['date'] >= pd.Timestamp(start_date)) & \
               (features_df['date'] <= pd.Timestamp(end_date))
        relevant_dates = features_df[mask]['date']
        
        # Filter to only dates that need processing
        dates_to_process = [date for date in relevant_dates if date not in existing_dates]
        skipped_count = len(relevant_dates) - len(dates_to_process)
        
        def process_date(date):
            """Process a single date and save to cache. Returns True if successful."""
            try:
                model_input = self.adapter.get_model_input(features_df, date)
                
                # Save to disk
                date_str = date.strftime('%Y-%m-%d')
                cache_file = ticker_cache_dir / f"{date_str}.npz"
                
                np.savez_compressed(
                    cache_file,
                    X_ticker_daily=model_input['X_ticker_daily'],
                    X_ticker_monthly=model_input['X_ticker_monthly'],
                    X_spy_daily=model_input['X_spy_daily']
                )
                return True
            except (ValueError, IndexError):
                # Skip dates with insufficient history
                return False
        
        # Process dates in parallel using ThreadPoolExecutor
        cached_count = 0
        max_workers = min(8, len(dates_to_process)) if dates_to_process else 1
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(process_date, date): date for date in dates_to_process}
            
            for future in as_completed(futures):
                if future.result():
                    cached_count += 1
        
        self._prepared_tickers.add(ticker)
        print(f"Cached {cached_count} new model inputs for {ticker} "
              f"(skipped {skipped_count} existing)")
    
    def _get_model_input(self, ticker: str, current_date: datetime) -> Optional[Dict[str, Any]]:
        """
        Load cached model input from disk for a ticker at a specific date.
        
        Args:
            ticker: Stock ticker
            current_date: Date to get input for
            
        Returns:
            Dictionary with model inputs or None if not found
        """
        # Try different date formats
        date_str = current_date.strftime('%Y-%m-%d')
        cache_file = self.CACHE_DIR / ticker / f"{date_str}.npz"
        
        if not cache_file.exists():
            # Try with just the date part (no time)
            if hasattr(current_date, 'date'):
                date_str = current_date.date().strftime('%Y-%m-%d')
                cache_file = self.CACHE_DIR / ticker / f"{date_str}.npz"
        
        if not cache_file.exists():
            return None
        
        # Load from disk
        try:
            with np.load(cache_file) as data:
                return {
                    'X_ticker_daily': data['X_ticker_daily'],
                    'X_ticker_monthly': data['X_ticker_monthly'],
                    'X_spy_daily': data['X_spy_daily'],
                    'date': current_date
                }
        except Exception as e:
            print(f"Error loading cache file {cache_file}: {e}")
            return None
    
    def _clear_cache(self, ticker: str = None) -> None:
        """
        Clear cached model inputs from disk.
        
        Args:
            ticker: If provided, only clear cache for this ticker.
                   If None, clear all caches.
        """
        import shutil
        
        if ticker:
            ticker_cache_dir = self.CACHE_DIR / ticker
            if ticker_cache_dir.exists():
                shutil.rmtree(ticker_cache_dir)
                print(f"Cleared cache for {ticker}")
        else:
            if self.CACHE_DIR.exists():
                shutil.rmtree(self.CACHE_DIR)
                self.CACHE_DIR.mkdir(parents=True, exist_ok=True)
                print("Cleared all model input caches")
        
        self._prepared_tickers.clear()
    
    
    def get_trading_signal(
        self,
        ticker: str,
        current_date: datetime,
        current_budget: float,
        current_positions: Dict[str, Any],
        current_price: float
    ) -> Tuple[int, int]:
        """
        Generate trading signal using model predictions.
        
        IMPORTANT: Model only predicts on volume spike events.
        Volume spike = (z_vol > 2.5) AND (close > open)
        
        Args:
            ticker: Stock ticker symbol
            current_date: Current date/time
            current_budget: Current available budget
            current_positions: Dictionary of current open positions
            current_price: Current price of the stock
        
        Returns:
            Tuple of (enter_flag, number_of_shares)
        """
        try:
            # First, check if today is a volume spike event
            # The model was trained only on volume spike days
            # We need open price to check if close > open
            # For now, we'll get it from the cached features
            
            # Get model input to access features
            model_input = self._get_model_input(ticker, current_date)
            
            if model_input is None:
                return (0, 0)
            
            # Extract features to check volume spike
            # Features order: [intra_over_atr, gap_over_atr, z_vol, top_wedge, bottom_wedge]
            ticker_daily = model_input.get('X_ticker_daily')  # (200, 5)
            if ticker_daily is None:
                return (0, 0)
            
            # Current day is last row
            current_features = ticker_daily[-1]
            intra_over_atr = current_features[0]  # log(close/open) / atr
            z_vol = current_features[2]  # Volume z-score
            
            is_volume_spike = (z_vol > 2.5) and (intra_over_atr > 0)
            
            if not is_volume_spike:
                # Not a volume spike event, don't predict
                return (0, 0)
            
            # This is a volume spike event, run model prediction
            prediction = self.model.predict(model_input)
            # print(f"[{current_date.date()}] VOLUME SPIKE! z_vol={z_vol:.2f}, "
            #       f"intra_over_atr={intra_over_atr:.4f}, prediction={prediction:.4f}")
            # Entry signal: prediction exceeds threshold
            if prediction > self.prediction_threshold:
                # Calculate position size
                # position_value = current_budget * self.position_size_pct
                position_value = 500
                shares = int(position_value / current_price)
                
                if shares > 0:
                    # Store entry price for stop loss/take profit
                    self._entry_prices[ticker] = current_price
                    
                    print(f"[{current_date.date()}] {ticker} VOLUME SPIKE DETECTED! "
                          f"z_vol={z_vol:.2f}, prediction={prediction:.4f}, "
                          f"BUY {shares} shares @ ${current_price:.2f}")
                    
                    return (1, shares)
            
            return (0, 0)
            
        except Exception as e:
            # If any error occurs, don't enter
            print(f"Error in get_trading_signal for {ticker}: {e}")
            return (0, 0)
    
    def get_out(
        self,
        ticker: str,
        current_date: datetime,
        current_budget: float,
        current_positions: Dict[str, Any],
        current_price: float
    ) -> int:
        return 0
    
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
        if ticker not in self._entry_prices:
            # No entry price recorded, use percentage of current price
            return current_price * (1 - self.stop_loss_pct)
        
        entry_price = self._entry_prices[ticker]
        stop_loss = entry_price * (1 - self.stop_loss_pct)
        
        # Implement trailing stop loss: move stop up as price increases
        # But never move it down
        if ticker in current_positions:
            position = current_positions[ticker]
            current_stop = position.get('stop_loss')
            
            if current_stop is not None:
                # Only update if new stop is higher than current stop
                trailing_stop = current_price * (1 - self.stop_loss_pct)
                if trailing_stop > current_stop:
                    return trailing_stop
                return None  # Keep current stop
        
        return stop_loss
    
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
        return None
