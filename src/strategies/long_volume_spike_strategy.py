"""ML-based strategy using the trained spike prediction model."""

from typing import Dict, Tuple, Any, Optional
from datetime import datetime
from pathlib import Path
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
    - Loads historical data from src/tmp/backtest_data
    - Computes features on-the-fly for volume spike detection
    - Implements risk management via stop loss and take profit
    """
    
    # Data directory for historical OHLCV data
    DATA_DIR = Path(__file__).parent.parent / "tmp" / "backtest_data"
    
    # Volume z-score window for spike detection
    VOLUME_WINDOW = 20
    
    def __init__(
        self,
        ib: IB,
        model_path: str,
        timeframe: str = '1d',
        prediction_threshold: float = 0.05,
        position_size_pct: float = 0.1,
        stop_loss_pct: float = 0.05,
        take_profit_pct: float = 0.15,
        device: str = 'cpu'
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
        """
        self.adapter = ModelDataAdapter(ib=ib)
        self.model = ModelInference(model_path, device=device)
        self.timeframe = timeframe
        self.prediction_threshold = prediction_threshold
        self.position_size_pct = position_size_pct
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        
        # Store entry prices for stop loss/take profit calculation
        self._entry_prices: Dict[str, float] = {}
        
        # Cache for loaded OHLCV data (ticker -> DataFrame)
        self._ohlcv_cache: Dict[str, pd.DataFrame] = {}
        
        # Cache for computed features (ticker -> DataFrame)
        self._features_cache: Dict[str, pd.DataFrame] = {}
    
    def _load_ticker_data(self, ticker: str) -> Optional[pd.DataFrame]:
        """
        Load OHLCV data for a ticker from parquet file.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            DataFrame with OHLCV data or None if not found
        """
        if ticker in self._ohlcv_cache:
            return self._ohlcv_cache[ticker]
        
        parquet_path = self.DATA_DIR / f"{ticker}.parquet"
        if not parquet_path.exists():
            print(f"Warning: No data file found for {ticker} at {parquet_path}")
            return None
        
        try:
            df = pd.read_parquet(parquet_path)
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').reset_index(drop=True)
            self._ohlcv_cache[ticker] = df
            return df
        except Exception as e:
            print(f"Error loading data for {ticker}: {e}")
            return None
    
    def _get_features(self, ticker: str) -> Optional[pd.DataFrame]:
        """
        Get computed features for a ticker, computing if not cached.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            DataFrame with computed features or None if data not available
        """
        if ticker in self._features_cache:
            return self._features_cache[ticker]
        
        ohlcv_df = self._load_ticker_data(ticker)
        if ohlcv_df is None:
            return None
        
        try:
            features_df = self.adapter.compute_features(ohlcv_df)
            self._features_cache[ticker] = features_df
            return features_df
        except Exception as e:
            print(f"Error computing features for {ticker}: {e}")
            return None
    
    def _compute_z_vol(self, df: pd.DataFrame, current_date: datetime) -> Optional[float]:
        """
        Compute volume z-score for a specific date.
        
        Args:
            df: DataFrame with OHLCV data
            current_date: Date to compute z_vol for
            
        Returns:
            Volume z-score or None if date not found
        """
        # Find the row for current_date
        df['date'] = pd.to_datetime(df['date'])
        
        # Handle both date and datetime formats
        if hasattr(current_date, 'date'):
            target_date = pd.Timestamp(current_date.date())
        else:
            target_date = pd.Timestamp(current_date)
        
        # Get data up to and including current_date
        mask = df['date'].dt.date <= target_date.date()
        df_subset = df[mask].copy()
        
        if len(df_subset) < self.VOLUME_WINDOW:
            return None
        
        # Compute volume z-score using rolling window
        vol_ma = df_subset['volume'].rolling(window=self.VOLUME_WINDOW, min_periods=1).mean()
        vol_std = df_subset['volume'].rolling(window=self.VOLUME_WINDOW, min_periods=1).std()
        
        # Get the last row (current date)
        current_volume = df_subset['volume'].iloc[-1]
        current_ma = vol_ma.iloc[-1]
        current_std = vol_std.iloc[-1]
        
        if current_std == 0 or pd.isna(current_std):
            return 0.0
        
        z_vol = (current_volume - current_ma) / current_std
        return z_vol
    
    def _get_daily_ohlc(self, ticker: str, current_date: datetime) -> Optional[Dict[str, float]]:
        """
        Get OHLC data for a specific date.
        
        Args:
            ticker: Stock ticker symbol
            current_date: Date to get OHLC for
            
        Returns:
            Dictionary with open, high, low, close or None if not found
        """
        df = self._load_ticker_data(ticker)
        if df is None:
            return None
        
        # Handle both date and datetime formats
        if hasattr(current_date, 'date'):
            target_date = pd.Timestamp(current_date.date())
        else:
            target_date = pd.Timestamp(current_date)
        
        # Find row for current date
        mask = df['date'].dt.date == target_date.date()
        rows = df[mask]
        
        if len(rows) == 0:
            return None
        
        row = rows.iloc[0]
        return {
            'open': float(row['open']),
            'high': float(row['high']),
            'low': float(row['low']),
            'close': float(row['close']),
            'volume': float(row['volume'])
        }
    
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
            # print("Current Date:", current_date)
            # 1. Load OHLCV data and get today's values
            ohlcv_data = self._get_daily_ohlc(ticker, current_date)
            if ohlcv_data is None:
                return (0, 0)
            
            daily_open = ohlcv_data['open']
            daily_close = ohlcv_data['close']
            
            # 2. Load full data and compute z_vol
            df = self._load_ticker_data(ticker)
            if df is None:
                return (0, 0)
            
            z_vol = self._compute_z_vol(df, current_date)
            if z_vol is None:
                return (0, 0)
            
            # 3. Check volume spike conditions
            # Condition 1: Bullish day (close > open)
            is_bullish = daily_close > daily_open
            
            # Condition 2: Volume spike (z_vol > 2.5)
            is_volume_spike = z_vol > 2.5
            
            if not is_bullish or not is_volume_spike:
                # Not a valid volume spike event, don't predict
                return (0, 0)
            
            # 4. Valid volume spike detected - prepare features and model input
            features_df = self._get_features(ticker)
            if features_df is None:
                return (0, 0)
            
            # 5. Load SPY features if not already loaded
            try:
                if self.adapter._spy_features is None:
                    self.adapter.load_spy_features()
            except Exception as e:
                print(f"Error loading SPY features: {e}")
                return (0, 0)
            
            # 6. Get model input for current date
            try:
                model_input = self.adapter.get_model_input(features_df, current_date)
            except (ValueError, IndexError) as e:
                # Insufficient history for model input
                return (0, 0)
            
            # 7. Run model prediction
            prediction = self.model.predict(model_input)
            
            # 8. Entry signal: prediction exceeds threshold
            if prediction > self.prediction_threshold:
                # Calculate position size
                position_value = 500  # Fixed position size for now
                shares = int(position_value / current_price)
                
                if shares > 0:
                    # Store entry price for stop loss/take profit
                    self._entry_prices[ticker] = current_price
                    
                    print(f"[{current_date.date() if hasattr(current_date, 'date') else current_date}] "
                          f"{ticker} VOLUME SPIKE DETECTED! "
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
