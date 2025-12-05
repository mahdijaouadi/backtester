"""Model data adapter matching the trained model's feature engineering.

This adapter replicates the exact feature engineering pipeline used during
model training to ensure consistent data distribution for inference.
"""

from typing import Dict, Any, Optional
from datetime import datetime
from pathlib import Path
import json
import pandas as pd
import numpy as np
from ib_insync import IB

from .base_adapter import DataPreparationAdapter
from ..data.ibkr_data_fetcher import fetch_ohlcv
from ..utils.timeframes import get_bar_size_setting


class ModelDataAdapter(DataPreparationAdapter):
    """
    Data preparation adapter for the trained MultiStreamLSTM model.
    
    Replicates feature engineering from model_code/data_construction/feature_engineering.py
    to ensure model sees the same data distribution it was trained on.
    
    Produces three time-series inputs:
    - Ticker daily: (200, 5) - ATR-normalized moves, volume z-score, candle anatomy
    - Ticker monthly: (36, 1) - ATR-normalized monthly returns
    - SPY daily: (200, 2) - ATR-normalized returns, volatility
    """
    
    # Configuration constants matching training pipeline
    ATR_WINDOW_DAILY = 14
    ATR_WINDOW_MONTHLY = 6
    ATR_FLOOR = 1e-4
    VOLUME_WINDOW = 20
    DAILY_WINDOW = 200
    MONTHLY_WINDOW = 36
    SPY_DAILY_WINDOW = 200
    
    def __init__(self, ib: Optional[IB] = None, normalization_stats_path: Optional[str] = None):
        """
        Initialize ModelDataAdapter.
        
        Args:
            ib: Optional IBKR connection
            normalization_stats_path: Path to normalization stats JSON file
                                     (default: ml_spike/normalization_stats.json)
        """
        super().__init__(ib)
        self._spy_features: Optional[pd.DataFrame] = None
        
        # Load normalization stats
        if normalization_stats_path is None:
            normalization_stats_path = "ai_models/long_volume_spike/normalization_stats.json"
        
        self.norm_stats = self._load_normalization_stats(normalization_stats_path)
        self.epsilon = 1e-6
    
    async def load_ohlcv(
        self,
        ticker: str,
        timeframe: str,
        end_date: Optional[datetime] = None
    ) -> pd.DataFrame:
        """Load OHLCV data for the last 10 years."""
        if self.ib is None:
            raise ValueError("IBKR connection required. Please provide 'ib' parameter.")
        
        if not self.ib.isConnected():
            raise ValueError("IBKR connection is not active")
        
        # Check cache
        cache_key = self._cache_key(ticker, timeframe)
        if cache_key in self._cached_data:
            return self._cached_data[cache_key].copy()
        
        # Get IBKR bar size setting
        bar_size = get_bar_size_setting(timeframe)
        
        # Format end date
        end_datetime_str = ''
        if end_date is not None:
            end_datetime_str = end_date.strftime('%Y%m%d %H:%M:%S')
        
        # Fetch 10 years of data
        data = await fetch_ohlcv(
            ib=self.ib,
            symbol=ticker,
            endDateTime=end_datetime_str,
            durationStr='10 Y',
            barSizeSetting=bar_size,
            whatToShow='TRADES',
            useRTH=True,
            formatDate=1,
            keepUpToDate=False
        )
        
        if not data:
            raise ValueError(f"No data returned for {ticker}")
        
        # Convert to DataFrame
        df = pd.DataFrame(data)
        df['date'] = pd.to_datetime(df['date'])
        df.set_index('date', inplace=True)
        df.sort_index(inplace=True)
        
        # Cache the data
        self._cached_data[cache_key] = df.copy()
        
        return df
    
    def compute_features(self, ohlcv_data: pd.DataFrame) -> pd.DataFrame:
        """
        Compute all features matching the training pipeline.
        
        Args:
            ohlcv_data: DataFrame with OHLCV data
            
        Returns:
            DataFrame with daily and monthly features
        """
        df = ohlcv_data.copy()
        df = df.reset_index()
        
        # Compute daily features
        df = self._compute_daily_features(df)
        
        return df
    
    def _compute_daily_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute daily features matching training pipeline."""
        # 1. ATR
        df['atr'] = self._compute_atr(df, self.ATR_WINDOW_DAILY)
        
        # 2. Price move features
        df['log_intra'] = np.log(df['close'] / df['open'])
        df['log_gap'] = np.log(df['open'] / df['close'].shift(1))
        df['intra_over_atr'] = df['log_intra'] / df['atr']
        df['gap_over_atr'] = df['log_gap'] / df['atr']
        
        # 3. Volume features
        df['vol_ma_20'] = df['volume'].rolling(window=self.VOLUME_WINDOW, min_periods=1).mean()
        df['vol_std_20'] = df['volume'].rolling(window=self.VOLUME_WINDOW, min_periods=1).std()
        df['z_vol'] = (df['volume'] - df['vol_ma_20']) / df['vol_std_20'].replace(0, np.nan)
        df['z_vol'] = df['z_vol'].fillna(0.0)
        
        # 4. Candle anatomy features
        rng = df['high'] - df['low']
        epsilon = 1e-8
        rng_safe = rng.where(rng != 0, epsilon)
        bullish = df['close'] > df['open']
        
        df['top_wedge'] = np.where(
            bullish,
            (df['high'] - df['close']) / rng_safe,
            (df['high'] - df['open']) / rng_safe
        )
        
        df['bottom_wedge'] = np.where(
            bullish,
            (df['open'] - df['low']) / rng_safe,
            (df['close'] - df['low']) / rng_safe
        )
        
        return df
    
    def _compute_atr(self, df: pd.DataFrame, window: int) -> pd.Series:
        """Compute Average True Range with floor."""
        high_low = df['high'] - df['low']
        high_close_prev = abs(df['high'] - df['close'].shift(1))
        low_close_prev = abs(df['low'] - df['close'].shift(1))
        
        tr = pd.concat([high_low, high_close_prev, low_close_prev], axis=1).max(axis=1)
        atr = tr.rolling(window=window, min_periods=1).mean()
        atr = atr.clip(lower=self.ATR_FLOOR)
        
        return atr
    
    def _resample_to_monthly(self, df_daily: pd.DataFrame) -> pd.DataFrame:
        """Resample daily OHLCV to monthly bars."""
        df = df_daily.copy()
        df = df.set_index('date')
        
        # Resample to monthly
        monthly = pd.DataFrame({
            'open': df['open'].resample('ME').first(),
            'high': df['high'].resample('ME').max(),
            'low': df['low'].resample('ME').min(),
            'close': df['close'].resample('ME').last(),
            'volume': df['volume'].resample('ME').sum()
        })
        
        monthly = monthly.dropna(subset=['open', 'high', 'low', 'close'])
        monthly = monthly.reset_index()
        monthly['month_end'] = monthly['date']
        
        return monthly
    
    def _compute_monthly_features(self, df_monthly: pd.DataFrame) -> pd.DataFrame:
        """Compute monthly features."""
        df = df_monthly.copy()
        df = df.sort_values('month_end')
        
        # Monthly ATR
        df['atr_monthly'] = self._compute_atr(df, self.ATR_WINDOW_MONTHLY)
        
        # Monthly log return
        df['log_ret_monthly'] = np.log(df['close'] / df['close'].shift(1))
        
        # ATR-normalized monthly return
        df['log_ret_over_atr_monthly'] = df['log_ret_monthly'] / df['atr_monthly']
        
        return df
    
    async def load_spy_features(self, end_date: Optional[datetime] = None) -> pd.DataFrame:
        """Load and compute SPY features."""
        if self._spy_features is not None:
            return self._spy_features.copy()
        
        # Load SPY OHLCV
        spy_ohlcv = await self.load_ohlcv('SPY', '1d', end_date)
        spy_df = spy_ohlcv.reset_index()
        
        # Compute ATR
        spy_df['spy_atr'] = self._compute_atr(spy_df, self.ATR_WINDOW_DAILY)
        
        # Daily log return
        spy_df['spy_log_ret'] = np.log(spy_df['close'] / spy_df['close'].shift(1))
        
        # ATR-normalized return
        spy_df['spy_ret_over_atr'] = spy_df['spy_log_ret'] / spy_df['spy_atr']
        
        # 20-day realized volatility
        spy_df['spy_vol_20'] = spy_df['spy_log_ret'].rolling(window=20, min_periods=1).std()
        
        # Cache
        self._spy_features = spy_df[['date', 'spy_atr', 'spy_log_ret', 'spy_ret_over_atr', 'spy_vol_20']].copy()
        
        return self._spy_features.copy()
    
    def _load_normalization_stats(self, stats_path: str) -> Dict[str, Any]:
        """Load normalization statistics from JSON file."""
        path = Path(stats_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Normalization stats file not found: {stats_path}. "
                f"This file is required for proper model inference."
            )
        
        with open(path, 'r') as f:
            stats = json.load(f)
        
        print(f"Loaded normalization stats from {stats_path}")
        return stats
    
    def _normalize_sequence(
        self,
        sequence: np.ndarray,
        group_name: str
    ) -> np.ndarray:
        """
        Apply z-score normalization to a sequence using training stats.
        
        Args:
            sequence: Array of shape (T, F) where T is time steps, F is features
            group_name: Name of the feature group ('X_ticker_daily', 'X_ticker_monthly', 'X_spy_daily')
        
        Returns:
            Normalized sequence of same shape
        """
        if group_name not in self.norm_stats:
            raise ValueError(f"No normalization stats found for {group_name}")
        
        stats = self.norm_stats[group_name]
        mean = np.array(stats['mean'])
        std = np.array(stats['std'])
        
        # Apply z-score normalization: (x - mean) / std
        # Broadcasting: (T, F) - (F,) / (F,)
        normalized = (sequence - mean) / (std + self.epsilon)
        
        return normalized
    
    def get_model_input(
        self,
        features: pd.DataFrame,
        target_date: datetime
    ) -> Dict[str, Any]:
        """
        Get model-ready input for a specific date.
        
        Args:
            features: DataFrame with computed features
            target_date: Date for which to get model input
            
        Returns:
            Dictionary with three time-series arrays and metadata
        """
        # Ensure SPY features are loaded
        if self._spy_features is None:
            raise ValueError("SPY features not loaded. Call load_spy_features() first.")
        
        # Find event index in daily data
        if 'date' not in features.columns:
            features = features.reset_index()
        
        features['date'] = pd.to_datetime(features['date'])
        event_rows = features[features['date'] == pd.Timestamp(target_date)]
        
        if len(event_rows) == 0:
            raise ValueError(f"Target date {target_date} not found in features")
        
        event_idx = event_rows.index[0]
        
        # Extract ticker daily sequence
        x_ticker_daily = self._extract_ticker_daily_sequence(features, event_idx)
        if x_ticker_daily is None:
            raise ValueError(f"Insufficient history for ticker daily sequence at {target_date}")
        
        # Extract ticker monthly sequence
        x_ticker_monthly = self._extract_ticker_monthly_sequence(features, target_date)
        if x_ticker_monthly is None:
            raise ValueError(f"Insufficient history for ticker monthly sequence at {target_date}")
        
        # Extract SPY daily sequence
        x_spy_daily = self._extract_spy_daily_sequence(target_date)
        if x_spy_daily is None:
            raise ValueError(f"Insufficient history for SPY daily sequence at {target_date}")
        
        # Apply normalization using training stats
        x_ticker_daily_norm = self._normalize_sequence(x_ticker_daily, 'X_ticker_daily')
        x_ticker_monthly_norm = self._normalize_sequence(x_ticker_monthly, 'X_ticker_monthly')
        x_spy_daily_norm = self._normalize_sequence(x_spy_daily, 'X_spy_daily')
        
        model_input = {
            'date': target_date,
            'X_ticker_daily': x_ticker_daily_norm,  # (200, 5) normalized
            'X_ticker_monthly': x_ticker_monthly_norm,  # (36, 1) normalized
            'X_spy_daily': x_spy_daily_norm,  # (200, 2) normalized
        }
        
        return model_input
    
    def _extract_ticker_daily_sequence(
        self,
        df_daily: pd.DataFrame,
        event_idx: int
    ) -> Optional[np.ndarray]:
        """Extract ticker daily sequence (200 days, 5 features)."""
        start_idx = event_idx - (self.DAILY_WINDOW - 1)
        
        if start_idx < 0:
            return None
        
        sequence_df = df_daily.iloc[start_idx:event_idx + 1].copy()
        
        if len(sequence_df) < self.DAILY_WINDOW:
            return None
        
        # Select features in exact order from training
        feature_cols = [
            'intra_over_atr',
            'gap_over_atr',
            'z_vol',
            'top_wedge',
            'bottom_wedge'
        ]
        
        # Check all features exist
        missing = [col for col in feature_cols if col not in sequence_df.columns]
        if missing:
            raise ValueError(f"Missing ticker daily features: {missing}")
        
        sequence = sequence_df[feature_cols].values
        
        return sequence
    
    def _extract_ticker_monthly_sequence(
        self,
        df_daily: pd.DataFrame,
        event_date: datetime
    ) -> Optional[np.ndarray]:
        """Extract ticker monthly sequence (36 months, 1 feature)."""
        # Resample to monthly
        df_monthly = self._resample_to_monthly(df_daily)
        
        # Compute monthly features
        df_monthly = self._compute_monthly_features(df_monthly)
        
        # Find last monthly row <= event_date
        df_monthly = df_monthly[df_monthly['month_end'] <= pd.Timestamp(event_date)].copy()
        
        if len(df_monthly) < self.MONTHLY_WINDOW:
            return None
        
        # Take last 36 months
        sequence_df = df_monthly.tail(self.MONTHLY_WINDOW).copy()
        
        # Select feature
        feature_cols = ['log_ret_over_atr_monthly']
        
        missing = [col for col in feature_cols if col not in sequence_df.columns]
        if missing:
            raise ValueError(f"Missing ticker monthly features: {missing}")
        
        sequence = sequence_df[feature_cols].values
        
        return sequence
    
    def _extract_spy_daily_sequence(
        self,
        event_date: datetime
    ) -> Optional[np.ndarray]:
        """Extract SPY daily sequence (200 days, 2 features)."""
        spy_df = self._spy_features.copy()
        spy_df['date'] = pd.to_datetime(spy_df['date'])
        
        # Find index where spy.date == event_date
        matching = spy_df[spy_df['date'] == pd.Timestamp(event_date)]
        
        if len(matching) == 0:
            return None
        
        j = matching.index[0]
        start_j = j - (self.SPY_DAILY_WINDOW - 1)
        
        if start_j < 0:
            return None
        
        sequence_df = spy_df.iloc[start_j:j + 1].copy()
        
        if len(sequence_df) < self.SPY_DAILY_WINDOW:
            return None
        
        # Select features in exact order from training
        feature_cols = ['spy_ret_over_atr', 'spy_vol_20']
        
        missing = [col for col in feature_cols if col not in sequence_df.columns]
        if missing:
            raise ValueError(f"Missing SPY features: {missing}")
        
        sequence = sequence_df[feature_cols].values
        
        return sequence
