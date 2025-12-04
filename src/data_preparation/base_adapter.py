"""Base adapter interface for data preparation pipeline."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from datetime import datetime, timedelta
import pandas as pd
from ib_insync import IB


class DataPreparationAdapter(ABC):
    """
    Abstract base class for data preparation adapters.
    
    Any adapter implementing this interface can be used by supervised models
    to prepare data at any given date. Each adapter is responsible for:
    1. Loading the required OHLCV data for the last 10 years
    2. Computing features specific to that adapter
    3. Returning model-ready input for a specific date
    """
    
    def __init__(self, ib: Optional[IB] = None):
        """
        Initialize the data preparation adapter.
        
        Args:
            ib: Optional IBKR connection instance
        """
        self.ib = ib
        self._cached_data: Dict[str, pd.DataFrame] = {}
    
    @abstractmethod
    async def load_ohlcv(
        self,
        ticker: str,
        timeframe: str,
        end_date: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Load OHLCV data for the last 10 years.
        
        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL')
            timeframe: Timeframe string (e.g., '5m', '1h', '1d')
            end_date: Optional end date for historical data (defaults to now)
            
        Returns:
            DataFrame with columns: ['date', 'open', 'high', 'low', 'close', 'volume']
            with 'date' as index
            
        Raises:
            ValueError: If IBKR connection is required but not available
            Exception: If data fetch fails
        """
        pass
    
    @abstractmethod
    def compute_features(self, ohlcv_data: pd.DataFrame) -> pd.DataFrame:
        """
        Compute features from raw OHLCV data.
        
        This method should transform raw OHLCV data into features that will be
        used as input to the supervised model. Feature engineering is specific
        to each adapter implementation.
        
        Args:
            ohlcv_data: DataFrame with OHLCV data (output from load_ohlcv)
            
        Returns:
            DataFrame with computed features, same index as input
            
        Notes:
            - The returned DataFrame should have the same datetime index as input
            - NaN values may exist for early rows where features cannot be computed
            - Implement proper handling of edge cases (e.g., insufficient data)
        """
        pass
    
    @abstractmethod
    def get_model_input(
        self,
        features: pd.DataFrame,
        target_date: datetime
    ) -> Dict[str, Any]:
        """
        Get model-ready input for a specific date.
        
        This method extracts the relevant features at the target date and
        formats them for model consumption. The exact format depends on the
        model requirements.
        
        Args:
            features: DataFrame with computed features (output from compute_features)
            target_date: Date for which to get model input
            
        Returns:
            Dictionary containing model-ready input, typically including:
            - 'features': Feature values at target_date
            - 'date': Target date
            - 'metadata': Any additional metadata (e.g., ticker, timeframe)
            
        Raises:
            ValueError: If target_date is not available in features
            KeyError: If required features are missing
        """
        pass
    
    async def prepare_data(
        self,
        ticker: str,
        timeframe: str,
        target_date: datetime,
        end_date: Optional[datetime] = None
    ) -> Dict[str, Any]:
        """
        Complete pipeline: load data, compute features, and get model input.
        
        This is a convenience method that runs the entire pipeline in one call.
        
        Args:
            ticker: Stock ticker symbol
            timeframe: Timeframe string
            target_date: Date for which to prepare model input
            end_date: Optional end date for historical data
            
        Returns:
            Model-ready input dictionary
            
        Example:
            >>> adapter = MyAdapter(ib)
            >>> model_input = await adapter.prepare_data(
            ...     ticker='AAPL',
            ...     timeframe='1d',
            ...     target_date=datetime(2023, 1, 15)
            ... )
            >>> features = model_input['features']
        """
        # Load OHLCV data
        ohlcv_data = await self.load_ohlcv(ticker, timeframe, end_date)
        
        # Compute features
        features = self.compute_features(ohlcv_data)
        
        # Get model input for target date
        model_input = self.get_model_input(features, target_date)
        
        # Add metadata
        model_input['ticker'] = ticker
        model_input['timeframe'] = timeframe
        
        return model_input
    
    def _cache_key(self, ticker: str, timeframe: str) -> str:
        """Generate cache key for storing data."""
        return f"{ticker}_{timeframe}"
