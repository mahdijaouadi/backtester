"""Timeframe utilities for backtesting."""

from typing import Dict, Optional
from datetime import timedelta


def get_bar_size_setting(timeframe: str) -> str:
    """
    Convert timeframe string to IBKR bar size setting.
    
    Args:
        timeframe: Timeframe string (e.g., '5m', '1h', '1d')
        
    Returns:
        IBKR bar size setting string
        
    Raises:
        ValueError: If timeframe is not recognized
    """
    timeframe_lower = timeframe.lower().strip()
    
    mapping: Dict[str, str] = {
        '1m': '1 min',
        '5m': '5 mins',
        '15m': '15 mins',
        '30m': '30 mins',
        '1h': '1 hour',
        '2h': '2 hours',
        '4h': '4 hours',
        '1d': '1 day',
        '1w': '1 week',
        '1 month': '1 month'
    }
    
    if timeframe_lower not in mapping:
        raise ValueError(
            f"Unsupported timeframe: {timeframe}. "
            f"Supported: {list(mapping.keys())}"
        )
    
    return mapping[timeframe_lower]


def get_timeframe_delta(timeframe: str) -> timedelta:
    """
    Get timedelta for a given timeframe.
    
    Args:
        timeframe: Timeframe string (e.g., '5m', '1h', '1d')
        
    Returns:
        timedelta object
        
    Raises:
        ValueError: If timeframe is not recognized
    """
    timeframe_lower = timeframe.lower().strip()
    
    if timeframe_lower == '1m':
        return timedelta(minutes=1)
    elif timeframe_lower == '5m':
        return timedelta(minutes=5)
    elif timeframe_lower == '15m':
        return timedelta(minutes=15)
    elif timeframe_lower == '30m':
        return timedelta(minutes=30)
    elif timeframe_lower == '1h':
        return timedelta(hours=1)
    elif timeframe_lower == '2h':
        return timedelta(hours=2)
    elif timeframe_lower == '4h':
        return timedelta(hours=4)
    elif timeframe_lower == '1d':
        return timedelta(days=1)
    elif timeframe_lower == '1w':
        return timedelta(weeks=1)
    elif timeframe_lower == '1 month':
        return timedelta(days=30)
    else:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

