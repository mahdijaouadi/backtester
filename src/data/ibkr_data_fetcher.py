"""IBKR data fetcher for historical OHLCV data."""

from typing import List, Dict, Any, Optional
from datetime import datetime
from ib_insync import IB, Stock


async def fetch_ohlcv(
    ib: IB,
    symbol: str,
    endDateTime: str = '',
    durationStr: str = '2 Y',  # 2 years default (IBKR requires 'Y' for > 365 days)
    barSizeSetting: str = '1 day',
    whatToShow: str = 'TRADES',
    useRTH: bool = True,
    formatDate: int = 1,
    keepUpToDate: bool = False
) -> List[Dict[str, Any]]:
    """
    Fetch historical OHLCV data from IBKR.
    
    Args:
        ib: IBKR connection instance
        symbol: Stock symbol (e.g., 'AAPL')
        endDateTime: End date/time for historical data (empty string for now)
        durationStr: Duration string (e.g., '730 D' for 2 years)
        barSizeSetting: Bar size (e.g., '1 day', '1 hour', '5 mins')
        whatToShow: What to show ('TRADES', 'MIDPOINT', etc.)
        useRTH: Use regular trading hours only
        formatDate: Date format
        keepUpToDate: Keep data updated
        
    Returns:
        List of dictionaries with OHLCV data
        
    Raises:
        Exception: If contract qualification or data fetch fails
    """
    try:
        contract = Stock(symbol, 'SMART', 'USD')
        contract.primaryExchange = 'NASDAQ'
        await ib.qualifyContractsAsync(contract)
        
        bars = await ib.reqHistoricalDataAsync(
            contract,
            endDateTime,
            durationStr,
            barSizeSetting,
            whatToShow,
            useRTH,
            formatDate,
            keepUpToDate
        )
        
        if not bars:
            raise Exception(f"No data returned for {symbol}. Check IBKR connection and data permissions.")
        
        data = [
            {
                "date": bar.date,
                "open": float(bar.open),
                "high": float(bar.high),
                "low": float(bar.low),
                "close": float(bar.close),
                "volume": int(bar.volume)
            }
            for bar in bars
        ]
        
        if not data:
            raise Exception(f"Empty data returned for {symbol}")
        
        return data
    except Exception as e:
        raise Exception(f"Failed to fetch data for {symbol}: {str(e)}")

