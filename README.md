# Backtesting Engine

A fully modular backtesting engine for trading strategies that works with any timeframe and any strategy implementation.

## Features

- ✅ Works for any timeframe (5m, 1h, 1d, etc.)
- ✅ Works for any strategy (plug-in functions)
- ✅ Always backtests the last 2 years
- ✅ Uses IBKR API (ib_insync) to fetch historical OHLCV
- ✅ Returns a full standardized 2-year trading report
- ✅ Robust, extendable, and production-ready

## Architecture

```
Data Layer (IBKR OHLCV fetcher)
      ↓
Backtest Orchestrator (last 2 years, iterate period by period)
      ↓
Position Manager  ── Portfolio Engine ── Risk Engine
      ↓
Strategy Adapter (plugin: 4 functions)
      ↓
Execution Engine (fills, P&L updates)
      ↓
Metrics / Report Builder (returns final summary)
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Make sure TWS (Trader Workstation) or IB Gateway is running and connected.

## Project Structure

```
src/
│
├── data/
│   └── ibkr_data_fetcher.py
│
├── core/
│   ├── backtest_runner.py
│   ├── position_manager.py
│   ├── portfolio.py
│   ├── execution.py
│   ├── scheduler.py
│   └── report.py
│
├── strategies/
│   ├── strategy_interface.py
│   └── dummy_strategy.py
│
├── utils/
│   └── timeframes.py
│
└── main.py
```

## Strategy Interface

Every strategy must implement the `StrategyInterface` with these 4 methods:

1. `get_updated_stop_loss(...)` - Returns new stop loss or None
2. `get_updated_take_profit(...)` - Returns new take profit or None
3. `get_out(...)` - Returns 1 to exit, 0 to hold
4. `get_trading_signal(...)` - Returns (enter_flag, number_of_shares)

## Usage

### Basic Example

```python
import asyncio
from ib_insync import IB
from src.core.backtest_runner import BacktestRunner
from src.strategies.dummy_strategy import DummyStrategy

async def main():
    # Connect to IBKR
    ib = IB()
    await ib.connectAsync('127.0.0.1', 7497, clientId=1)
    
    # Run backtest
    runner = BacktestRunner(
        tickers=["AAPL", "MSFT"],
        timeframe="1 day",
        starting_budget=10000.0,
        strategy=DummyStrategy(),
        ib=ib
    )
    
    report = await runner.run()
    print(f"Final Budget: ${report['final_budget']:.2f}")
    print(f"Total Return: {report['total_return_pct']:.2f}%")
    
    ib.disconnect()

asyncio.run(main())
```

### Creating Your Own Strategy

```python
from src.strategies.strategy_interface import StrategyInterface
from typing import Dict, Tuple
from datetime import datetime

class MyStrategy(StrategyInterface):
    def get_updated_stop_loss(self, ticker, current_date, current_budget, current_positions):
        # Your logic here
        return None  # or new stop loss value
    
    def get_updated_take_profit(self, ticker, current_date, current_budget, current_positions):
        # Your logic here
        return None  # or new take profit value
    
    def get_out(self, ticker, current_date, current_budget, current_positions):
        # Your logic here
        return 0  # 0 to hold, 1 to exit
    
    def get_trading_signal(self, ticker, current_date, current_budget, current_positions):
        # Your logic here
        return (0, 0)  # (enter_flag, shares)
```

## Report Metrics

The backtest report includes:

- `initial_budget` - Starting capital
- `final_budget` - Ending capital
- `total_return_pct` - Total return percentage
- `average_return_per_trade` - Average return per trade
- `annualized_return_pct` - Annualized return
- `hit_ratio` - Win rate percentage
- `sharpe_ratio` - Sharpe ratio (Mean(Return per day) / Std(Return per day))
- `max_drawdown_pct` - Maximum drawdown
- `average_drawdown_pct` - Average drawdown
- `total_trades` - Total number of trades
- `winning_trades` - Number of winning trades
- `losing_trades` - Number of losing trades
- `total_pnl` - Total profit and loss
- `equity_curve` - Equity curve history
- `trades` - Detailed trade list

## Supported Timeframes

- `1m` - 1 minute
- `5m` - 5 minutes
- `15m` - 15 minutes
- `30m` - 30 minutes
- `1h` - 1 hour
- `2h` - 2 hours
- `4h` - 4 hours
- `1d` - 1 day
- `1w` - 1 week
- `1 month` - 1 month

## Requirements

- Python 3.8+
- ib_insync
- pandas
- numpy
- pydantic (optional but recommended)
- matplotlib (optional)
- loguru (recommended for logging)

## Notes

- The backtester always uses the last 2 years of data
- Orders are executed at the next period's open price (simplified)
- No slippage or partial fills (can be extended later)
- The system is fully modular and strategy-agnostic

