"""Main entry point for backtesting (project root)."""

import asyncio
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.core.backtest_runner import BacktestRunner
from src.strategies.dummy_strategy import DummyStrategy
from src.strategies.one_trade_strategy import OneTradeStrategy

from ib_insync import IB


async def main() -> None:
    """Main function to run backtest."""
    # Connect to IBKR
    ib = IB()
    try:
        await ib.connectAsync('127.0.0.1', 4002, clientId=1)
        print("Connected to IBKR")
    except Exception as e:
        print(f"Failed to connect to IBKR: {e}")
        print("Make sure TWS or IB Gateway is running on port 4002")
        return
    
    try:
        # Initialize backtest runner
        runner = BacktestRunner(
            tickers=["SPY"],
            timeframe="1d",
            starting_budget=10000.0,
            strategy=OneTradeStrategy(),
            ib=ib
        )
        
        # Run backtest
        print("Running backtest...")
        report = await runner.run()
        
        # Print results
        print("\n=== Backtest Results ===")
        print(f"Initial Budget: ${report['initial_budget']:.2f}")
        print(f"Final Budget: ${report['final_budget']:.2f}")
        print(f"Total Return: {report['total_return_pct']:.2f}%")
        print(f"Annualized Return: {report['annualized_return_pct']:.2f}%")
        print(f"Hit Ratio: {report['hit_ratio']:.2f}%")
        print(f"Sharpe Ratio: {report['sharpe_ratio']:.2f}")
        print(f"Max Drawdown: {report['max_drawdown_pct']:.2f}%")
        print(f"Average Drawdown: {report['average_drawdown_pct']:.2f}%")
        print(f"Total Trades: {report['total_trades']}")
        print(f"Winning Trades: {report['winning_trades']}")
        print(f"Losing Trades: {report['losing_trades']}")
        print(f"Total P&L: ${report['total_pnl']:.2f}")
        df = pd.DataFrame(report["equity_curve"])

        # Plot
        plt.figure(figsize=(10, 5))
        plt.plot(df["timestamp"], df["equity"])
        plt.xlabel("Timestamp")
        plt.ylabel("Equity")
        plt.title("Equity Over Time")
        plt.grid(True)
        plt.show()
        # equity_curve_time=[x]
        # plt.plot(report["equity_curve"]["equity"])
    finally:
        ib.disconnect()
        print("\nDisconnected from IBKR")


if __name__ == "__main__":
    asyncio.run(main())

