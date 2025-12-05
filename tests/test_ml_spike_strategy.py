"""
Test script for ML Spike Strategy backtest.

This script:
1. Connects to IBKR
2. Initializes the ML spike strategy with the trained model
3. Prepares data for the backtest period
4. Runs the backtest
5. Prints a detailed performance report
"""

import asyncio
from datetime import datetime
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import datetime as dt
# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ib_insync import IB
from src.strategies import LongVolumeSpikeStrategy
from src.core.backtest_runner import BacktestRunner
from src.data_preparation.sp500_universe import build_sp500_membership

async def run_ml_spike_backtest():
    """Run backtest with ML spike strategy and print report."""
    
    print("="*80)
    print("ML SPIKE STRATEGY BACKTEST")
    print("="*80)
    membership = build_sp500_membership()
    # Configuration
    # print(membership.values())
    TICKERS = [ticker.ticker for ticker in membership.values() if ticker.exit==None or (ticker.entry is not None and ticker.entry>dt.date(2024,1,1))]
    START_DATE = datetime(2019, 1, 1)
    END_DATE = datetime(2025, 12, 31)
    STARTING_BUDGET = 5000.0
    MODEL_PATH = "ai_models/long_volume_spike/best_model.pt"
    
    # Strategy parameters
    PREDICTION_THRESHOLD = 0.05
    POSITION_SIZE_PCT = 0.1
    STOP_LOSS_PCT = 0.1
    
    print(f"\nConfiguration:")
    print(f"  Tickers: {len(TICKERS)}")
    print(f"  Period: {START_DATE.date()} to {END_DATE.date()}")
    print(f"  Starting Budget: ${STARTING_BUDGET:,.2f}")
    print(f"  Model: {MODEL_PATH}")
    print(f"  Prediction Threshold: {PREDICTION_THRESHOLD}")
    print(f"  Position Size: {POSITION_SIZE_PCT*100}% of budget")
    print(f"  Stop Loss: {STOP_LOSS_PCT*100}%")
    
    # 1. Connect to IBKR
    print(f"\n{'-'*80}")
    print("STEP 1: Connecting to IBKR")
    print(f"{'-'*80}")
    
    ib = IB()
    try:
        await ib.connectAsync('127.0.0.1', 4002, clientId=1)
        print("✓ Connected to IBKR on port 4002")
    except Exception as e:
        print(f"✗ Failed to connect to IBKR: {e}")
        print("\nTroubleshooting:")
        print("  1. Make sure TWS or IB Gateway is running")
        print("  2. Check that API connections are enabled in TWS/Gateway")
        print("  3. Verify port 4002 is configured correctly")
        return
    
    try:
        # 2. Initialize ML strategy
        print(f"\n{'-'*80}")
        print("STEP 2: Initializing Long Volume Spike Strategy")
        print(f"{'-'*80}")
        
        strategy = LongVolumeSpikeStrategy(
            ib=ib,
            model_path=MODEL_PATH,
            timeframe='1d',
            prediction_threshold=PREDICTION_THRESHOLD,
            position_size_pct=POSITION_SIZE_PCT,
            stop_loss_pct=STOP_LOSS_PCT,
            device='cpu'  # Change to 'cuda' if GPU available
        )
        print("✓ Strategy initialized")
        print(f"  Model loaded: {MODEL_PATH}")
        print(f"  Normalization stats loaded")
        
        # 3. Pre-load data for all tickers
        print(f"\n{'-'*80}")
        print("STEP 3: Preparing Data")
        print(f"{'-'*80}")
        
        for ticker in TICKERS:
            print(f"\nPreparing {ticker}...")
            await strategy.prepare_for_backtest(ticker, START_DATE, END_DATE)
        
        # 4. Initialize backtest runner
        print(f"\n{'-'*80}")
        print("STEP 4: Running Backtest")
        print(f"{'-'*80}")
        
        backtest = BacktestRunner(
            tickers=TICKERS,
            timeframe='1d',
            starting_budget=STARTING_BUDGET,
            strategy=strategy,
            ib=ib
        )
        
        print(f"\nStarting backtest...")
        print(f"This may take a few minutes...\n")
        
        # 5. Run backtest
        report = await backtest.run()
        
        # 6. Print detailed report
        print(f"\n{'='*80}")
        print("BACKTEST RESULTS")
        print(f"{'='*80}")
        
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
        
    except FileNotFoundError as e:
        print(f"\n✗ Error: {e}")
        print("\nMake sure the model file 'best_model.pt' exists in the project root.")
    except Exception as e:
        print(f"\n✗ Backtest failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        ib.disconnect()
        print(f"\n{'='*80}")
        print("Disconnected from IBKR")
        print(f"{'='*80}")


if __name__ == '__main__':
    try:
        asyncio.run(run_ml_spike_backtest())
    except KeyboardInterrupt:
        print("\n\nBacktest interrupted by user")
    except Exception as e:
        print(f"\n\nFatal error: {e}")
        import traceback
        traceback.print_exc()
