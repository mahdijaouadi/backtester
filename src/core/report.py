"""Report builder for backtest results."""

from typing import Dict, List, Any
import pandas as pd
import numpy as np
from .portfolio import Portfolio


class ReportBuilder:
    """Builds standardized backtest reports."""
    
    def __init__(self, portfolio: Portfolio) -> None:
        """
        Initialize report builder.
        
        Args:
            portfolio: Portfolio instance with trade history
        """
        self.portfolio = portfolio
    
    def build_report(self) -> Dict[str, Any]:
        """
        Build comprehensive backtest report.
        
        Returns:
            Dictionary with all report metrics
        """
        trades = self.portfolio.get_trades()
        equity_curve = self.portfolio.get_equity_curve()
        
        initial_budget = self.portfolio.starting_budget
        final_budget = self.portfolio.get_total_equity()
        total_return = ((final_budget - initial_budget) / initial_budget) * 100
        
        # Calculate metrics
        avg_return_per_trade = self._calculate_avg_return_per_trade(trades)
        annualized_return = self._calculate_annualized_return(
            initial_budget, final_budget, len(equity_curve)
        )
        hit_ratio = self._calculate_hit_ratio(trades)
        sharpe = self._calculate_sharpe_ratio()
        max_drawdown = self._calculate_max_drawdown(equity_curve)
        avg_drawdown = self._calculate_avg_drawdown(equity_curve)
        
        report = {
            'initial_budget': initial_budget,
            'final_budget': final_budget,
            'total_return_pct': total_return,
            'average_return_per_trade': avg_return_per_trade,
            'annualized_return_pct': annualized_return,
            'hit_ratio': hit_ratio,
            'sharpe_ratio': sharpe,
            'max_drawdown_pct': max_drawdown,
            'average_drawdown_pct': avg_drawdown,
            'total_trades': len(trades),
            'winning_trades': len([t for t in trades if t.pnl > 0]),
            'losing_trades': len([t for t in trades if t.pnl < 0]),
            'total_pnl': sum(t.pnl for t in trades),
            'equity_curve': equity_curve,
            'trades': [
                {
                    'ticker': t.ticker,
                    'entry_date': t.entry_date.isoformat(),
                    'exit_date': t.exit_date.isoformat(),
                    'shares': t.shares,
                    'entry_price': t.entry_price,
                    'exit_price': t.exit_price,
                    'pnl': t.pnl,
                    'return_pct': t.return_pct
                }
                for t in trades
            ]
        }
        
        return report
    
    def _calculate_avg_return_per_trade(self, trades: List) -> float:
        """Calculate average return per trade."""
        if not trades:
            return 0.0
        return np.mean([t.return_pct for t in trades])
    
    def _calculate_annualized_return(
        self,
        initial: float,
        final: float,
        num_periods: int
    ) -> float:
        """Calculate annualized return."""
        if initial <= 0 or num_periods == 0:
            return 0.0
        
        # Assume 252 trading days per year for daily data
        # Adjust based on timeframe if needed
        total_return = (final / initial) - 1
        years = num_periods / 252.0  # Approximation
        
        if years <= 0:
            return 0.0
        
        annualized = ((1 + total_return) ** (1 / years)) - 1
        return annualized * 100
    
    def _calculate_hit_ratio(self, trades: List) -> float:
        """Calculate win rate (hit ratio)."""
        if not trades:
            return 0.0
        
        winning = len([t for t in trades if t.pnl > 0])
        return (winning / len(trades)) * 100
    
    def _calculate_sharpe_ratio(self) -> float:
        """
        Calculate Sharpe ratio.
        Sharpe = Mean(Return per day) / Std(Return per day)
        """
        daily_pnl = self.portfolio.daily_pnl
        
        if len(daily_pnl) < 2:
            return 0.0
        
        # Calculate daily returns
        equity_curve = self.portfolio.get_equity_curve()
        if len(equity_curve) < 2:
            return 0.0
        
        returns = []
        for i in range(1, len(equity_curve)):
            prev_equity = equity_curve[i-1]['equity']
            curr_equity = equity_curve[i]['equity']
            if prev_equity > 0:
                daily_return = ((curr_equity - prev_equity) / prev_equity) * 100
                returns.append(daily_return)
        
        if not returns:
            return 0.0
        
        mean_return = np.mean(returns)
        std_return = np.std(returns)
        
        if std_return == 0:
            return 0.0
        
        sharpe = mean_return / std_return
        return sharpe
    
    def _calculate_max_drawdown(self, equity_curve: List[Dict]) -> float:
        """Calculate maximum drawdown percentage."""
        if len(equity_curve) < 2:
            return 0.0
        
        equities = [e['equity'] for e in equity_curve]
        peak = equities[0]
        max_dd = 0.0
        
        for equity in equities:
            if equity > peak:
                peak = equity
            drawdown = ((peak - equity) / peak) * 100
            if drawdown > max_dd:
                max_dd = drawdown
        
        return max_dd
    
    def _calculate_avg_drawdown(self, equity_curve: List[Dict]) -> float:
        """Calculate average drawdown percentage."""
        if len(equity_curve) < 2:
            return 0.0
        
        equities = [e['equity'] for e in equity_curve]
        peak = equities[0]
        drawdowns = []
        
        for equity in equities:
            if equity > peak:
                peak = equity
            drawdown = ((peak - equity) / peak) * 100
            drawdowns.append(drawdown)
        
        if not drawdowns:
            return 0.0
        
        return np.mean(drawdowns)
    
    def export_to_csv(self, filepath: str) -> None:
        """
        Export report to CSV.
        
        Args:
            filepath: Path to save CSV file
        """
        trades = self.portfolio.get_trades()
        
        if not trades:
            return
        
        df = pd.DataFrame([
            {
                'ticker': t.ticker,
                'entry_date': t.entry_date,
                'exit_date': t.exit_date,
                'shares': t.shares,
                'entry_price': t.entry_price,
                'exit_price': t.exit_price,
                'pnl': t.pnl,
                'return_pct': t.return_pct
            }
            for t in trades
        ])
        
        df.to_csv(filepath, index=False)

