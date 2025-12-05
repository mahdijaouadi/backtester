from typing import Dict, Tuple
from datetime import datetime
from .strategy_interface import StrategyInterface


class OneTradeStrategy(StrategyInterface):
    def __init__(self):
        self.entered = set()

    def get_updated_stop_loss(self, ticker, current_date, current_budget, current_positions, current_price):
        return None

    def get_updated_take_profit(self, ticker, current_date, current_budget, current_positions, current_price):
        return None

    def get_out(self, ticker, current_date, current_budget, current_positions, current_price):
        # exit after 2 days from entry
        pos = current_positions.get(ticker)
        if pos and (current_date - pos["entry_date"]).days >= 2000:
            return 1
        return 0

    def get_trading_signal(self, ticker, current_date, current_budget, current_positions, current_price):
        # enter only on the first period of the test window (or first time we see ticker)
        if ticker not in self.entered:
            self.entered.add(ticker)
            return (1, 10)   # enter 1 share
        return (0, 0)