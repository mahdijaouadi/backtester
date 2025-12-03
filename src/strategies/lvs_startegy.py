from typing import Dict, Tuple
from datetime import datetime
from .strategy_interface import StrategyInterface
from src.data.ibkr_data_fetcher import fetch_ohlcv

class LVSStrategy(StrategyInterface):
    def __init__(self):
        self.entered = set()
        self.atr_per_ticker={}
        self.model=self.load_model("../../models/lvs_model.pt")
        # Load spy daily ohlcv for last 10 years
        self.spy_ohlcv=fetch_ohlcv(ib=ib,symbol="SPY",durationStr="10 Y")
    
    def load_model(self, model_path):
        model = torch.load(model_path)
        model.eval()
        return model
    
    def construct_model_input(self,ticker,current_date):
        ohlcv=fetch_ohlcv("../../data/ibkr_data/",ticker,current_date)


    def get_updated_stop_loss(self, ticker, current_date, current_budget, current_positions, current_price):
        return current_price - self.atr_per_ticker[ticker]

    def get_updated_take_profit(self, ticker, current_date, current_budget, current_positions, current_price):
        return None

    def get_out(self, ticker, current_date, current_budget, current_positions, current_price):
        return 0

    def get_trading_signal(self, ticker, current_date, current_budget, current_positions, current_price):

        model_input=self.construct_model_input(ticker,current_date)
        prediction=self.model.predict()
        print(prediction)
        return (0, 0)