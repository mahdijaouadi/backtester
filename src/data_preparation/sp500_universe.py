"""S&P 500 membership reconstruction from Wikipedia and baseline data."""

from dataclasses import dataclass
from datetime import date
from typing import List, Dict, Set, Optional
import pandas as pd
from pathlib import Path
import requests
import datetime

@dataclass
class MembershipInterval:
    """Represents a time interval during which a ticker was in the S&P 500.
    
    Attributes:
        ticker: Stock ticker symbol
        entry: Date when ticker entered the index
        exit: Date when ticker exited the index (None if still in index)
    """
    ticker: str
    entry: date
    exit: Optional[date]  # exit is exclusive; if still in index, use Nones

def build_sp500_membership() -> Dict[str, List[MembershipInterval]]:
    """Build S&P 500 membership intervals for all tickers (2013-2023).
    
    Returns:
        Dictionary mapping ticker to list of membership intervals
    """
    print("Building S&P 500 membership intervals")
    
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }

    response = requests.get(url, headers=headers)
    tables = pd.read_html(response.content)
    permanent_tickers=tables[0]["Symbol"].to_list()
    table=tables[1]

    tickers=[]

    added_tickers=table["Added"]
    removed_tickers=table["Removed"]
    for i in range(len(added_tickers)):
        tickers.append(added_tickers['Ticker'].iloc[i])
    for i in range(len(removed_tickers)):
        tickers.append(removed_tickers['Ticker'].iloc[i])

    tickers=list(set(tickers))
    tickers_date={}
    date=table['Effective Date']
    added_tickers.rename(columns={'Ticker':'ticker1','Security':'security1'},inplace=True)
    removed_tickers.rename(columns={'Ticker':'ticker2','Security':'security2'},inplace=True)

    table=pd.concat([date,added_tickers,removed_tickers],axis=1)
    table['Date'] = pd.to_datetime(table['Effective Date']).dt.date
    # table['Date'] = table['Date'].dt.strftime('%Y-%m-%d')
    for ticker in tickers:
        ticker_details=MembershipInterval(ticker=ticker,entry=None,exit=None)
        clone_table=table.copy()
        clone_table=clone_table.loc[(clone_table['ticker1']==ticker) | (clone_table['ticker2']==ticker)]

        for i in range(len(clone_table)):
            if clone_table['ticker1'].iloc[i]==ticker and ticker_details.entry==None:
                ticker_details.entry=clone_table['Date'].iloc[i]
            if clone_table['ticker2'].iloc[i]==ticker and ticker_details.exit==None:
                ticker_details.exit=clone_table['Date'].iloc[i]
        tickers_date[ticker]=ticker_details
    for permanent_ticker in permanent_tickers:
        if permanent_ticker not in tickers:
            ticker_details=MembershipInterval(ticker=permanent_ticker,entry=None,exit=None)
            tickers_date[permanent_ticker]=ticker_details
    membership=tickers_date
    
    return membership

