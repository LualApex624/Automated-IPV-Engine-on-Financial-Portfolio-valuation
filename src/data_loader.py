import yfinance as yf
import pandas as pd

TICKERS = ["AAPL", "MSFT", "NVDA"]
PERIOD = "5y"
INTERVAL = "1d"


def fetch_raw(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, period=PERIOD, interval=INTERVAL, auto_adjust=True, progress=False)

    # Newer yfinance versions return a MultiIndex (field, ticker) — flatten to simple columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Close", "Volume"]].copy()

    # Ensure both columns are plain Series (no residual MultiIndex)
    df["Close"] = df["Close"].squeeze()
    df["Volume"] = df["Volume"].squeeze()

    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)
    df.dropna(inplace=True)
    return df


def load_all() -> dict[str, pd.DataFrame]:
    return {ticker: fetch_raw(ticker) for ticker in TICKERS}
