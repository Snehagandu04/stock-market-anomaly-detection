import os
import numpy as np
import pandas as pd

DATA_DIR = os.path.join("data", "raw", "stocks")
RETURN_WINDOW = 63
VOLUME_WINDOW = 21
RANGE_WINDOW = 63

RET_Z_TH = 2.5
VOLZ_TH = 2.5
RANGE_PCT_TH = 0.95

def load_stock(ticker):
    df = pd.read_csv(os.path.join(DATA_DIR, f"{ticker}.csv"))
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df

def compute_features(df):
    df["return"] = df["Adj Close"].pct_change()

    df["ret_z"] = (
        df["return"] - df["return"].rolling(RETURN_WINDOW).mean()
    ) / df["return"].rolling(RETURN_WINDOW).std()

    df["log_volume"] = np.log(df["Volume"])
    df["volz"] = (
        df["log_volume"] - df["log_volume"].rolling(VOLUME_WINDOW).mean()
    ) / df["log_volume"].rolling(VOLUME_WINDOW).std()

    df["range"] = (df["High"] - df["Low"]) / df["Close"]

    def rolling_pct(x):
        return pd.Series(x).rank(pct=True).iloc[-1]

    df["range_pct"] = df["range"].rolling(RANGE_WINDOW).apply(rolling_pct)

    return df

def apply_rules(df):
    df["anomaly_flag"] = (
        (df["ret_z"].abs() > RET_Z_TH) |
        (df["volz"] > VOLZ_TH) |
        (df["range_pct"] > RANGE_PCT_TH)
    ).astype(int)

    def label_row(row):
        labels = []
        if row["return"] < 0 and abs(row["ret_z"]) > RET_Z_TH:
            labels.append("crash")
        if row["return"] > 0 and abs(row["ret_z"]) > RET_Z_TH:
            labels.append("spike")
        if row["volz"] > VOLZ_TH:
            labels.append("volume_shock")
        return "+".join(labels)

    df["type"] = df.apply(label_row, axis=1)

    df["why"] = ""
    df.loc[df["ret_z"].abs() > RET_Z_TH, "why"] += "|ret_z| > 2.5; "
    df.loc[df["volz"] > VOLZ_TH, "why"] += "volz > 2.5; "
    df.loc[df["range_pct"] > RANGE_PCT_TH, "why"] += "range_pct > 95%; "

    return df
def save_daily_anomaly_card(df, ticker):
    out_cols = [
        "Date", "return", "ret_z", "volz", "range_pct",
        "anomaly_flag", "type", "why"
    ]

    out_df = df[out_cols].copy()
    out_df.insert(1, "ticker", ticker)

    os.makedirs("outputs", exist_ok=True)
    out_path = os.path.join("outputs", f"{ticker}_daily_anomaly_card.csv")
    out_df.to_csv(out_path, index=False)

    print(f"Saved: {out_path}")

def save_market_day_table(df):
    # Market return = mean of returns (single ticker now)
    market = df.groupby("Date").agg(
        market_ret=("return", "mean"),
        breadth=("return", lambda x: (x > 0).mean())
    ).reset_index()

    # Market anomaly rule (PDF-style simple version)
    market["market_anomaly_flag"] = (
        (market["market_ret"].abs() >
         market["market_ret"].rolling(63).quantile(0.95)) |
        (market["breadth"] < 0.3)
    ).astype(int)

    os.makedirs("outputs", exist_ok=True)
    out_path = os.path.join("outputs", "market_day_table.csv")
    market.to_csv(out_path, index=False)

    print(f"Saved: {out_path}")

def date_query(query_date):
    # Load previously saved CSVs
    daily = pd.read_csv("outputs/AAPL_daily_anomaly_card.csv", parse_dates=["Date"])
    market = pd.read_csv("outputs/market_day_table.csv", parse_dates=["Date"])

    qd = pd.to_datetime(query_date)

    print(f"\nDate Query: {qd.date()}\n")

    # Market status
    mkt_row = market[market["Date"] == qd]
    if not mkt_row.empty:
        row = mkt_row.iloc[0]
        print("Market Status:")
        print(f"  market_ret = {row['market_ret']:.4f}")
        print(f"  breadth    = {row['breadth']:.2f}")
        print(f"  anomaly    = {int(row['market_anomaly_flag'])}")
    else:
        print("No market data for this date.")

    print("\nAnomalous Stocks:")
    day_anoms = daily[(daily["Date"] == qd) & (daily["anomaly_flag"] == 1)]

    if day_anoms.empty:
        print("  None")
    else:
        print(day_anoms[
            ["ticker", "type", "ret_z", "volz", "range_pct", "why"]
        ])

def monthly_mini_report(month):
    daily = pd.read_csv("outputs/AAPL_daily_anomaly_card.csv", parse_dates=["Date"])
    market = pd.read_csv("outputs/market_day_table.csv", parse_dates=["Date"])

    # Filter month
    month = pd.to_datetime(month)
    daily_m = daily[
        (daily["Date"].dt.year == month.year) &
        (daily["Date"].dt.month == month.month) &
        (daily["anomaly_flag"] == 1)
    ]

    market_m = market[
        (market["Date"].dt.year == month.year) &
        (market["Date"].dt.month == month.month)
    ][["Date", "market_anomaly_flag"]]

    report = daily_m.merge(market_m, on="Date", how="left")

    report = report[
        ["Date", "ticker", "type", "ret_z", "volz", "market_anomaly_flag", "why"]
    ]

    print(f"\nMonthly Mini-Report: {month.strftime('%Y-%m')}\n")
    print(report)
    out_path = f"outputs/monthly_mini_report_{month.strftime('%Y_%m')}.csv"
    report.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")


    return report


if __name__ == "__main__":
    df = load_stock("AAPL")
    df = compute_features(df)
    df = apply_rules(df)
    save_daily_anomaly_card(df, "AAPL")
    save_market_day_table(df)
    date_query("2020-03-16")
    monthly_mini_report("2020-03")

    print("Sample anomalies:")
    print(df[df["anomaly_flag"] == 1][
    ["Date", "return", "ret_z", "volz", "range_pct", "type"]
    ].tail(5))



