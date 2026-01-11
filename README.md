Stock Market Anomaly Detection Project:

# 📊 Stock Market Anomaly Detection

A rule-based stock market anomaly detection system that identifies unusual stock and market days using daily price and volume data. This project is implemented using classical statistical techniques, follows leakage-safe rolling windows, and produces fully explainable anomaly outputs as required in the Module III capstone project.


## 🚀 Project Overview

Financial markets often experience sudden crashes, sharp spikes, and abnormal trading activity. Detecting such events is important for market monitoring, risk analysis, and understanding market stress conditions.

This project detects anomalies at two levels:
- 📈 **Individual Stock Level** (example: AAPL)
- 🌍 **Overall Market Level**

Instead of using black-box machine learning models, this project adopts a **transparent, interpretable, and rule-based approach**, making it easy to understand **why** a particular day is flagged as anomalous.


## 🗂 Dataset

- Daily OHLCV stock data (Open, High, Low, Close, Volume)
- Source: **Kaggle NASDAQ Stock Dataset**
- Returns are computed using **Adjusted Close prices**
- Data is processed strictly in **chronological order** to avoid future data leakage

Each stock is stored as an individual CSV file inside:


## 🧠 Feature Engineering

Three core features are computed using rolling historical windows.


### 1️⃣ Return Z-Score (63-day rolling window) 📉

Measures how unusual a stock’s daily return is compared to its recent history.


- Large positive values → price spikes
- Large negative values → price crashes


### 2️⃣ Volume Z-Score (21-day rolling window) 📊

Detects abnormal trading activity using log-transformed volume.


Large positive values indicate **volume shocks**.


### 3️⃣ Intraday Range Percentile (63-day window) 📐

Captures unusually wide price movements within a single trading day.


The daily range is compared against the past 63 days and converted into a percentile score.  
Values above the **95th percentile** indicate abnormal volatility.


## 🚨 Anomaly Detection Rules

A stock-day is flagged as anomalous if **any** of the following conditions are met:

- |ret_z| > 2.5  
- volz > 2.5  
- range_pct > 95%


## 🏷 Anomaly Types

Each anomalous day is classified into one or more of the following categories:

- **Crash 📉**  
  Negative return with |ret_z| > 2.5

- **Spike 📈**  
  Positive return with |ret_z| > 2.5

- **Volume Shock 📊**  
  volz > 2.5

Each anomaly includes a **human-readable explanation** in the `why` column describing which rule(s) were triggered.


## 📁 Outputs

### 🧾 Daily Anomaly Card  
**File:** `outputs/AAPL_daily_anomaly_card.csv`

Contains:
- Date
- Ticker
- Return
- Return Z-Score
- Volume Z-Score
- Intraday Range Percentile
- Anomaly Flag
- Anomaly Type
- Explanation (`why`)

### 🌍 Market-Day Table  
**File:** `outputs/market_day_table.csv`

Aggregates daily data to compute:
- Market return
- Market breadth (fraction of positive-return days)
- Market-level anomaly flag

This provides a **market-wide view of stress conditions**.

🛠 Tech Stack

- Python
- pandas
- numpy
- matplotlib (optional)
- Rule-based statistical modeling

▶️ How to Run

pip install -r requirements.txt
python src/data_loader.py

### 🔍 Date Query

Allows querying a specific date to view:
- Market status
- Anomalous stocks on that day

Example:
```python
date_query("2020-03-16")

🎯 Key Highlights

-Fully explainable anomaly detection
- Leakage-safe rolling statistics
- Classical statistical approach (no black-box models)
- Detects real-world market stress events (e.g., COVID-19 crash)
- Clean, modular, and submission-ready codebase
- Strong portfolio and academic project










