import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os

def preprocess_stock_data(file_path, output_path):
    """
    Loads stock data from CSV, fills missing values, copies raw Close prices,
    normalizes all numeric columns, and saves the result to a new CSV file.
    """
    df = pd.read_csv(file_path, parse_dates=["Date"])
    df.ffill(inplace=True)
    df.bfill(inplace=True)

    # Preserve raw Close prices
    if "Close" in df.columns:
        df["Close_raw"] = df["Close"]

    # Normalize all numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    scaler = MinMaxScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    # Restore raw Close values after normalization
    if "Close_raw" in df.columns:
        raw_close = pd.read_csv(file_path, usecols=["Date", "Close"], parse_dates=["Date"])
        raw_close.fillna(method="ffill", inplace=True)
        raw_close.fillna(method="bfill", inplace=True)
        df["Close_raw"] = raw_close["Close"]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✅ Preprocessed data saved to: {output_path}")

def validate_timestamp_alignment(input_path, output_path):
    """
    Confirms that timestamps and timezone info are intact and consistent
    between the raw and preprocessed files.
    """
    raw_df = pd.read_csv(input_path)
    processed_df = pd.read_csv(output_path)

    # Ensure 'Date' column exists and is datetime
    for df, label in [(raw_df, "raw"), (processed_df, "processed")]:
        if "Date" not in df.columns:
            print(f"⚠️ 'Date' column missing in {label} file: {input_path}")
            return
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # Check for exact timestamp match
    if not raw_df["Date"].equals(processed_df["Date"]):
        print(f"❌ Timestamp mismatch detected in: {os.path.basename(input_path)}")
    else:
        print(f"✅ Timestamp alignment confirmed for: {os.path.basename(input_path)}")

    # Check timezone info only if datetime-like
    for df, label in [(raw_df, "raw"), (processed_df, "processed")]:
        if pd.api.types.is_datetime64_any_dtype(df["Date"]):
            tz = df["Date"].dt.tz
        else:
            tz = None
        if label == "raw":
            raw_tz = tz
        else:
            processed_tz = tz

    if raw_tz != processed_tz:
        print(f"⚠️ Timezone mismatch in: {os.path.basename(input_path)}")
    else:
        print(f"✅ Timezone consistency confirmed for: {os.path.basename(input_path)}")

# --------------------------------------
# Dynamically Load Tickers from Module1
# --------------------------------------
input_dir = "Module1_DataIngestion"
output_dir = "Module2_Preprocessing"

for filename in os.listdir(input_dir):
    if filename.endswith("_ohlcv_data.csv"):
        ticker_name = filename.replace("_ohlcv_data.csv", "")
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, f"{ticker_name}_preprocessed.csv")
        preprocess_stock_data(input_path, output_path)
        validate_timestamp_alignment(input_path, output_path)