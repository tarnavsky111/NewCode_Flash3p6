import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os

def calculate_indicators(df):
    """
    Used to determine valid starting point for normalization.
    """
    for period in [5, 10, 20, 30]:
        df[f'SMA_{period}'] = df['Close'].rolling(window=period).mean()
        df[f'EMA_{period}'] = df['Close'].ewm(span=period, adjust=False).mean()

    delta = df['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))

    ema_fast = df['Close'].ewm(span=12, adjust=False).mean()
    ema_slow = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema_fast - ema_slow
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

    df['BB_Middle'] = df['Close'].rolling(window=20).mean()
    df['BB_Std'] = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = df['BB_Middle'] + 2 * df['BB_Std']
    df['BB_Lower'] = df['BB_Middle'] - 2 * df['BB_Std']

    low_min = df['Low'].rolling(window=14).min()
    high_max = df['High'].rolling(window=14).max()
    df['Stochastic_%K'] = 100 * ((df['Close'] - low_min) / (high_max - low_min))
    df['Stochastic_%D'] = df['Stochastic_%K'].rolling(window=3).mean()

    df['OBV'] = df['Volume'].copy()
    df['Return_1d'] = df['Close'].pct_change(1)
    df['Return_5d'] = df['Close'].pct_change(5)
    df['Return_10d'] = df['Close'].pct_change(10)

    return df

def preprocess_aligned(file_path, output_path):
    """
    Loads raw data, trims early rows based on indicator validity,
    normalizes numeric columns, and preserves Close_raw.
    """
    df = pd.read_csv(file_path, parse_dates=["Date"])
    df.ffill(inplace=True)
    df.bfill(inplace=True)

    # Determine valid range using indicators
    df_indicators = calculate_indicators(df.copy())
    df_indicators.dropna(inplace=True)
    df_indicators.reset_index(drop=True, inplace=True)

    # Preserve raw Close
    df_indicators["Close_raw"] = df_indicators["Close"]

    # Normalize all numeric columns
    numeric_cols = df_indicators.select_dtypes(include=[np.number]).columns.tolist()
    scaler = MinMaxScaler()
    df_indicators[numeric_cols] = scaler.fit_transform(df_indicators[numeric_cols])

    # Restore raw Close after normalization
    df_indicators["Close_raw"] = df["Close"].iloc[-len(df_indicators):].reset_index(drop=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_indicators.to_csv(output_path, index=False)
    print(f"✅ Aligned preprocessing saved to: {output_path}")

def validate_timestamp_alignment(input_path, output_path):
    """
    Confirms that timestamps and timezone info are intact and consistent
    between the raw and aligned preprocessed files.
    """
    raw_df = pd.read_csv(input_path)
    processed_df = pd.read_csv(output_path)

    for df, label in [(raw_df, "raw"), (processed_df, "aligned")]:
        if "Date" not in df.columns:
            print(f"⚠️ 'Date' column missing in {label} file: {input_path}")
            return
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    if not raw_df["Date"].isin(processed_df["Date"]).all():
        print(f"❌ Timestamp mismatch detected in: {os.path.basename(input_path)}")
    else:
        print(f"✅ Timestamp alignment confirmed for: {os.path.basename(input_path)}")

    for df, label in [(raw_df, "raw"), (processed_df, "aligned")]:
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
# Run preprocessing for all tickers
# --------------------------------------
input_dir = "Module1_DataIngestion"
output_dir = "Module4_2ndPreprocessing"

for filename in os.listdir(input_dir):
    if filename.endswith("_ohlcv_data.csv"):
        ticker_name = filename.replace("_ohlcv_data.csv", "")
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, f"{ticker_name}_preprocessed_aligned.csv")
        preprocess_aligned(input_path, output_path)
        validate_timestamp_alignment(input_path, output_path)