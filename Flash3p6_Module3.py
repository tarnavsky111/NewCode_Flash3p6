import pandas as pd
import numpy as np
import os

def calculate_indicators(df):
    """
    Adds SMA, EMA, RSI, MACD, Bollinger Bands, Stochastic Oscillator,
    On-Balance Volume (OBV), and lagged returns to the DataFrame.
    All calculations are based on normalized 'Close', while 'Close_raw' is preserved.
    """
    # Multiple SMA/EMA timeframes
    for period in [5, 10, 20, 30]:
        df[f'SMA_{period}'] = df['Close'].rolling(window=period).mean()
        df[f'EMA_{period}'] = df['Close'].ewm(span=period, adjust=False).mean()

    # RSI
    delta = df['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # MACD
    ema_fast = df['Close'].ewm(span=12, adjust=False).mean()
    ema_slow = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema_fast - ema_slow
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

    # Bollinger Bands
    df['BB_Middle'] = df['Close'].rolling(window=20).mean()
    df['BB_Std'] = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = df['BB_Middle'] + 2 * df['BB_Std']
    df['BB_Lower'] = df['BB_Middle'] - 2 * df['BB_Std']

    # Stochastic Oscillator
    low_min = df['Low'].rolling(window=14).min()
    high_max = df['High'].rolling(window=14).max()
    df['Stochastic_%K'] = 100 * ((df['Close'] - low_min) / (high_max - low_min))
    df['Stochastic_%D'] = df['Stochastic_%K'].rolling(window=3).mean()

    # On-Balance Volume (OBV)
    obv = [0]
    for i in range(1, len(df)):
        if df['Close'][i] > df['Close'][i - 1]:
            obv.append(obv[-1] + df['Volume'][i])
        elif df['Close'][i] < df['Close'][i - 1]:
            obv.append(obv[-1] - df['Volume'][i])
        else:
            obv.append(obv[-1])
    df['OBV'] = obv

    # Lagged Returns
    df['Return_1d'] = df['Close'].pct_change(1)
    df['Return_5d'] = df['Close'].pct_change(5)
    df['Return_10d'] = df['Close'].pct_change(10)

    return df

def validate_timestamp_alignment(input_path, output_path):
    """
    Confirms that timestamps and timezone info are intact and consistent
    between the preprocessed and indicator-enriched files.
    """
    raw_df = pd.read_csv(input_path)
    processed_df = pd.read_csv(output_path)

    # Ensure 'Date' column exists and is datetime
    for df, label in [(raw_df, "preprocessed"), (processed_df, "indicators")]:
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
    for df, label in [(raw_df, "preprocessed"), (processed_df, "indicators")]:
        if pd.api.types.is_datetime64_any_dtype(df["Date"]):
            tz = df["Date"].dt.tz
        else:
            tz = None
        if label == "preprocessed":
            raw_tz = tz
        else:
            processed_tz = tz

    if raw_tz != processed_tz:
        print(f"⚠️ Timezone mismatch in: {os.path.basename(input_path)}")
    else:
        print(f"✅ Timezone consistency confirmed for: {os.path.basename(input_path)}")

# --------------------------------------
# Dynamically Load Tickers from Module2
# --------------------------------------
input_folder = "Module2_Preprocessing"
output_folder = "Module3_Indicators"
os.makedirs(output_folder, exist_ok=True)

for filename in os.listdir(input_folder):
    if filename.endswith("_preprocessed.csv"):
        ticker_name = filename.replace("_preprocessed.csv", "")
        input_path = os.path.join(input_folder, filename)
        output_path = os.path.join(output_folder, f"{ticker_name}_indicators.csv")

        df = pd.read_csv(input_path)

        # Preserve Close_raw before dropping NaNs
        close_raw = df["Close_raw"].copy() if "Close_raw" in df.columns else None

        df = calculate_indicators(df)

        # Restore Close_raw after calculations
        if close_raw is not None:
            df["Close_raw"] = close_raw

        df = df.dropna().reset_index(drop=True)
        df.to_csv(output_path, index=False)
        print(f"✅ Indicators saved to: {output_path}")

        validate_timestamp_alignment(input_path, output_path)