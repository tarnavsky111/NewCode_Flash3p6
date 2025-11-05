import os
import pandas as pd
import numpy as np

# -----------------------------
# Configuration
# -----------------------------
forecast_folder = "Module7_2ndForecasting"
raw_folder = "Module4_2ndPreprocessing"
output_folder = "Module9_FinalNumbers"
os.makedirs(output_folder, exist_ok=True)

# -----------------------------
# Final Price Reconstruction
# -----------------------------
def reconstruct_predicted_prices(ticker, forecast_df, raw_df):
    # Ensure Date column is datetime
    forecast_df['Date'] = pd.to_datetime(forecast_df['Date'], errors='coerce')
    raw_df['Date'] = pd.to_datetime(raw_df['Date'], errors='coerce')

    # Merge on Date
    merged = pd.merge(
        forecast_df[['Date', 'Predicted_Return']],
        raw_df[['Date', 'Close_raw']],
        on='Date',
        how='inner'
    ).dropna().sort_values('Date').reset_index(drop=True)

    if merged.empty or len(merged) < 2:
        print(f"⚠️ Insufficient merged rows for {ticker}; skipping.")
        return None

    # Reconstruct predicted prices from cumulative returns
    predicted_prices = [merged['Close_raw'].iloc[0]]
    for i in range(1, len(merged)):
        next_price = predicted_prices[-1] + merged['Predicted_Return'].iloc[i]
        predicted_prices.append(next_price)

    merged['Predicted_Price'] = predicted_prices
    merged.rename(columns={'Close_raw': 'Actual_Close'}, inplace=True)

    return merged[['Date', 'Actual_Close', 'Predicted_Price']]

# -----------------------------
# Main Loop
# -----------------------------
for file in sorted(os.listdir(forecast_folder)):
    if not file.endswith("_dual_predictions.csv"):
        continue

    ticker = file.replace("_dual_predictions.csv", "")
    forecast_path = os.path.join(forecast_folder, file)
    raw_path = os.path.join(raw_folder, f"{ticker}_preprocessed_aligned.csv")

    if not os.path.exists(raw_path):
        print(f"⚠️ Missing raw file for {ticker}; expected at: {raw_path}")
        continue

    try:
        forecast_df = pd.read_csv(forecast_path)
        raw_df = pd.read_csv(raw_path)
    except Exception as e:
        print(f"⚠️ Failed to read data for {ticker}: {e}")
        continue

    print(f"\n--- Reconstructing prices for {ticker} ---")
    result_df = reconstruct_predicted_prices(ticker, forecast_df, raw_df)
    if result_df is not None:
        out_path = os.path.join(output_folder, f"{ticker}_final_prices.csv")
        result_df.to_csv(out_path, index=False)
        print(f"✅ Final price output saved to: {out_path}")