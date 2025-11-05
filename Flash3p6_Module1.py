import yfinance as yf
import os

# List of tickers
tickers = {
    "BITF": "bitfarms", # Bitfarms Ltd.
    "BTBT": "bit_digital", # Bit Digital, Inc.
    "BYND": "beyond_meat", # Beyond Meat, Inc.
    "CLOV": "clover", # Clover Health Investments, Corp.
    "DNUT": "krispykreme", # Krispy Kreme, Inc.
    "FUBO": "fubotv", # fuboTV Inc.
    "JBLU": "jetblue", # JetBlue Airways Corporation
    "PLUG": "plugpower", # Plug Power Inc.

}

# Target folder for saving CSVs
folder_path = "Module1_DataIngestion"
os.makedirs(folder_path, exist_ok=True)

# Loop through tickers and save OHLCV data
for symbol, name in tickers.items():
    data = yf.Ticker(symbol).history(period="1y", interval="1d")
    file_path = os.path.join(folder_path, f"{name}_ohlcv_data.csv")
    data.to_csv(file_path)
    print(f"Saved {name.title()} data to: {file_path}")