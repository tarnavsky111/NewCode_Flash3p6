import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, GRU, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# -----------------------------
# Configuration
# -----------------------------
INPUT_FOLDER = "Module4_2ndPreprocessing"
OUTPUT_FOLDER = "Module7_2ndForecasting"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

LOOKBACK = 30
EPOCHS = 100
BATCH_SIZE = 32
PATIENCE = 10

# -----------------------------
# Smoothing Control
# -----------------------------
TICKERS_TO_SMOOTH = {
    'beyond_meat': 'rolling',     # apply rolling mean
    'bit_digital': 'rolling',     # apply rolling mean
    'bitfarms': 'rolling',     # apply rolling mean
    'clover': 'rolling',     # apply rolling mean
    'plugpower': 'rolling',     # apply rolling mean
    'abc': 'ema',         # apply exponential smoothing
    # Add more tickers as needed
}

# -----------------------------
# Feature Selection
# -----------------------------
directional_features = [
    'RSI', 'MACD', 'MACD_Signal',
    'Stochastic_%K', 'Stochastic_%D',
    'BB_Upper', 'BB_Lower', 'BB_Middle', 'BB_Std',
    'SMA_5', 'SMA_10', 'SMA_20', 'SMA_30',
    'EMA_5', 'EMA_10', 'EMA_20', 'EMA_30',
    'Return_1d', 'Return_5d', 'Return_10d',
    'OBV'
]
base_features = ['Close']

# -----------------------------
# Sequence Builder with Optional Smoothing
# -----------------------------
def create_dual_targets(features, lookback, ticker, smoothing_method=None):
    X_list, y_return, y_direction = [], [], []
    T = features.shape[0]

    # Apply smoothing to Close column if needed
    close_series = pd.Series(features[:, 0])
    if smoothing_method == 'rolling':
        smoothed = close_series.rolling(window=3, min_periods=1).mean()
    elif smoothing_method == 'ema':
        smoothed = close_series.ewm(span=3, adjust=False).mean()
    else:
        smoothed = close_series

    for i in range(lookback, T - 1):
        seq = features[i - lookback:i].copy()
        future_return = smoothed[i + 1] - smoothed[i]
        if np.isnan(seq).any() or pd.isna(future_return):
            continue
        X_list.append(seq)
        y_return.append(future_return)
        y_direction.append(int(future_return > 0))
    if len(X_list) == 0:
        return np.empty((0, lookback, features.shape[1])), np.empty((0,)), np.empty((0,))
    return np.asarray(X_list), np.asarray(y_return), np.asarray(y_direction)

# -----------------------------
# Timestamp Validator
# -----------------------------
def validate_alignment(df):
    if 'Date' not in df.columns:
        raise ValueError("❌ 'Date' column missing.")
    if df['Date'].duplicated().any():
        raise ValueError("❌ Duplicate dates found.")
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    if df['Date'].isna().any():
        raise ValueError("❌ Invalid timestamps.")
    try:
        tz_info = df['Date'].dt.tz
        print("✅ Timezone-aware timestamps." if tz_info is not None else "✅ Naive timestamps.")
    except Exception as e:
        print(f"⚠️ Timezone check failed: {e}")

# -----------------------------
# Loss Plot Saver
# -----------------------------
def save_loss_plot(history, ticker, output_folder):
    plt.figure(figsize=(8, 5))
    plt.plot(history.history['loss'], label='Total Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.plot(history.history['return_output_loss'], label='Return Loss')
    plt.plot(history.history['direction_output_loss'], label='Direction Loss')
    plt.title(f'{ticker.upper()} Hybrid Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    filename = os.path.join(output_folder, f"{ticker}_loss_curve.png")
    plt.savefig(filename)
    plt.close()
    print(f"📉 Saved loss curve to {filename}")

# -----------------------------
# Training Summary
# -----------------------------
def save_training_summary(history, y_true, y_pred, y_dir_true, y_dir_pred, ticker):
    final_train = history.history['loss'][-1]
    final_val = history.history['val_loss'][-1]
    gap = (final_val - final_train) / final_train if final_train > 0 else float('inf')
    confidence = "High" if gap < 0.10 else "Moderate" if gap < 0.30 else "Low"

    dir_acc = np.mean((y_dir_pred > 0.5).astype(int) == y_dir_true)

    summary_path = os.path.join(OUTPUT_FOLDER, f"{ticker}_training_summary.txt")
    with open(summary_path, 'w') as f:
        f.write(f"Ticker: {ticker}\n")
        f.write(f"Final Training Loss: {final_train:.6f}\n")
        f.write(f"Final Validation Loss: {final_val:.6f}\n")
        f.write(f"Loss Gap: {gap:.2%}\n")
        f.write(f"Confidence Level: {confidence}\n")
        f.write(f"Directional Accuracy: {dir_acc:.2%}\n")
    print(f"🧾 Saved training summary to {summary_path}")

# -----------------------------
# Forecasting Function
# -----------------------------
def predict_with_dual_output_model(df, ticker):
    df = df.dropna().reset_index(drop=True)
    validate_alignment(df)

    feature_cols = [col for col in base_features + directional_features if col in df.columns]
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(subset=feature_cols, inplace=True)

    split_idx = int(len(df) * 0.8)
    train_data = df.iloc[:split_idx]
    scaler = MinMaxScaler()
    scaler.fit(train_data[feature_cols])
    scaled_data = scaler.transform(df[feature_cols])

    smoothing_method = TICKERS_TO_SMOOTH.get(ticker.lower(), None)
    X, y_return, y_direction = create_dual_targets(scaled_data, LOOKBACK, ticker, smoothing_method)
    if X.shape[0] == 0:
        print("⚠️ No valid sequences — skipping.")
        return None

    split = int(len(X) * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train_ret, y_val_ret = y_return[:split], y_return[split:]
    y_train_dir, y_val_dir = y_direction[:split], y_direction[split:]

    # Model
    input_layer = Input(shape=(LOOKBACK, len(feature_cols)))
    x = GRU(32, return_sequences=True)(input_layer)
    x = Dropout(0.2)(x)
    x = LSTM(64)(x)
    x = Dropout(0.2)(x)

    return_output = Dense(1, name='return_output')(x)
    direction_output = Dense(1, activation='sigmoid', name='direction_output')(x)

    model = Model(inputs=input_layer, outputs=[return_output, direction_output])
    model.compile(
        optimizer='adam',
        loss={'return_output': 'mse', 'direction_output': 'binary_crossentropy'},
        loss_weights={'return_output': 1.0, 'direction_output': 0.5},
        metrics={'direction_output': 'accuracy'}
    )

    es = EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True)
    rl = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)

    history = model.fit(
        X_train,
        {'return_output': y_train_ret, 'direction_output': y_train_dir},
        validation_data=(X_val, {'return_output': y_val_ret, 'direction_output': y_val_dir}),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[es, rl],
        verbose=1
    )

    save_loss_plot(history, ticker, OUTPUT_FOLDER)

    # Predict
    y_pred_ret, y_pred_dir = model.predict(X, batch_size=BATCH_SIZE)
    y_pred_ret = y_pred_ret.flatten()
    y_pred_dir = y_pred_dir.flatten()

    dates = df['Date'].iloc[LOOKBACK: LOOKBACK + X.shape[0]].reset_index(drop=True)
    historical_df = pd.DataFrame({
        'Date': dates,
        'Predicted_Return': y_pred_ret,
        'Actual_Return': y_return,
        'Predicted_Direction': (y_pred_dir > 0.5).astype(int),
        'Actual_Direction': y_direction,
        'Direction_Match': ((y_pred_dir > 0.5).astype(int) == y_direction).astype(int)
    })

    save_training_summary(history, y_return, y_pred_ret, y_direction, y_pred_dir, ticker)

    # Future prediction
    last_seq = scaled_data[-LOOKBACK:].reshape(1, LOOKBACK, len(feature_cols))
    future_ret, future_dir = model.predict(last_seq)
    future_date = df['Date'].max() + pd.Timedelta(days=1)

    future_df = pd.DataFrame({
        'Date': [future_date],
        'Predicted_Return': [future_ret[0][0]],
        'Predicted_Direction': [int(future_dir[0][0] > 0.5)]
    })

    return pd.concat([historical_df, future_df], ignore_index=True)

# -----------------------------
# Batch Loop
# -----------------------------
for file in os.listdir(INPUT_FOLDER):
    if file.endswith("_preprocessed_aligned.csv"):
        ticker = file.replace("_preprocessed_aligned.csv", "")
        print(f"\n--- Processing {ticker.upper()} ---")
        df = pd.read_csv(os.path.join(INPUT_FOLDER, file))
        result_df = predict_with_dual_output_model(df, ticker)
        if result_df is not None:
            result_df.to_csv(os.path.join(OUTPUT_FOLDER, f"{ticker}_dual_predictions.csv"), index=False)