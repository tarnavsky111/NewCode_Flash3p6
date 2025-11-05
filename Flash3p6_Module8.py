import os
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, accuracy_score, precision_score

# -----------------------------
# Configuration
# -----------------------------
forecast_folder = "Module7_2ndForecasting"
evaluation_folder = "Module8_2ndEvaluations"
os.makedirs(evaluation_folder, exist_ok=True)

# -----------------------------
# Diagnostic Writer
# -----------------------------
def write_diagnostics(ticker, df, alignment_flag, logic_flag, signal_flag, signal_std):
    diag_path = os.path.join(evaluation_folder, f"{ticker}_diagnostics.csv")
    pd.DataFrame([{
        'Ticker': ticker.upper(),
        'Label_Alignment_Flag': alignment_flag,
        'Label_Logic_Flag': logic_flag,
        'Return_Signal_Flag': signal_flag,
        'Return_StdDev': round(signal_std, 6)
    }]).to_csv(diag_path, index=False)
    print(f"🧪 Saved diagnostics for {ticker} → {diag_path}")

# -----------------------------
# Evaluation Function
# -----------------------------
def evaluate_dual_predictions(ticker, df):
    required_cols = ['Predicted_Return', 'Actual_Return', 'Predicted_Direction', 'Actual_Direction']
    if not all(col in df.columns for col in required_cols):
        print(f"⚠️ Missing required columns for {ticker}; skipping.")
        return

    df = df.dropna(subset=required_cols).copy()
    if df.empty:
        print(f"⚠️ No valid rows for {ticker}; skipping.")
        return

    # --- Diagnostic Checks ---
    alignment_flag = "OK"
    logic_flag = "OK"
    signal_flag = "OK"

    pred = df['Predicted_Direction'].astype(int).values
    actual = df['Actual_Direction'].astype(int).values
    actual_ret = df['Actual_Return'].astype(float).values

    # 1. Label Alignment Check
    if len(pred) >= 5 and len(actual) >= 5:
        match = np.sum(pred[:5] == actual[:5])
        inverse = np.sum(pred[:5] == 1 - actual[:5])
        if inverse >= 4 and match <= 1:
            alignment_flag = "Inverted"
        elif match == 0 and inverse == 0:
            alignment_flag = "Mismatched"

    # 2. Label Logic Check
    derived_dir = (df['Actual_Return'] > 0).astype(int)
    logic_match = np.sum(derived_dir == df['Actual_Direction'])
    logic_total = len(df)
    if logic_match / logic_total < 0.9:
        logic_flag = "Inconsistent"

    # 3. Return Signal Quality
    signal_std = np.std(actual_ret)
    if signal_std < 0.001:
        signal_flag = "Flat"
    elif signal_std > 0.05:
        signal_flag = "Noisy"

    write_diagnostics(ticker, df, alignment_flag, logic_flag, signal_flag, signal_std)

    # --- Evaluation Metrics ---
    rmse = np.sqrt(mean_squared_error(df['Actual_Return'], df['Predicted_Return']))
    accuracy = accuracy_score(df['Actual_Direction'], df['Predicted_Direction'])
    precision = precision_score(df['Actual_Direction'], df['Predicted_Direction'], pos_label=1, zero_division=0)

    out_path = os.path.join(evaluation_folder, f"{ticker}_evaluation.csv")
    pd.DataFrame([{
        'Model': 'HYBRID_SMOOTHED',
        'RMSE_Return': round(rmse, 6),
        'Directional_Accuracy': round(accuracy, 4),
        'Directional_Precision': round(precision, 4)
    }]).to_csv(out_path, index=False)
    print(f"✅ Saved evaluation for {ticker} → {out_path}")

# -----------------------------
# Main Loop
# -----------------------------
for file in sorted(os.listdir(forecast_folder)):
    if not file.endswith("_dual_predictions.csv"):
        continue

    ticker = file.replace("_dual_predictions.csv", "")
    path = os.path.join(forecast_folder, file)

    try:
        df = pd.read_csv(path)
    except Exception as e:
        print(f"⚠️ Failed to read {file}: {e}")
        continue

    print(f"\n--- Evaluating {ticker} ---")
    evaluate_dual_predictions(ticker, df)

# -----------------------------
# Combine All Evaluations
# -----------------------------
summary_file = os.path.join(evaluation_folder, "all_evaluations_summary.csv")
all_results = []

for f in sorted(os.listdir(evaluation_folder)):
    if not f.endswith("_evaluation.csv"):
        continue
    t = f.replace("_evaluation.csv", "")
    df = pd.read_csv(os.path.join(evaluation_folder, f))
    df.insert(0, "Ticker", t.upper())
    all_results.append(df)

if all_results:
    combined_df = pd.concat(all_results, ignore_index=True)
    combined_df.to_csv(summary_file, index=False)
    print(f"\n📊 Combined evaluation saved to: {summary_file}")
else:
    print("\n⚠️ No evaluation files found to combine.")