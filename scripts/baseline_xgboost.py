"""
scripts/baseline_xgboost.py
───────────────────────────
Trains an XGBoost model as a fast baseline to compare against the
existing BiLSTM model. This helps us quantify if the extra latency of the
BiLSTM (plus MC Dropout) is worth the accuracy gain over a fast tree-based model.
"""

import os
import time
import argparse
from datetime import date, timedelta
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.feature_engineering import engineer_features
from app.tasks.retrain import _load_crop_data, _create_sequences
from app.database import SyncSession

def train_xgboost_baseline(crop: str, mandi: str):
    print(f"Training XGBoost Baseline for {crop} at {mandi}...")
    
    session = SyncSession()
    if session is None:
        print("Database not available.")
        return

    try:
        # Load 3 years of data
        df = _load_crop_data(session, crop, mandi, years=3)
        if len(df) < 100:
            print(f"Insufficient data for {crop}/{mandi}.")
            return
            
        features_df = engineer_features(df, keep_date=True)
        if len(features_df) < 100:
            print("Insufficient data after feature engineering.")
            return

        dates = features_df.pop("date")
        labels = df.assign(date=pd.to_datetime(df["date"])).set_index("date").modal_price
        if not labels.index.is_unique:
            raise ValueError("Ambiguous series dates")
        target_date = dates + pd.Timedelta(days=30)
        observed = target_date.map(labels)
        boundary = dates.iloc[int(len(dates) * .8)]
        training = observed.notna() & (target_date < boundary)
        validation = observed.notna() & (dates >= boundary)
        X_train = features_df[training].to_numpy(dtype=np.float32)
        X_test = features_df[validation].to_numpy(dtype=np.float32)
        y_train = observed[training].to_numpy(dtype=np.float32)
        y_test = observed[validation].to_numpy(dtype=np.float32)
        if min(len(X_train), len(X_test)) == 0:
            raise ValueError("No exact 30-day price in one partition")

        print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
        
        model = xgb.XGBRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )
        
        t0 = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - t0
        
        t1 = time.time()
        preds = model.predict(X_test)
        inference_time = time.time() - t1
        
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mape = np.mean(np.abs((y_test - preds) / y_test)) * 100
        
        print(f"\n--- XGBoost Results (30 day horizon) ---")
        print(f"MAE:  {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"MAPE: {mape:.2f}%")
        print(f"Training time:  {training_time:.2f} seconds")
        print(f"Inference time: {inference_time*1000:.2f} ms for {len(X_test)} samples")
        print(f"Inference/sample: {(inference_time/len(X_test))*1000:.3f} ms")
        
    finally:
        session.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--crop", type=str, default="Wheat")
    parser.add_argument("--mandi", type=str, default="Indore Mandi")
    args = parser.parse_args()
    
    train_xgboost_baseline(args.crop, args.mandi)
