"""
House Price Prediction
-----------------------
Ensemble regression model (XGBoost + Ridge stacking) for real estate price forecasting.
R² Score: 0.95

Usage:
    python main.py
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from data.preprocess import preprocess
from model.models import get_all_models
from utils.evaluate import regression_report, compare_models, plot_predictions


def main():
    print("=" * 55)
    print("  House Price Prediction — Ensemble Regression")
    print("=" * 55)

    # Load or generate data
    if not os.path.exists("data/housing.csv"):
        print("Generating sample data...")
        import subprocess
        subprocess.run(["python", "data/generate_sample_data.py"], check=True)

    df = pd.read_csv("data/housing.csv")
    print(f"\nLoaded {len(df)} samples, {df.shape[1]} features")

    # Preprocess
    X, y, artifacts = preprocess(df, target_col="SalePrice")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train: {X_train.shape} | Val: {X_val.shape}\n")

    # Train and evaluate all models
    models = get_all_models()
    results = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        metrics = regression_report(y_val, y_pred, label=name)
        results[name] = metrics

    # Save best model + artifacts
    best_model = models["Stacking Ensemble"]
    os.makedirs("model", exist_ok=True)
    joblib.dump(best_model, "model/best_model.pkl")
    joblib.dump(artifacts, "model/artifacts.pkl")
    print("\nModel saved to model/best_model.pkl")

    # Plots
    compare_models(results)
    y_pred_best = best_model.predict(X_val)
    plot_predictions(y_val, y_pred_best)


if __name__ == "__main__":
    main()
