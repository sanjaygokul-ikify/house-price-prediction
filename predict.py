"""
Predict house price for a custom input.

Usage:
    python predict.py --sqft 1800 --bedrooms 3 --bathrooms 2 --year_built 2005 --garage 2
"""

import argparse
import numpy as np
import pandas as pd
import joblib

from data.preprocess import preprocess


def main():
    parser = argparse.ArgumentParser(description="Predict house sale price")
    parser.add_argument("--sqft", type=int, default=1500)
    parser.add_argument("--bedrooms", type=int, default=3)
    parser.add_argument("--bathrooms", type=float, default=2.0)
    parser.add_argument("--year_built", type=int, default=2000)
    parser.add_argument("--garage", type=int, default=2)
    parser.add_argument("--lot_area", type=int, default=9000)
    parser.add_argument("--overall_qual", type=int, default=6)
    args = parser.parse_args()

    try:
        model = joblib.load("model/best_model.pkl")
        artifacts = joblib.load("model/artifacts.pkl")
    except FileNotFoundError:
        print("No trained model found. Run: python main.py first.")
        return

    row = {
        "GrLivArea": args.sqft,
        "BedroomAbvGr": args.bedrooms,
        "FullBath": args.bathrooms,
        "YearBuilt": args.year_built,
        "GarageCars": args.garage,
        "LotArea": args.lot_area,
        "OverallQual": args.overall_qual,
        "Neighborhood": "NAmes",
        "HouseStyle": "1Story",
        "PoolArea": 0,
        "Fireplaces": 0,
    }

    df = pd.DataFrame([row])
    X, _, _ = preprocess(df, target_col=None, fit=False, artifacts=artifacts)
    log_pred = model.predict(X)[0]
    price = np.expm1(log_pred)

    print("\n" + "=" * 40)
    print("  House Price Prediction")
    print("=" * 40)
    print(f"  Living Area   : {args.sqft:,} sqft")
    print(f"  Bedrooms      : {args.bedrooms}")
    print(f"  Bathrooms     : {args.bathrooms}")
    print(f"  Year Built    : {args.year_built}")
    print(f"  Garage Cars   : {args.garage}")
    print(f"  Lot Area      : {args.lot_area:,} sqft")
    print(f"  Overall Qual  : {args.overall_qual}/10")
    print("-" * 40)
    print(f"  Predicted Price: ${price:,.0f}")
    print("=" * 40)


if __name__ == "__main__":
    main()
