import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer


def preprocess(df: pd.DataFrame, target_col="SalePrice", fit=True, artifacts=None):
    """
    Full preprocessing pipeline.
    Returns X (array), y (array or None), and artifacts dict for reuse at inference.
    """
    df = df.copy()

    # Separate target
    y = None
    if target_col in df.columns:
        y = np.log1p(df[target_col].values)  # log-transform target
        df.drop(columns=[target_col], inplace=True)

    # Identify categorical and numeric columns
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()

    # Feature engineering
    if "YearBuilt" in df.columns:
        df["HouseAge"] = 2023 - df["YearBuilt"]
    if "GrLivArea" in df.columns and "LotArea" in df.columns:
        df["LivAreaRatio"] = df["GrLivArea"] / (df["LotArea"] + 1)

    num_cols = df.select_dtypes(include=["number"]).columns.tolist()

    if fit:
        artifacts = {}

        # Encode categoricals
        encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        artifacts["encoders"] = encoders

        # Impute numerics
        imputer = SimpleImputer(strategy="median")
        df[num_cols] = imputer.fit_transform(df[num_cols])
        artifacts["imputer"] = imputer

        # Scale
        scaler = StandardScaler()
        X = scaler.fit_transform(df)
        artifacts["scaler"] = scaler
        artifacts["feature_names"] = list(df.columns)
    else:
        assert artifacts is not None, "Pass artifacts from training for inference."
        for col in cat_cols:
            le = artifacts["encoders"].get(col)
            if le:
                df[col] = df[col].astype(str).map(
                    lambda x, le=le: le.transform([x])[0] if x in le.classes_ else 0
                )
        df[num_cols] = artifacts["imputer"].transform(df[num_cols])
        X = artifacts["scaler"].transform(df)

    return X, y, artifacts
