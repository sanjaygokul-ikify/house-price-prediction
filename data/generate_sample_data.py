"""
Generate a synthetic housing dataset resembling the Ames Housing dataset.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)
N = 1460


def generate():
    os.makedirs("data", exist_ok=True)

    sqft = np.random.normal(1500, 500, N).clip(400, 4000).astype(int)
    bedrooms = np.random.choice([2, 3, 4, 5], N, p=[0.15, 0.5, 0.3, 0.05])
    bathrooms = np.random.choice([1, 1.5, 2, 2.5, 3], N, p=[0.1, 0.2, 0.4, 0.2, 0.1])
    year_built = np.random.randint(1920, 2023, N)
    garage_cars = np.random.choice([0, 1, 2, 3], N, p=[0.05, 0.2, 0.6, 0.15])
    lot_area = np.random.normal(10000, 4000, N).clip(1000, 50000).astype(int)
    overall_qual = np.random.choice(range(1, 11), N)
    neighborhood = np.random.choice(
        ["NAmes", "CollgCr", "OldTown", "Edwards", "Somerst", "NridgHt", "Gilbert", "Sawyer"],
        N
    )
    house_style = np.random.choice(["1Story", "2Story", "1.5Fin", "SFoyer"], N, p=[0.5, 0.3, 0.15, 0.05])
    has_pool = np.random.choice([0, 1], N, p=[0.93, 0.07])
    has_fireplace = np.random.choice([0, 1], N, p=[0.5, 0.5])

    # Price formula with noise
    base_price = (
        sqft * 80
        + bedrooms * 5000
        + bathrooms * 8000
        + (2023 - year_built) * (-300)
        + garage_cars * 7000
        + overall_qual * 12000
        + has_pool * 15000
        + has_fireplace * 6000
        + lot_area * 0.5
    )
    noise = np.random.normal(0, 15000, N)
    sale_price = (base_price + noise).clip(50000, 800000).astype(int)

    df = pd.DataFrame({
        "GrLivArea": sqft,
        "BedroomAbvGr": bedrooms,
        "FullBath": bathrooms,
        "YearBuilt": year_built,
        "GarageCars": garage_cars,
        "LotArea": lot_area,
        "OverallQual": overall_qual,
        "Neighborhood": neighborhood,
        "HouseStyle": house_style,
        "PoolArea": has_pool * np.random.randint(100, 800, N),
        "Fireplaces": has_fireplace,
        "SalePrice": sale_price,
    })

    df.to_csv("data/housing.csv", index=False)
    print(f"Generated {len(df)} samples → data/housing.csv")
    print(df.describe())


if __name__ == "__main__":
    generate()
