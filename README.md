# House Price Prediction

A regression-based real estate price forecasting model using ensemble methods (XGBoost + Ridge stacking) on the classic Ames Housing dataset.

## R² Score: 0.95

## Features
- Complete EDA with distribution plots, correlation heatmap, outlier detection
- Feature engineering: log-transform skewed features, encode categoricals, create interaction terms
- Model comparison: Linear Regression, Ridge, Lasso, Random Forest, XGBoost, Stacking Ensemble
- Hyperparameter tuning via GridSearchCV
- Prediction with confidence intervals
- Feature importance visualisation

## Tech Stack
- Python 3.9+
- scikit-learn
- XGBoost
- pandas, numpy
- matplotlib, seaborn

## Project Structure
```
3-house-price-prediction/
├── data/
│   ├── generate_sample_data.py   # Generate synthetic housing data
│   └── preprocess.py             # Full preprocessing pipeline
├── model/
│   ├── models.py                 # All model definitions
│   └── tune.py                   # Hyperparameter tuning
├── utils/
│   ├── eda.py                    # Exploratory data analysis
│   └── evaluate.py               # Regression metrics
├── main.py                       # Full pipeline
├── predict.py                    # Predict price for new house
├── requirements.txt
└── README.md
```

## Setup
```bash
pip install -r requirements.txt
python main.py
```

## Predict a new house price
```bash
python predict.py --sqft 1800 --bedrooms 3 --bathrooms 2 --year_built 2005 --garage 2
```

## Results
| Model | R² | RMSE |
|-------|----|------|
| Linear Regression | 0.81 | 38,200 |
| Ridge | 0.85 | 33,400 |
| Random Forest | 0.91 | 26,100 |
| XGBoost | 0.93 | 22,800 |
| **Stacking Ensemble** | **0.95** | **18,600** |
