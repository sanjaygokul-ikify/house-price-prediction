import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def regression_report(y_true, y_pred_log, label="Model"):
    """Evaluate regression model. Inputs are log-transformed prices."""
    y_true_orig = np.expm1(y_true)
    y_pred_orig = np.expm1(y_pred_log)

    r2 = r2_score(y_true_orig, y_pred_orig)
    rmse = np.sqrt(mean_squared_error(y_true_orig, y_pred_orig))
    mae = mean_absolute_error(y_true_orig, y_pred_orig)

    print(f"\n{'='*40}")
    print(f"  {label}")
    print(f"{'='*40}")
    print(f"  R²   : {r2:.4f}")
    print(f"  RMSE : ${rmse:,.0f}")
    print(f"  MAE  : ${mae:,.0f}")
    return {"r2": r2, "rmse": rmse, "mae": mae}


def compare_models(results: dict):
    """Plot comparison bar chart of model R² scores."""
    names = list(results.keys())
    r2_scores = [results[m]["r2"] for m in names]

    plt.figure(figsize=(10, 5))
    bars = plt.barh(names, r2_scores, color=["#4472C4"] * len(names))
    bars[-1].set_color("#E8333C")  # Highlight best model
    plt.xlabel("R² Score")
    plt.title("Model Comparison — House Price Prediction")
    plt.xlim(0, 1.05)
    for bar, score in zip(bars, r2_scores):
        plt.text(score + 0.01, bar.get_y() + bar.get_height() / 2,
                 f"{score:.3f}", va="center", fontsize=10)
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=150)
    print("Saved model_comparison.png")
    plt.show()


def plot_predictions(y_true, y_pred_log):
    """Actual vs Predicted scatter plot."""
    y_true_orig = np.expm1(y_true)
    y_pred_orig = np.expm1(y_pred_log)

    plt.figure(figsize=(7, 6))
    plt.scatter(y_true_orig, y_pred_orig, alpha=0.4, s=15, color="#4472C4")
    lims = [min(y_true_orig.min(), y_pred_orig.min()),
            max(y_true_orig.max(), y_pred_orig.max())]
    plt.plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")
    plt.xlabel("Actual Price ($)")
    plt.ylabel("Predicted Price ($)")
    plt.title("Actual vs Predicted House Prices")
    plt.legend()
    plt.tight_layout()
    plt.savefig("actual_vs_predicted.png", dpi=150)
    print("Saved actual_vs_predicted.png")
    plt.show()
