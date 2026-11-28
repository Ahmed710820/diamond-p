[README.md](https://github.com/user-attachments/files/35544652/README.md)
# Diamond Price Prediction

A university machine learning project that predicts the price of a diamond from its physical characteristics (carat, cut, color, clarity, depth, table, x, y, z).

## Dataset

The classic **diamonds** dataset (53,940 diamonds) from the R package [ggplot2](https://ggplot2.tidyverse.org/reference/diamonds.html) by Hadley Wickham. Documentation: https://www.tensorflow.org/datasets/catalog/diamonds. The script loads a CSV copy hosted in the [seaborn-data](https://github.com/mwaskom/seaborn-data) repository.

## What the project does

1. **Loads and cleans the data**: removes duplicates, rows with zero dimensions and extreme outliers, and encodes cut, color and clarity as ordered numbers.
2. **Trains two models**: K-Nearest Neighbors (KNN) and Decision Tree regression.
3. **Evaluates them** with regression metrics (R², MAE, RMSE, MAPE, 5-fold cross-validated R²) and with classification metrics (precision, recall, F1) after grouping prices into Low / Medium / High.
4. **Plots the results**: price distribution, correlation matrix, actual vs predicted prices, model comparison, feature importance and confusion matrices.

## Results

| Model | R² | MAE | RMSE | MAPE (%) | Precision | Recall |
|---|---|---|---|---|---|---|
| KNN | 0.966 | $372 | $724 | 10.2 | 0.940 | 0.941 |
| Decision Tree | 0.974 | $317 | $630 | 8.5 | 0.949 | 0.950 |

The Decision Tree performs slightly better on every metric. Both models are a little less accurate on very expensive diamonds.

## How to run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python diamond_price_prediction.py
```

The script saves `results_overview.png`, `feature_importance.png` and `confusion_matrices.png`.

## Tools

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn.
