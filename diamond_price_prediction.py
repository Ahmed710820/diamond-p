

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

sns.set_theme(style="whitegrid")

URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv"
try:
    df = pd.read_csv(URL)
except Exception:
    df = pd.read_csv("diamonds.csv")  

print("Raw shape:", df.shape)
print(df.head(), "\n")


print("Missing values:", df.isna().sum().sum())

n = len(df)
df = df.drop_duplicates()
print("Duplicates removed:", n - len(df))

n = len(df)
df = df[(df["x"] > 0) & (df["y"] > 0) & (df["z"] > 0)]      
print("Rows with zero dimensions removed:", n - len(df))

n = len(df)
df = df[(df["y"] < 20) & (df["z"] < 10) & (df["table"] < 80) & (df["depth"].between(50, 75))]
print("Extreme outliers removed:", n - len(df))


cut_order = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
color_order = ["J", "I", "H", "G", "F", "E", "D"]           
clarity_order = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

df["cut"] = df["cut"].map({v: i for i, v in enumerate(cut_order)})
df["color"] = df["color"].map({v: i for i, v in enumerate(color_order)})
df["clarity"] = df["clarity"].map({v: i for i, v in enumerate(clarity_order)})

print("Clean shape:", df.shape, "\n")

X = df.drop(columns="price")
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


models = {
    "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)),
    "Decision Tree": DecisionTreeRegressor(max_depth=12, random_state=42),
}


results, predictions = {}, {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    predictions[name] = pred
    results[name] = {
        "R2": r2_score(y_test, pred),
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
    }

results_df = pd.DataFrame(results).T
print(results_df.round(3))


fig, axes = plt.subplots(2, 3, figsize=(18, 10))


sns.histplot(df["price"], bins=50, kde=True, ax=axes[0, 0], color="steelblue")
axes[0, 0].set_title("Distribution of diamond prices")
axes[0, 0].set_xlabel("Price (USD)")


sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=axes[0, 1], cbar=False)
axes[0, 1].set_title("Correlation matrix")


sns.scatterplot(data=df.sample(5000, random_state=1), x="carat", y="price",
                alpha=0.3, ax=axes[0, 2], color="teal")
axes[0, 2].set_title("Carat vs price")


for ax, (name, pred) in zip(axes[1, :2], predictions.items()):
    ax.scatter(y_test, pred, alpha=0.2, s=8)
    lim = [0, y_test.max()]
    ax.plot(lim, lim, "r--", label="Perfect prediction")
    ax.set_title(f"{name}: actual vs predicted (R2 = {results[name]['R2']:.3f})")
    ax.set_xlabel("Actual price (USD)")
    ax.set_ylabel("Predicted price (USD)")
    ax.legend()


results_df[["R2"]].plot(kind="bar", ax=axes[1, 2], legend=False, color=["#4c72b0", "#dd8452"])
axes[1, 2].set_title("Model comparison (R2, higher is better)")
axes[1, 2].set_ylim(0.9, 1.0)
axes[1, 2].set_xticklabels(results_df.index, rotation=0)
for i, v in enumerate(results_df["R2"]):
    axes[1, 2].text(i, v + 0.001, f"{v:.3f}", ha="center")

plt.tight_layout()
plt.savefig("results_overview.png", dpi=150)


tree = models["Decision Tree"]
imp = pd.Series(tree.feature_importances_, index=X.columns).sort_values()
plt.figure(figsize=(7, 4))
imp.plot(kind="barh", color="darkcyan")
plt.title("Decision Tree - feature importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)

plt.show()
