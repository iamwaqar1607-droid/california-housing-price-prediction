"""
Task 3: Housing Price Prediction
Arch Technologies - Machine Learning Internship (Month 2)

Dataset: Kaggle "California Housing Prices" (housing.csv)
         Target column: median_house_value
Usage:   python housing_price_predictor.py --data housing.csv
"""

import argparse

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "median_house_value"


# ---------------------------------------------------------------- 1. LOAD
def load_data(path):
    df = pd.read_csv(path)
    print("Dataset shape:", df.shape)
    print("\nMissing values per column:")
    print(df.isnull().sum()[df.isnull().sum() > 0])
    print("\nSummary statistics:")
    print(df.describe().round(2).T.to_string(), "\n")
    return df


# ---------------------------------------------------------------- 2. CLEAN
def clean_data(df):
    before = len(df)
    df = df.drop_duplicates().copy()
    # The dataset caps every price above $500,000 at exactly 500,001, so the
    # real price of those blocks is unknown. They are removed so the model is
    # not trained on made-up targets.
    df = df[df[TARGET] < 500001].reset_index(drop=True)
    print(f"Rows before cleaning: {before} | after cleaning: {len(df)}")

    # New features that describe each block better than raw totals
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    df["population_per_household"] = df["population"] / df["households"]

    # ocean_proximity is text, so convert it to 0/1 columns
    df = pd.get_dummies(df, columns=["ocean_proximity"], dtype=int)
    return df


# ------------------------------------------------------------------- 3. EDA
def plot_price_distribution(df):
    plt.figure(figsize=(7, 4))
    sns.histplot(df[TARGET], bins=50, color="gray")
    plt.title("Distribution of House Prices")
    plt.xlabel("Median house value ($)")
    plt.tight_layout()
    plt.savefig("01_price_distribution.png", dpi=150)
    plt.close()


def plot_correlation(df):
    corr = df.corr(numeric_only=True)
    plt.figure(figsize=(11, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", annot_kws={"size": 6})
    plt.title("Correlation Between Features")
    plt.tight_layout()
    plt.savefig("02_correlation_heatmap.png", dpi=150)
    plt.close()
    print("Correlation of each feature with price:")
    print(corr[TARGET].drop(TARGET).sort_values(ascending=False).round(3).to_string(), "\n")


def plot_map(df):
    plt.figure(figsize=(7, 6))
    sc = plt.scatter(df["longitude"], df["latitude"], c=df[TARGET], s=4, cmap="viridis")
    plt.colorbar(sc, label="Median house value ($)")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("House Prices by Location")
    plt.tight_layout()
    plt.savefig("03_price_by_location.png", dpi=150)
    plt.close()


def plot_importance(imp, selected):
    top = imp.sort_values()
    plt.figure(figsize=(7, 6))
    colors = ["black" if f in selected else "lightgray" for f in top.index]
    plt.barh(top.index, top.values, color=colors)
    plt.title("Feature Importance (black = selected)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig("04_feature_importance.png", dpi=150)
    plt.close()


def plot_actual_vs_pred(y_true, y_pred, name):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, s=4, alpha=0.4, color="gray")
    lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    plt.plot(lim, lim, color="black", linestyle="--", label="Perfect prediction")
    plt.xlabel("Actual price ($)")
    plt.ylabel("Predicted price ($)")
    plt.title(f"Actual vs Predicted - {name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig("05_actual_vs_predicted.png", dpi=150)
    plt.close()


# -------------------------------------------------------------------- MAIN
def main(path):
    df = load_data(path)
    df = clean_data(df)
    plot_price_distribution(df)
    plot_correlation(df)
    plot_map(df)

    # 4. Split features / target, then train / test split (80 / 20)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    print("Training rows:", len(X_train), "| Test rows:", len(X_test), "\n")

    # 5. Fill the missing values with the median (learned from training data only)
    imputer = SimpleImputer(strategy="median")
    X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X.columns)
    X_test = pd.DataFrame(imputer.transform(X_test), columns=X.columns)

    # 6. Feature selection: keep features that matter to a Random Forest
    selector = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)
    selector.fit(X_train, y_train)
    imp = pd.Series(selector.feature_importances_, index=X.columns)
    selected = imp[imp >= 0.01].index.tolist()
    print("Feature importance:")
    print(imp.sort_values(ascending=False).round(4).to_string())
    print(f"\nSelected {len(selected)} of {len(X.columns)} features:", selected, "\n")
    plot_importance(imp, selected)
    X_train, X_test = X_train[selected], X_test[selected]

    # 7. Models
    models = {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, random_state=42),
    }

    results, fitted, preds = [], {}, {}
    for name, model in models.items():
        print(f"Training {name} ...")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        fitted[name], preds[name] = model, pred
        results.append({
            "Model": name,
            "R2": r2_score(y_test, pred),
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        })

    res_df = pd.DataFrame(results).sort_values("R2", ascending=False)
    print("\nModel comparison:\n", res_df.round(4).to_string(index=False))
    res_df.to_csv("model_comparison.csv", index=False)

    # 8. Best model: plot, save and show a few example predictions
    best = res_df.iloc[0]["Model"]
    plot_actual_vs_pred(y_test, preds[best], best)
    joblib.dump({"model": fitted[best], "features": selected, "imputer": imputer,
                 "all_features": list(X.columns)}, "housing_model.pkl")
    print(f"\nBest model: {best} (saved to housing_model.pkl)")
    print(f"R2 score: {res_df.iloc[0]['R2']:.4f} | "
          f"average error (MAE): ${res_df.iloc[0]['MAE']:,.0f}")

    print("\nExample predictions:")
    sample = pd.DataFrame({"Actual": y_test.values[:8],
                           "Predicted": preds[best][:8].round(0)})
    sample["Difference"] = (sample["Predicted"] - sample["Actual"]).round(0)
    print(sample.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="housing.csv", help="path to Kaggle housing CSV")
    main(ap.parse_args().data)
