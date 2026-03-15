import pandas as pd
import numpy as np
from pathlib import Path
from time import perf_counter

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

PROCESSED = Path("data/processed")
OUTPUTS = Path("outputs")

df = pd.read_csv(PROCESSED / "combined_ml_dataset.csv")

feature_cols = [
    "minutes",
    "matches",
    "assists",
    "shots_per90",
    "xg_per90",
    "goals_per90",
    "interceptions_per90",
    "total_interceptions",
    "tackles_per90",
    "tackle_success_rate",
    "fouls_per90",
    "yellow_cards"
]

target_col = "rating"

X = df[feature_cols]
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42)
}

results = []
feature_importance_rows = []

for name, model in models.items():
    start = perf_counter()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    end = perf_counter()

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    results.append({
        "Model": name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "Training Time (s)": round(end - start, 4)
    })

    if hasattr(model, "feature_importances_"):
        for feature, importance in zip(feature_cols, model.feature_importances_):
            feature_importance_rows.append({
                "Model": name,
                "Feature": feature,
                "Importance": importance
            })

results_df = pd.DataFrame(results).sort_values("RMSE")
print("\nModel Results:")
print(results_df)

OUTPUTS.mkdir(exist_ok=True)
results_df.to_csv(OUTPUTS / "model_results.csv", index=False)

if feature_importance_rows:
    fi_df = pd.DataFrame(feature_importance_rows).sort_values(
        ["Model", "Importance"], ascending=[True, False]
    )
    fi_df.to_csv(OUTPUTS / "feature_importance.csv", index=False)

# Example prediction using the best model
best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]

sample_player = pd.DataFrame([{
    "minutes": 2500,
    "matches": 32,
    "assists": 8,
    "shots_per90": 2.5,
    "xg_per90": 0.35,
    "goals_per90": 0.40,
    "interceptions_per90": 1.2,
    "total_interceptions": 38,
    "tackles_per90": 1.8,
    "tackle_success_rate": 58.0,
    "fouls_per90": 0.9,
    "yellow_cards": 4
}])

predicted_rating = best_model.predict(sample_player)[0]

print(f"\nBest Model: {best_model_name}")
print(f"Predicted Rating for sample player: {predicted_rating:.2f}")