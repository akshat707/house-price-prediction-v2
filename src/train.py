import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.svm import SVR
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# =============================
# Paths
# =============================
DATA_PATH = "data/synthetic_real_estate_20_features.csv"
os.makedirs("data", exist_ok=True)
os.makedirs("figures", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# =============================
# Features
# =============================
FEATURES = [
    "rooms", "bathrooms", "lot_size_sqft", "building_age_years",
    "distance_city_center_km", "crime_rate_index", "school_rating",
    "public_transport_score", "parking_spots", "has_garden",
    "has_pool", "floor_number", "material_quality_score",
    "energy_efficiency_rating", "property_tax_rate_percent",
    "hoa_fee_monthly", "proximity_to_park_km", "noise_level_index",
    "maintenance_cost_monthly", "internet_speed_mbps"
]

TARGET = "price"

# =============================
# Dataset generation
# =============================
def generate_dataset(path):
    np.random.seed(42)
    n = 2000

    X = pd.DataFrame({
        "rooms": np.random.randint(1, 6, n),
        "bathrooms": np.random.randint(1, 4, n),
        "lot_size_sqft": np.random.randint(500, 6000, n),
        "building_age_years": np.random.randint(0, 50, n),
        "distance_city_center_km": np.random.uniform(0.5, 30, n),
        "crime_rate_index": np.random.uniform(0, 100, n),
        "school_rating": np.random.uniform(1, 10, n),
        "public_transport_score": np.random.uniform(1, 10, n),
        "parking_spots": np.random.randint(0, 4, n),
        "has_garden": np.random.randint(0, 2, n),
        "has_pool": np.random.randint(0, 2, n),
        "floor_number": np.random.randint(0, 20, n),
        "material_quality_score": np.random.uniform(1, 10, n),
        "energy_efficiency_rating": np.random.uniform(1, 10, n),
        "property_tax_rate_percent": np.random.uniform(0.5, 3.0, n),
        "hoa_fee_monthly": np.random.uniform(0, 5000, n),
        "proximity_to_park_km": np.random.uniform(0.1, 5, n),
        "noise_level_index": np.random.uniform(30, 90, n),
        "maintenance_cost_monthly": np.random.uniform(1000, 15000, n),
        "internet_speed_mbps": np.random.uniform(10, 1000, n),
    })

    price = (
        X["rooms"] * 500000 +
        X["bathrooms"] * 350000 +
        X["lot_size_sqft"] * 120 -
        X["building_age_years"] * 8000 -
        X["distance_city_center_km"] * 20000 -
        X["crime_rate_index"] * 1500 +
        X["school_rating"] * 90000 +
        X["public_transport_score"] * 60000 +
        X["parking_spots"] * 100000 +
        X["has_garden"] * 150000 +
        X["has_pool"] * 250000 +
        X["material_quality_score"] * 120000 +
        X["energy_efficiency_rating"] * 80000 +
        np.random.normal(0, 20000, n)
    )

    X[TARGET] = price
    X.to_csv(path, index=False)

# Generate dataset if missing or empty
if not os.path.exists(DATA_PATH) or os.path.getsize(DATA_PATH) == 0:
    generate_dataset(DATA_PATH)

# =============================
# Load data
# =============================
df = pd.read_csv(DATA_PATH)
X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

results = {}

# =============================
# Linear Regression
# =============================
lin = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

lin.fit(X_train, y_train)
y_pred = lin.predict(X_test)

results["linear_regression"] = {
    "R2": r2_score(y_test, y_pred),
    "MAE": mean_absolute_error(y_test, y_pred),
    "RMSE": np.sqrt(mean_squared_error(y_test, y_pred))}


plt.scatter(y_test, y_pred, alpha=0.4)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Linear Regression")
plt.savefig("figures/pred_vs_actual_linear.png")
plt.close()

# =============================
# Lasso & Ridge
# =============================
lasso = GridSearchCV(
    Pipeline([("scaler", StandardScaler()), ("lasso", Lasso(max_iter=10000))]),
    {"lasso__alpha": [0.1, 1, 10, 50]},
    cv=5
)

ridge = GridSearchCV(
    Pipeline([("scaler", StandardScaler()), ("ridge", Ridge())]),
    {"ridge__alpha": np.logspace(-2, 2, 10)},
    cv=5
)

lasso.fit(X_train, y_train)
ridge.fit(X_train, y_train)

results["lasso_regression"] = {
    "best_alpha": lasso.best_params_["lasso__alpha"],
    "R2": lasso.score(X_test, y_test)
}

results["ridge_regression"] = {
    "best_alpha": ridge.best_params_["ridge__alpha"],
    "R2": ridge.score(X_test, y_test)
}

# =============================
# PCA
# =============================
pca = PCA().fit(StandardScaler().fit_transform(X_train))
plt.plot(np.cumsum(pca.explained_variance_ratio_))
plt.xlabel("Components")
plt.ylabel("Cumulative Variance")
plt.savefig("figures/pca_scree.png")
plt.close()

# =============================
# Save metrics
# =============================
with open("outputs/metrics_summary.json", "w") as f:
    json.dump(results, f, indent=4)

print("✅ Project completed successfully")
