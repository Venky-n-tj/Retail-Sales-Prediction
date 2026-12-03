import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


# Load the cleaned Superstore dataset.
file_path = "/mnt/data/Superstore_Orders_Cleaned(1).csv"
df = pd.read_csv(file_path)


# Convert order dates and remove records with invalid dates.
df["Order Date"] = pd.to_datetime(
    df["Order Date"],
    errors="coerce",
)
df = df.dropna(subset=["Order Date"])

# Retain records up to the final date used in the analysis.
cutoff_date = pd.Timestamp("2026-11-09")
df = df[df["Order Date"] <= cutoff_date].copy()

print("Records after date filtering:", len(df))
print("Records excluded:", 10194 - len(df))


# Extract additional information from the order date.
df["Order_Year"] = df["Order Date"].dt.year
df["Order_Month"] = df["Order Date"].dt.month
df["Order_Day"] = df["Order Date"].dt.day
df["Order_DayOfWeek"] = df["Order Date"].dt.dayofweek

# Sort the data chronologically before splitting it.
df = df.sort_values("Order Date").reset_index(drop=True)


# Define the numerical and categorical input features.
numeric_features = [
    "Quantity",
    "Discount",
    "Order_Year",
    "Order_Month",
    "Order_Day",
    "Order_DayOfWeek",
]

categorical_features = [
    "Category",
    "Sub-Category",
    "Region",
    "Ship Mode",
    "Segment",
]

feature_columns = numeric_features + categorical_features
X = df[feature_columns]
y = df["Sales"]


# Split the data in chronological order:
# 70% training, 15% validation, and 15% testing.
train_end = int(len(df) * 0.70)
validation_end = int(len(df) * 0.85)

X_train = X.iloc[:train_end]
X_validation = X.iloc[train_end:validation_end]
X_test = X.iloc[validation_end:]

y_train = y.iloc[:train_end]
y_validation = y.iloc[train_end:validation_end]
y_test = y.iloc[validation_end:]

print("Training records:", len(X_train))
print("Validation records:", len(X_validation))
print("Testing records:", len(X_test))


# Set up preprocessing for numerical and categorical features.
numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ]
)


# Test different tree depths and select the best one
# based on the validation mean absolute error.
depth_options = [4, 6, 8, 10, 12]
best_validation_mae = float("inf")
best_depth = None

for depth in depth_options:
    tree_model = DecisionTreeRegressor(
        max_depth=depth,
        min_samples_leaf=5,
        random_state=42,
    )

    tree_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", tree_model),
        ]
    )

    tree_pipeline.fit(X_train, y_train)
    validation_predictions = tree_pipeline.predict(X_validation)

    validation_mae = mean_absolute_error(
        y_validation,
        validation_predictions,
    )

    print(
        f"Tree depth: {depth} | "
        f"Validation MAE: {validation_mae:.2f}"
    )

    if validation_mae < best_validation_mae:
        best_validation_mae = validation_mae
        best_depth = depth

print("Selected tree depth:", best_depth)


# Define the models for the final comparison.
models = [
    ("Linear Regression", LinearRegression()),
    (
        "Decision Tree (selected depth)",
        DecisionTreeRegressor(
            max_depth=best_depth,
            min_samples_leaf=5,
            random_state=42,
        ),
    ),
    (
        "Decision Tree (depth 8)",
        DecisionTreeRegressor(
            max_depth=8,
            min_samples_leaf=5,
            random_state=42,
        ),
    ),
]

# Combine the training and validation data for final model fitting.
X_final_train = X.iloc[:validation_end]
y_final_train = y.iloc[:validation_end]

print("\nTest set results")

for model_name, model in models:
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    model_pipeline.fit(X_final_train, y_final_train)
    predictions = model_pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r_squared = r2_score(y_test, predictions)

    print(f"\n{model_name}")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²:   {r_squared:.3f}")
