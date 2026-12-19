
# Project: Sales Prediction using Python

# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 2. Create Output Folders
os.makedirs("output", exist_ok=True)
os.makedirs("visualizations", exist_ok=True)

# 3. Load Dataset
df = pd.read_csv("output/cleaned_sales.csv")

print("\n----- DATASET INFORMATION -----")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nColumn Names:", df.columns.tolist())

# 4. Select Features and Target
features = [
    "Ship Mode",
    "Segment",
    "Region",
    "Category",
    "Sub-Category",
    "City",
    "State",
    "Quantity",
    "Discount"
]

X = df[features]
y = df["Sales"]

print("\n----- FEATURE SELECTION -----")
print("Input Features Shape:", X.shape)
print("Target Shape:", y.shape)

# 5. Identify Feature Types
categorical_features = [
    "Ship Mode",
    "Segment",
    "Region",
    "Category",
    "Sub-Category",
    "City",
    "State"
]

numerical_features = [
    "Quantity",
    "Discount"
]

# 6. Data Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical",
         OneHotEncoder(handle_unknown="ignore"),
         categorical_features),
        ("numerical", "passthrough", numerical_features)
    ]
)

print("\n----- DATA PREPROCESSING COMPLETED -----")

# 7. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\n----- TRAIN TEST SPLIT -----")
print("Training Records:", X_train.shape[0])
print("Testing Records:", X_test.shape[0])

# 8. Linear Regression Model
linear_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

linear_model.fit(X_train, y_train)
linear_predictions = linear_model.predict(X_test)

print("\n----- LINEAR REGRESSION MODEL -----")
print("Training completed successfully!")

# 9. Random Forest Model
random_forest_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

random_forest_model.fit(X_train, y_train)
rf_predictions = random_forest_model.predict(X_test)

print("\n----- RANDOM FOREST REGRESSION MODEL -----")
print("Training completed successfully!")

# 10. Model Evaluation
linear_mae = mean_absolute_error(y_test, linear_predictions)
linear_rmse = np.sqrt(mean_squared_error(y_test, linear_predictions))
linear_r2 = r2_score(y_test, linear_predictions)

rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_predictions))
rf_r2 = r2_score(y_test, rf_predictions)

# 11. Model Comparison
results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MAE": [linear_mae, rf_mae],
    "RMSE": [linear_rmse, rf_rmse],
    "R2 Score": [linear_r2, rf_r2]
})

print("\n----- MODEL PERFORMANCE COMPARISON -----")
print(results.to_string(index=False))

results.to_csv("output/model_performance.csv", index=False)

# 12. Actual vs Predicted Visualization
plt.figure(figsize=(8, 6))

plt.scatter(y_test, linear_predictions, alpha=0.5)

min_value = min(y_test.min(), linear_predictions.min())
max_value = max(y_test.max(), linear_predictions.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--",
    color="red"
)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales - Linear Regression")
plt.tight_layout()

plt.savefig("visualizations/actual_vs_predicted_sales.png")
plt.close()

# 13. Model Comparison Visualization
plt.figure(figsize=(8, 5))

sns.barplot(data=results, x="Model", y="MAE")

plt.title("Model Comparison - MAE")
plt.ylabel("Mean Absolute Error")
plt.tight_layout()

plt.savefig("visualizations/model_comparison.png")
plt.close()

# 14. Save Actual and Predicted Values
prediction_results = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Linear Regression Predictions": linear_predictions,
    "Random Forest Predictions": rf_predictions
})

prediction_results.to_csv(
    "output/sales_predictions.csv",
    index=False
)

# 15. Final Summary
print("\n----- PROJECT EXECUTION COMPLETED -----")
print("Model performance report saved successfully!")
print("Sales predictions saved successfully!")
print("Visualizations saved successfully!")
print("\nGenerated Files:")
print("1. output/model_performance.csv")
print("2. output/sales_predictions.csv")
print("3. visualizations/actual_vs_predicted_sales.png")
print("4. visualizations/model_comparison.png")
