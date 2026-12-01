import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("insurance.csv")
print("Initial Shape:", df.shape)
print("Missing Values:\n", df.isnull().sum())

df = df.drop_duplicates().reset_index(drop=True)
print("Shape after removing duplicates:", df.shape)

os.makedirs("plots", exist_ok=True)
sns.set_theme(style="whitegrid")

plt.figure(figsize=(8, 5))
sns.histplot(df["charges"], kde=True, bins=30, color="#2b5c8f")
plt.title("Distribution of Medical Insurance Charges")
plt.xlabel("Charges ($)")
plt.tight_layout()
plt.savefig("plots/1_charges_distribution.png", dpi=300)
plt.close()

plt.figure(figsize=(7, 5))
sns.boxplot(x="smoker", y="charges", data=df, palette="Set2")
plt.title("Medical Charges by Smoking Status")
plt.tight_layout()
plt.savefig("plots/2_smoker_vs_charges.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
sns.scatterplot(x="age", y="charges", hue="smoker", data=df, alpha=0.75)
plt.title("Age vs. Medical Charges (Smoker vs. Non-Smoker)")
plt.tight_layout()
plt.savefig("plots/3_age_vs_charges.png", dpi=300)
plt.close()

plt.figure(figsize=(7, 5))
corr = df[["age", "bmi", "children", "charges"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap of Numerical Features")
plt.tight_layout()
plt.savefig("plots/4_correlation_heatmap.png", dpi=300)
plt.close()

X = df.drop("charges", axis=1)
y = df["charges"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

numeric_features = ["age", "bmi", "children"]
categorical_features = ["sex", "smoker", "region"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(drop="first"), categorical_features),
    ]
)

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42),
}

best_model = None
best_r2 = -np.inf

print("\n--- Model Evaluation Results ---")
for name, regressor in models.items():
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", regressor)])
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, preds)

    print(f"\n{name}:")
    print(f"  MAE : ${mae:,.2f}")
    print(f"  MSE : {mse:,.2f}")
    print(f"  RMSE: ${rmse:,.2f}")
    print(f"  R2  : {r2:.4f}")

    if r2 > best_r2:
        best_r2 = r2
        best_model = pipeline
        best_name = name

joblib.dump(best_model, "insurance_model.pkl")
print(f"\nSaved best model ({best_name} with R2 = {best_r2:.4f}) to insurance_model.pkl")
