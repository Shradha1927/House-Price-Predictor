# predict.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------
# 1. Load Dataset
# -----------------------------
df = pd.read_csv("house_data.csv")

print("Dataset shape:", df.shape)
print("Columns:", df.columns[:15])  # show first 15 columns

# -----------------------------
# 2. Select Features & Target
# -----------------------------
# Target column
y = df["SalePrice"]

# Use some strong predictors from dataset
features = ["OverallQual", "GrLivArea", "GarageCars", "GarageArea",
            "TotalBsmtSF", "FullBath", "YearBuilt"]

X = df[features]

# -----------------------------
# 3. Handle Missing Values
# -----------------------------
X = X.fillna(0)

# -----------------------------
# 4. Split Data
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

# -----------------------------
# 5. Train Model
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------
# 6. Evaluate Model
# -----------------------------
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("RMSE:", rmse)
print("R² Score:", r2)

# -----------------------------
# 7. Make Prediction Example
# -----------------------------
sample = pd.DataFrame([{
    "OverallQual": 7,
    "GrLivArea": 2000,
    "GarageCars": 2,
    "GarageArea": 500,
    "TotalBsmtSF": 800,
    "FullBath": 2,
    "YearBuilt": 2005
}])

pred_price = model.predict(sample)[0]
print(f"\nPredicted House Price for sample: ${pred_price:,.2f}")
