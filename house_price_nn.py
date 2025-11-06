import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
from tqdm import tqdm
import joblib
import time

# 🏡 Load data
df = pd.read_csv("housing.csv")

# Split into features and target
X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

# Identify numeric & categorical columns
num_cols = X.select_dtypes(include=["float64", "int64"]).columns
cat_cols = ["ocean_proximity"]

# ⚙️ Preprocessing pipelines
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, num_cols),
    ("cat", categorical_transformer, cat_cols)
])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 🧠 Define neural network (deeper, slower)
regressor = MLPRegressor(
    hidden_layer_sizes=(256, 128, 64, 32),
    activation="relu",
    solver="adam",
    learning_rate_init=0.0005,
    max_iter=1,            # we’ll fit manually in epochs
    warm_start=True,       # keep weights between fits
    random_state=42
)

# Combine preprocessing + model
model = Pipeline([
    ("preprocess", preprocessor),
    ("regressor", regressor)
])

# 🕒 Manual epoch training loop
EPOCHS = 300
losses = []

print("🚀 Starting long training...\n")

start_time = time.time()
for epoch in tqdm(range(EPOCHS)):
    model.fit(X_train, y_train)
    # Record training loss
    losses.append(model.named_steps['regressor'].loss_)

end_time = time.time()
print(f"\n✅ Training finished in {end_time - start_time:.2f} seconds ({(end_time - start_time)/60:.1f} minutes)")

# 📈 Plot loss over epochs
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Training Progress")
plt.grid(True)
plt.show()

# 🔍 Evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nMean Squared Error: {mse:.2f}")
print(f"R² Score: {r2:.3f}")

# 💾 Save model
joblib.dump(model, "house_price_model_long.pkl")
print("Model saved as house_price_model_long.pkl")
