import pandas as pd
import joblib

# Load model
model = joblib.load("house_price_model_long.pkl")

# Define all features used during training (including categorical ones)
features = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
    "ocean_proximity"  # categorical
]

# Input collection
print("Enter the following details to predict house price:")
data = []
for f in features:
    if f == "ocean_proximity":
        val = input(f"{f} (options: NEAR BAY, INLAND, NEAR OCEAN, <1H OCEAN, ISLAND): ")
    else:
        val = float(input(f"{f}: "))
    data.append(val)

# Convert to DataFrame
X_new = pd.DataFrame([data], columns=features)

# Predict
pred = model.predict(X_new)[0]
print(f"\n💰 Estimated Median House Value: ${pred:,.2f}")
