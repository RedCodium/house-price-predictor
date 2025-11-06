import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("housing.csv")

# 1️⃣ Quick overview
print("\n--- First 5 rows ---")
print(df.head())

print("\n--- Info ---")
print(df.info())

print("\n--- Basic stats ---")
print(df.describe())

# 2️⃣ Check for missing values
print("\n--- Missing values ---")
print(df.isnull().sum())

# 3️⃣ Correlation heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

# 4️⃣ Pairplot (optional, slow)
# sns.pairplot(df)
# plt.show()
