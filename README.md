# 🏠 House Price Predictor

A simple yet accurate machine learning project that predicts house prices based on various housing features — such as location, income, population, and proximity to the ocean.

This project uses the California Housing dataset, trains a regression model, and allows users to input their own features to get a predicted price.

---

## 📦 Tech Stack
- Language: Python
- Libraries: NumPy, Pandas, Scikit-learn, Joblib
- Model Type: Regression (Random Forest / MLP optional)

---

## ⚙️ Setup Instructions

### 🪄 Quick Start (Recommended)
If you’re on Windows, simply double-click the file:
setup.bat
It will:
1. Create a virtual environment  
2. Install all dependencies  
3. Run the predictor automatically  

✅ Once setup finishes, you’ll be able to enter your own house data and see the predicted price right away.

---

### 🧰 Manual Setup (Optional)

Clone this repository

git clone https://github.com/RedCodium/house-price-predictor.git

cd house-price-predictor

Create a virtual environment

python -m venv venv
venv\Scripts\activate

Install dependencies

pip install -r requirements.txt

Run the predictor

python predict_price.py


---

## 🧠 How It Works
1. The dataset (housing.csv) is preprocessed — missing values are filled, and features are normalized.
2. A machine learning model is trained to predict `median_house_value`.
3. The trained model is saved as `model.pkl` using joblib.
4. You can run `predict_price.py` to input your own values and get instant predictions.

---
