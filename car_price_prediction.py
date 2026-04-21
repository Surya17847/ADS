"""
Car Price Prediction and Market Value Analytics
Dataset: https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────────
# Download from: https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho
# Save as 'car data.csv' in the same folder as this script

df = pd.read_csv('car data.csv')
print("=" * 55)
print("         CAR PRICE PREDICTION — ADS PROJECT")
print("=" * 55)
print(f"\nDataset Shape  : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"\nColumn Names   : {list(df.columns)}")
print(f"\nMissing Values :\n{df.isnull().sum()}")

# ─────────────────────────────────────────────
# 2. DATA PREPROCESSING
# ─────────────────────────────────────────────
df.drop(columns=['Car_Name'], inplace=True)

# Feature Engineering: Car Age
CURRENT_YEAR = 2024
df['Car_Age'] = CURRENT_YEAR - df['Year']
df.drop(columns=['Year'], inplace=True)

# Encode categorical columns
df = pd.get_dummies(df, columns=['Fuel_Type', 'Seller_Type', 'Transmission'], drop_first=True)

print("\n✔ Preprocessing Done")
print(f"Features after encoding: {list(df.columns)}")
print(f"\nSummary Statistics:\n{df.describe().round(2)}")

# ─────────────────────────────────────────────
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────
sns.set_style("whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Exploratory Data Analysis — Car Price Dataset", fontsize=15, fontweight='bold')

# Plot 1: Distribution of Selling Price
axes[0].set_title("Distribution of Selling Price")
sns.histplot(df['Selling_Price'], bins=30, kde=True, color='steelblue', ax=axes[0])
axes[0].set_xlabel("Selling Price (Lakhs)")
axes[0].set_ylabel("Frequency")

# Plot 2: Correlation Heatmap
axes[1].set_title("Correlation Heatmap")
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.5, ax=axes[1], mask=mask, cbar=True)

# Plot 3: Price vs Car Age
axes[2].set_title("Selling Price vs Car Age")
axes[2].scatter(df['Car_Age'], df['Selling_Price'], alpha=0.5, color='coral', edgecolors='k', linewidth=0.3)
axes[2].set_xlabel("Car Age (Years)")
axes[2].set_ylabel("Selling Price (Lakhs)")

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✔ EDA Plots Saved as 'eda_plots.png'")

# ─────────────────────────────────────────────
# 4. MODEL BUILDING
# ─────────────────────────────────────────────
X = df.drop(columns=['Selling_Price'])
y = df['Selling_Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\n✔ Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

models = {
    "Linear Regression"      : LinearRegression(),
    "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    results[name] = {
        "MAE" : round(mean_absolute_error(y_test, preds), 4),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, preds)), 4),
        "R2"  : round(r2_score(y_test, preds), 4)
    }

# ─────────────────────────────────────────────
# 5. MODEL EVALUATION
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("            MODEL EVALUATION RESULTS")
print("=" * 55)
print(f"{'Model':<28} {'MAE':>6} {'RMSE':>7} {'R² Score':>9}")
print("-" * 55)
for name, metrics in results.items():
    print(f"{name:<28} {metrics['MAE']:>6.4f} {metrics['RMSE']:>7.4f} {metrics['R2']:>9.4f}")

best_model_name = max(results, key=lambda k: results[k]['R2'])
print(f"\n★ Best Model: {best_model_name}  (R² = {results[best_model_name]['R2']})")

# ─────────────────────────────────────────────
# 6. FEATURE IMPORTANCE (Random Forest)
# ─────────────────────────────────────────────
rf_model = models["Random Forest Regressor"]
feat_imp = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(10, 5))
feat_imp.plot(kind='bar', color='steelblue', edgecolor='black')
plt.title("Feature Importance — Random Forest", fontsize=13, fontweight='bold')
plt.ylabel("Importance Score")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✔ Feature Importance Plot Saved as 'feature_importance.png'")

# ─────────────────────────────────────────────
# 7. SAMPLE PREDICTION
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("              SAMPLE CAR PREDICTION")
print("=" * 55)

# Sample: 2017 Petrol Dealer Automatic car, 30000 kms, Present price 9.85L, 0 owners
sample = pd.DataFrame([{
    'Present_Price'            : 9.85,
    'Kms_Driven'               : 30000,
    'Owner'                    : 0,
    'Car_Age'                  : 7,
    'Fuel_Type_Diesel'         : 0,
    'Fuel_Type_Petrol'         : 1,
    'Seller_Type_Individual'   : 0,
    'Transmission_Manual'      : 0,
}])

# Align columns with training data
sample = sample.reindex(columns=X.columns, fill_value=0)

for model_name, model in models.items():
    pred = model.predict(sample)[0]
    print(f"  {model_name:<28}: ₹ {pred:.2f} Lakhs")

print("\n✔ Prediction Complete!")
print("=" * 55)