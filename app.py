"""
Car Price Prediction — Flask Backend
Run: python app.py
Open: http://localhost:5000
"""

from flask import Flask, request, jsonify, send_from_directory
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os, warnings
warnings.filterwarnings('ignore')

app = Flask(__name__, static_folder='static')

# ── Global models & columns ──
models = {}
feature_columns = []
model_metrics = {}

def train_models():
    global models, feature_columns, model_metrics

    df = pd.read_csv('car data.csv')
    df.drop(columns=['Car_Name'], inplace=True)
    df['Car_Age'] = 2024 - df['Year']
    df.drop(columns=['Year'], inplace=True)
    df = pd.get_dummies(df, columns=['Fuel_Type','Seller_Type','Transmission'], drop_first=True)

    X = df.drop(columns=['Selling_Price'])
    y = df['Selling_Price']
    feature_columns = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model_defs = {
        'Linear Regression'       : LinearRegression(),
        'Decision Tree'           : DecisionTreeRegressor(random_state=42),
        'Random Forest'           : RandomForestRegressor(n_estimators=100, random_state=42),
    }

    for name, m in model_defs.items():
        m.fit(X_train, y_train)
        preds = m.predict(X_test)
        models[name] = m
        model_metrics[name] = {
            'mae' : round(mean_absolute_error(y_test, preds), 4),
            'rmse': round(np.sqrt(mean_squared_error(y_test, preds)), 4),
            'r2'  : round(r2_score(y_test, preds), 4)
        }

    print("✔ Models trained successfully")
    for n, v in model_metrics.items():
        print(f"  {n:<28} R²={v['r2']}")

train_models()

# ── Routes ──
@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json

    present_price = float(data.get('present_price', 9.85))
    kms_driven    = float(data.get('kms_driven', 30000))
    year          = int(data.get('year', 2017))
    owner         = int(data.get('owner', 0))
    fuel_type     = data.get('fuel_type', 'Petrol')
    seller_type   = data.get('seller_type', 'Dealer')
    transmission  = data.get('transmission', 'Manual')
    car_age       = 2024 - year

    row = {col: 0 for col in feature_columns}
    row['Present_Price'] = present_price
    row['Kms_Driven']    = kms_driven
    row['Owner']         = owner
    row['Car_Age']       = car_age

    if fuel_type == 'Diesel'  and 'Fuel_Type_Diesel' in row:  row['Fuel_Type_Diesel']  = 1
    if fuel_type == 'Petrol'  and 'Fuel_Type_Petrol' in row:  row['Fuel_Type_Petrol']  = 1
    if seller_type == 'Individual' and 'Seller_Type_Individual' in row: row['Seller_Type_Individual'] = 1
    if transmission == 'Manual' and 'Transmission_Manual' in row: row['Transmission_Manual'] = 1

    sample = pd.DataFrame([row])[feature_columns]

    results = {}
    for name, m in models.items():
        pred = float(m.predict(sample)[0])
        results[name] = round(max(0.1, pred), 2)

    return jsonify({'predictions': results, 'metrics': model_metrics})

@app.route('/api/metrics')
def get_metrics():
    return jsonify(model_metrics)

if __name__ == '__main__':
    print("\n" + "="*50)
    print("  Car Price Prediction Server")
    print("  Open http://localhost:5000")
    print("="*50 + "\n")
    app.run(debug=True, port=5000)