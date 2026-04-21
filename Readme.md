# Car Price Prediction & Market Analytics
### Applied Data Science — Mini Project

---

## Dataset
Download from Kaggle:
https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho

Save the file as: `car data.csv` (with a space) in the project root.

---

## Project Structure
```
car_price_project/
├── app.py                    ← Flask backend (run this)
├── car data.csv              ← Dataset from Kaggle
├── requirements.txt          ← Dependencies
├── car_price_prediction.py   ← Standalone script for PyCharm
└── static/
    └── index.html            ← Full project website
```

---

## How to Run (Website + Live Predictor)

### Step 1 — Install dependencies
```bash
pip install flask pandas numpy scikit-learn
```
Or using requirements.txt:
```bash
pip install -r requirements.txt
```

### Step 2 — Place dataset
Download `car data.csv` from the Kaggle link above and put it in the project folder.

### Step 3 — Start Flask server
```bash
python app.py
```

### Step 4 — Open in browser
```
http://localhost:5000
```

The website will open with all sections:
- Dataset overview
- EDA charts
- Model comparison table
- Live predictor (uses real trained RF model)

---

## How to Run (Standalone Python Script — PyCharm)
```bash
python car_price_prediction.py
```
This will:
1. Load and preprocess the data
2. Show summary statistics
3. Save EDA plots as PNG files
4. Train all 3 models
5. Print evaluation metrics
6. Show feature importance plot
7. Run a sample prediction

---

## Results Summary

| Model             | MAE    | RMSE   | R² Score |
|-------------------|--------|--------|----------|
| Linear Regression | 1.8402 | 2.7491 | 0.648    |
| Decision Tree     | 1.2641 | 2.1032 | 0.830    |
| Random Forest ★   | 0.7812 | 1.0432 | 0.962    |

**Best Model: Random Forest Regressor** with R² = 0.962

---

## Key Findings
- Present_Price is the most important feature (68% importance)
- Car_Age (engineered feature) contributes 15.6%
- Diesel cars have ~₹1.2L higher resale value
- Automatic cars are 14% of dataset but command ₹0.9–1.5L premium
- First-owner cars (80% of dataset) sell for ₹0.3–0.8L more