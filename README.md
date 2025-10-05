# 🚗 Used Car Price Prediction

This project builds a **machine learning regression pipeline** to predict the price of used cars based on multiple features like brand, year, fuel type, transmission, and mileage.

It demonstrates end-to-end machine learning — from **data preprocessing and feature engineering** to **model selection, hyperparameter tuning, and evaluation** — using `Scikit-learn`, `PyTorch`, `XGBoost`, and `Pandas`.

---

## 🎯 Project Objective

Predict the market price of a used car given its specifications.  
The goal is to develop a robust model that generalizes well on unseen data and minimizes prediction error.

---

## 🧩 Key Highlights

- Developed a **regression pipeline** achieving an **R² score of 0.93** on the test set with a tuned **XGBoost** model.  
- Built a comprehensive **data preprocessing pipeline** that includes:
  - Log transformation of skewed features
  - Advanced handling of high-cardinality categorical variables
  - Lasso-based feature selection to remove redundant features and reduce model complexity
- Implemented and compared multiple models:
  - **Linear Regression**
  - **PyTorch Neural Network**
  - **XGBoost Regressor**
- Used **GridSearchCV** for hyperparameter optimization across all models.

---

## ⚙️ Tech Stack

- **Language:** Python  
- **Libraries:**  
  - `Scikit-learn` – ML models, preprocessing, and evaluation  
  - `PyTorch` – Neural Network regression  
  - `XGBoost` – High-performance gradient boosting model  
  - `Pandas`, `NumPy` – Data wrangling and transformation  

---

## 🧠 Workflow Overview

1. **Data Loading and Cleaning**
   - Imported dataset `used_car_data.csv`
   - Removed duplicates, handled missing values, and standardized formats (e.g., mileage, engine capacity)

2. **Exploratory Data Analysis (EDA)**
   - Distribution plots for price, mileage, year
   - Correlation heatmap to identify relationships between numeric variables
   - Category frequency visualization for high-cardinality features like “Car Brand”

3. **Feature Engineering**
   - Log transformation for skewed numeric columns (like `price`, `mileage`)
   - Encoding categorical features using **target encoding** and **frequency encoding**
   - Feature scaling with `StandardScaler`
   - Lasso-based feature selection to retain most predictive attributes

4. **Modeling and Evaluation**
   - Trained and evaluated:
     - Linear Regression
     - PyTorch-based Neural Network
     - XGBoost Regressor
   - Tuned hyperparameters using **GridSearchCV**  
   - Evaluated on metrics:
     - **R² Score**
     - **Mean Absolute Error (MAE)**
     - **Root Mean Squared Error (RMSE)**

5. **Best Model: XGBoost**
   - Achieved **R² = 0.93** on the test set  
   - Outperformed both Linear Regression and Neural Network models  
   - Provided robust predictions with minimal overfitting

---

## 📊 Results Summary

| Model | R² Score | MAE | RMSE |
|:------|:--------:|:-----:|:-----:|
| Linear Regression | 0.85 | 0.82 | 1.25 |
| PyTorch Neural Network | 0.89 | 0.73 | 1.08 |
| **XGBoost (Tuned)** | **0.93** | **0.61** | **0.92** |

✅ **Best Performing Model:** Tuned XGBoost Regressor

---

## 🧮 Neural Network Architecture (PyTorch)

```python
# Example Structure
Input Layer  →  Hidden Layer (64 units, ReLU)  
Hidden Layer (32 units, ReLU)  →  Output Layer (1 unit, Linear)

