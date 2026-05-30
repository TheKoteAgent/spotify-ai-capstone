import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

# 1. Завантаження даних [cite: 64]
df = pd.read_csv('../data/processed.csv')
features = ['danceability', 'energy', 'loudness', 'speechiness',
            'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo', 'duration_ms']
X = df[features]
y = df['popularity']

# 2. Train/Test Split (80/20) [cite: 65]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. StandardScaler [cite: 66]
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

def print_metrics(model_name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2 = r2_score(y_true, y_pred)
    print(f"--- {model_name} ---")
    print(f"MAE: {mae:.2f} | RMSE: {rmse:.2f} | R²: {r2:.4f}\n")

# 4. Навчання 4-х моделей [cite: 68, 69, 70, 71]
models = {
    "Ridge Regression": Ridge(),
    "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42),
    "XGBoost Baseline": xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42, n_jobs=-1)
}

print("=== ОЦІНКА БАЗОВИХ МОДЕЛЕЙ ===\n")
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    print_metrics(name, y_test, model.predict(X_test_scaled))

# 5. Крос-валідація для XGBoost [cite: 73]
print("=== КРОС-ВАЛІДАЦІЯ XGBoost (CV=5) ===")
cv_scores = cross_val_score(models["XGBoost Baseline"], X_train_scaled, y_train, cv=5, scoring='r2')
print(f"Середній R²: {cv_scores.mean():.4f}\n")

# 6. Підбір гіперпараметрів для XGBoost [cite: 74]
print("=== ПІДБІР ГІПЕРПАРАМЕТРІВ (RandomizedSearchCV) ===")
param_grid = {
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.2],
    'n_estimators': [100, 200]
}
random_search = RandomizedSearchCV(xgb.XGBRegressor(random_state=42, n_jobs=-1),
                                   param_distributions=param_grid, n_iter=5, cv=3, scoring='r2', random_state=42)
random_search.fit(X_train_scaled, y_train)

best_model = random_search.best_estimator_
print(f"Найкращі параметри: {random_search.best_params_}")
print_metrics("XGBoost (Tuned)", y_test, best_model.predict(X_test_scaled))

# 7. Збереження найкращої моделі [cite: 76]
os.makedirs('../models/supervised', exist_ok=True)
joblib.dump(best_model, '../models/supervised/best_xgb_model.pkl')
joblib.dump(scaler, '../models/supervised/scaler.pkl')
print("Модель та скейлер збережено!\n")

# 8. Важливість фіч [cite: 75]
importances = best_model.feature_importances_
feature_imp_df = pd.DataFrame({'Feature': features, 'Importance': importances}).sort_values(by='Importance', ascending=False)
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_imp_df, palette='viridis', hue='Feature', legend=False)
plt.title("Важливість фіч (XGBoost)", pad=20)
plt.tight_layout()
plt.show()