"""
Module xây dựng mô hình hồi quy dự đoán % mỡ cơ thể.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import (
    REGRESSION_FEATURES, TARGET_REGRESSION, FIGURES_DIR,
    RANDOM_STATE, TEST_SIZE, N_ESTIMATORS, MAX_DEPTH
)


def prepare_regression_data(df):
    """Chuẩn bị dữ liệu cho hồi quy."""
    X = df[REGRESSION_FEATURES]
    y = df[TARGET_REGRESSION]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f'[OK] Train: {X_train.shape[0]} mẫu | Test: {X_test.shape[0]} mẫu')
    return X_train, X_test, y_train, y_test


def train_regression_models(X_train, X_test, y_train, y_test):
    """Huấn luyện và đánh giá mô hình hồi quy."""
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest Regressor': RandomForestRegressor(
            n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH,
            random_state=RANDOM_STATE, n_jobs=-1
        )
    }
    
    results = {}
    print('\n=== ĐÁNH GIÁ MÔ HÌNH HỒI QUY ===')
    
    for name, m in models.items():
        m.fit(X_train, y_train)
        y_pred = m.predict(X_test)
        
        results[name] = {
            'model': m,
            'y_pred': y_pred,
            'MAE': mean_absolute_error(y_test, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
            'R2': r2_score(y_test, y_pred),
        }
        r = results[name]
        print(f'\n{name}:')
        print(f'  MAE:  {r["MAE"]:.3f} %')
        print(f'  RMSE: {r["RMSE"]:.3f} %')
        print(f'  R²:   {r["R2"]:.4f}')
    
    return results


def plot_regression_results(results, y_test):
    """Vẽ biểu đồ thực tế vs dự đoán + residuals."""
    best_name = max(results, key=lambda n: results[n]['R2'])
    best = results[best_name]
    print(f'\n[OK] Mô hình tốt nhất: {best_name} (R² = {best["R2"]:.4f})')
    
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    # Scatter: thực tế vs dự đoán
    axes[0].scatter(y_test, best['y_pred'], alpha=0.3, s=12, color='steelblue')
    lims = [y_test.min(), y_test.max()]
    axes[0].plot(lims, lims, 'r--', linewidth=2, label='Dự đoán hoàn hảo')
    axes[0].set_xlabel('Thực tế (% mỡ cơ thể)')
    axes[0].set_ylabel('Dự đoán (% mỡ cơ thể)')
    axes[0].set_title(f'Thực tế vs Dự đoán — {best_name}', fontweight='bold')
    axes[0].legend()
    
    # Phân bố sai số
    residuals = y_test - best['y_pred']
    axes[1].hist(residuals, bins=40, color='coral', edgecolor='white')
    axes[1].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Sai số (thực tế - dự đoán)')
    axes[1].set_ylabel('Tần suất')
    axes[1].set_title('Phân bố sai số dự đoán', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'fig_10_regression.png'),
                dpi=100, bbox_inches='tight')
    plt.show()


def run_regression(df):
    """Pipeline hồi quy đầy đủ."""
    print('\n' + '='*60)
    print('HỒI QUY — DỰ ĐOÁN % MỠ CƠ THỂ')
    print('='*60)
    
    X_train, X_test, y_train, y_test = prepare_regression_data(df)
    results = train_regression_models(X_train, X_test, y_train, y_test)
    plot_regression_results(results, y_test)
    
    return results


if __name__ == '__main__':
    from data_loader import load_data
    from data_cleaning import clean_data
    from feature_engineering import create_features
    df = load_data()
    df = clean_data(df)
    df = create_features(df)
    run_regression(df)