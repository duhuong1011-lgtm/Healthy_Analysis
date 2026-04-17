"""
Module xây dựng mô hình phân loại thể chất (A/B/C/D).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

from src.config import (
    FEATURE_COLS, TARGET_CLASSIFICATION, FIGURES_DIR,
    RANDOM_STATE, TEST_SIZE, N_ESTIMATORS, MAX_DEPTH
)


def prepare_data(df):
    """Tách X, y và chia train/test."""
    X = df[FEATURE_COLS]
    y = df[TARGET_CLASSIFICATION]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f'[OK] Train: {X_train.shape[0]} mẫu | Test: {X_test.shape[0]} mẫu')
    print(f'     Số đặc trưng: {X_train.shape[1]}')
    
    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled


def train_models(X_train, X_test, y_train, y_test,
                 X_train_scaled, X_test_scaled):
    """Huấn luyện và đánh giá 3 mô hình."""
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(
            n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH,
            random_state=RANDOM_STATE, n_jobs=-1
        )
    }
    
    results = {}
    print('\n=== HUẤN LUYỆN VÀ ĐÁNH GIÁ ===')
    
    for name, model in models.items():
        # Logistic Regression dùng dữ liệu đã chuẩn hóa
        if name == 'Logistic Regression':
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        
        results[name] = {
            'model': model,
            'y_pred': y_pred,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1': f1_score(y_test, y_pred, average='weighted'),
        }
        r = results[name]
        print(f'\n{name}:')
        print(f'  Accuracy:  {r["accuracy"]:.4f}')
        print(f'  Precision: {r["precision"]:.4f}')
        print(f'  Recall:    {r["recall"]:.4f}')
        print(f'  F1-score:  {r["f1"]:.4f}')
    
    return results


def compare_models(results):
    """So sánh hiệu năng các mô hình bằng biểu đồ."""
    compare_df = pd.DataFrame({
        name: [r['accuracy'], r['precision'], r['recall'], r['f1']]
        for name, r in results.items()
    }, index=['Accuracy', 'Precision', 'Recall', 'F1-score']).T.round(4)
    
    print('\n=== BẢNG SO SÁNH ===')
    print(compare_df)
    
    fig, ax = plt.subplots(figsize=(11, 5))
    compare_df.plot(kind='bar', ax=ax, colormap='Set2', edgecolor='white', width=0.75)
    ax.set_title('So sánh hiệu năng các mô hình phân loại',
                 fontweight='bold', fontsize=13)
    ax.set_ylabel('Giá trị')
    ax.set_ylim(0, 1.0)
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.tick_params(axis='x', rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', padding=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'fig_07_model_comparison.png'),
                dpi=100, bbox_inches='tight')
    plt.show()
    
    return compare_df


def plot_confusion_matrix(results, y_test):
    """Confusion matrix cho mô hình tốt nhất."""
    best_name = max(results, key=lambda n: results[n]['f1'])
    best = results[best_name]
    print(f'\n[OK] Mô hình tốt nhất: {best_name} (F1 = {best["f1"]:.4f})')
    
    cm = confusion_matrix(y_test, best['y_pred'], labels=['A', 'B', 'C', 'D'])
    
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['A', 'B', 'C', 'D'],
                yticklabels=['A', 'B', 'C', 'D'])
    plt.title(f'Confusion Matrix — {best_name}',
              fontweight='bold', fontsize=13)
    plt.xlabel('Dự đoán')
    plt.ylabel('Thực tế')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'fig_08_confusion_matrix.png'),
                dpi=100, bbox_inches='tight')
    plt.show()
    
    print('\n=== CLASSIFICATION REPORT ===')
    print(classification_report(y_test, best['y_pred']))
    
    return best_name


def plot_feature_importance(results):
    """Tầm quan trọng đặc trưng (Random Forest)."""
    rf_model = results['Random Forest']['model']
    importances = pd.DataFrame({
        'Đặc trưng': FEATURE_COLS,
        'Tầm quan trọng': rf_model.feature_importances_
    }).sort_values('Tầm quan trọng', ascending=True)
    
    plt.figure(figsize=(10, 6))
    plt.barh(importances['Đặc trưng'], importances['Tầm quan trọng'],
             color='steelblue', edgecolor='white')
    plt.xlabel('Tầm quan trọng')
    plt.title('Tầm quan trọng các đặc trưng trong dự đoán Class',
              fontweight='bold', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'fig_09_feature_importance.png'),
                dpi=100, bbox_inches='tight')
    plt.show()
    
    print('\n=== TOP 5 ĐẶC TRƯNG QUAN TRỌNG NHẤT ===')
    top5 = importances.sort_values('Tầm quan trọng', ascending=False).head(5)
    print(top5.to_string(index=False))


def run_classification(df):
    """Pipeline phân loại đầy đủ."""
    print('\n' + '='*60)
    print('PHÂN LOẠI THỂ CHẤT (CLASSIFICATION)')
    print('='*60)
    
    X_train, X_test, y_train, y_test, X_train_s, X_test_s = prepare_data(df)
    results = train_models(X_train, X_test, y_train, y_test, X_train_s, X_test_s)
    compare_models(results)
    plot_confusion_matrix(results, y_test)
    plot_feature_importance(results)
    
    return results


if __name__ == '__main__':
    from data_loader import load_data
    from data_cleaning import clean_data
    from feature_engineering import create_features
    df = load_data()
    df = clean_data(df)
    df = create_features(df)
    run_classification(df)