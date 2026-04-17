"""
Module trực quan hóa dữ liệu.
Tất cả biểu đồ được lưu vào thư mục figures/
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.config import FIGURES_DIR

# Cấu hình biểu đồ
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11


def save_fig(filename):
    """Lưu biểu đồ vào thư mục figures."""
    path = os.path.join(FIGURES_DIR, filename)
    plt.savefig(path, dpi=100, bbox_inches='tight')
    print(f'[OK] Đã lưu: {path}')


def plot_distributions(df):
    """Biểu đồ 1: Histogram phân bố các biến chính."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    features = ['age', 'BMI', 'body fat_%', 'gripForce', 'sit-ups counts', 'broad jump_cm']
    titles = ['Tuổi', 'BMI', '% Mỡ cơ thể', 'Lực nắm tay (kg)',
              'Số lần Sit-ups', 'Bật xa (cm)']
    
    for ax, col, title in zip(axes.flat, features, titles):
        ax.hist(df[col], bins=30, color='steelblue', edgecolor='white', alpha=0.85)
        ax.axvline(df[col].mean(), color='red', linestyle='--', linewidth=2,
                   label=f'TB: {df[col].mean():.1f}')
        ax.set_title(f'Phân bố: {title}', fontweight='bold')
        ax.set_xlabel(title)
        ax.set_ylabel('Tần suất')
        ax.legend()
    
    plt.suptitle('Phân bố các chỉ số sức khỏe và thể chất',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig_01_distributions.png')
    plt.show()


def plot_gender_comparison(df):
    """Biểu đồ 2: So sánh nam-nữ."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    metrics = [('gripForce', 'Lực nắm tay (kg)'),
               ('sit-ups counts', 'Số lần Sit-ups'),
               ('broad jump_cm', 'Bật xa (cm)')]
    
    for ax, (col, title) in zip(axes, metrics):
        sns.boxplot(data=df, x='gender', y=col, ax=ax, palette=['#FF6B9D', '#4A90E2'])
        ax.set_title(f'{title} theo giới tính', fontweight='bold')
        ax.set_xlabel('Giới tính')
        ax.set_ylabel(title)
    
    plt.suptitle('So sánh khả năng thể chất giữa Nam và Nữ',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig_02_gender_comparison.png')
    plt.show()


def plot_age_trend(df):
    """Biểu đồ 3: Xu hướng theo nhóm tuổi."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    age_trend = df.groupby('age_group').agg({
        'gripForce': 'mean', 'sit-ups counts': 'mean',
        'broad jump_cm': 'mean', 'body fat_%': 'mean'
    })
    
    items = [('gripForce', 'Lực nắm tay trung bình (kg)', 'steelblue'),
             ('sit-ups counts', 'Số lần Sit-ups trung bình', 'seagreen'),
             ('broad jump_cm', 'Bật xa trung bình (cm)', 'coral'),
             ('body fat_%', '% Mỡ cơ thể trung bình', 'crimson')]
    
    for ax, (col, title, color) in zip(axes.flat, items):
        age_trend[col].plot(kind='bar', ax=ax, color=color, edgecolor='white')
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Nhóm tuổi')
        ax.set_ylabel(title)
        ax.tick_params(axis='x', rotation=0)
        for i, v in enumerate(age_trend[col]):
            ax.text(i, v, f'{v:.1f}', ha='center', va='bottom', fontsize=9)
    
    plt.suptitle('Xu hướng chỉ số thể chất theo nhóm tuổi',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    save_fig('fig_03_age_trend.png')
    plt.show()


def plot_correlation(df):
    """Biểu đồ 4: Heatmap ma trận tương quan."""
    numeric_features = ['age', 'height_cm', 'weight_kg', 'BMI', 'body fat_%',
                        'diastolic', 'systolic', 'gripForce',
                        'sit and bend forward_cm', 'sit-ups counts', 'broad jump_cm']
    
    plt.figure(figsize=(12, 9))
    corr = df[numeric_features].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                square=True, linewidths=0.5, cbar_kws={'shrink': 0.8},
                mask=mask, vmin=-1, vmax=1)
    plt.title('Ma trận tương quan giữa các chỉ số',
              fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    save_fig('fig_04_correlation.png')
    plt.show()


def plot_class_distribution(df):
    """Biểu đồ 5: Phân loại class theo tuổi và BMI."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    class_age = pd.crosstab(df['age_group'], df['class'], normalize='index') * 100
    class_age.plot(kind='bar', stacked=True, ax=axes[0],
                   colormap='RdYlGn_r', edgecolor='white')
    axes[0].set_title('Phân loại thể chất theo nhóm tuổi', fontweight='bold')
    axes[0].set_ylabel('Tỷ lệ (%)')
    axes[0].set_xlabel('Nhóm tuổi')
    axes[0].legend(title='Class', bbox_to_anchor=(1.02, 1), loc='upper left')
    axes[0].tick_params(axis='x', rotation=0)
    
    class_bmi = pd.crosstab(df['BMI_group'], df['class'], normalize='index') * 100
    class_bmi = class_bmi.reindex(['Thiếu cân', 'Bình thường', 'Thừa cân', 'Béo phì'])
    class_bmi.plot(kind='bar', stacked=True, ax=axes[1],
                   colormap='RdYlGn_r', edgecolor='white')
    axes[1].set_title('Phân loại thể chất theo BMI', fontweight='bold')
    axes[1].set_ylabel('Tỷ lệ (%)')
    axes[1].set_xlabel('Nhóm BMI')
    axes[1].legend(title='Class', bbox_to_anchor=(1.02, 1), loc='upper left')
    axes[1].tick_params(axis='x', rotation=15)
    
    plt.suptitle('Phân loại thể chất theo các yếu tố nhân trắc',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig_05_class_distribution.png')
    plt.show()


def plot_scatter(df):
    """Biểu đồ 6: Scatter plot theo class."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {'A': '#2ECC71', 'B': '#3498DB', 'C': '#F39C12', 'D': '#E74C3C'}
    
    for cls in ['A', 'B', 'C', 'D']:
        data = df[df['class'] == cls]
        axes[0].scatter(data['gripForce'], data['sit-ups counts'],
                       alpha=0.35, s=15, label=f'Class {cls}', color=colors[cls])
    axes[0].set_xlabel('Lực nắm tay (kg)')
    axes[0].set_ylabel('Số lần sit-ups')
    axes[0].set_title('Lực nắm tay vs Sit-ups (theo Class)', fontweight='bold')
    axes[0].legend()
    
    for cls in ['A', 'B', 'C', 'D']:
        data = df[df['class'] == cls]
        axes[1].scatter(data['BMI'], data['body fat_%'],
                       alpha=0.35, s=15, label=f'Class {cls}', color=colors[cls])
    axes[1].set_xlabel('BMI')
    axes[1].set_ylabel('% Mỡ cơ thể')
    axes[1].set_title('BMI vs % Mỡ cơ thể (theo Class)', fontweight='bold')
    axes[1].legend()
    
    plt.tight_layout()
    save_fig('fig_06_scatter.png')
    plt.show()


def run_all_plots(df):
    """Chạy tất cả các biểu đồ."""
    print('\n=== TRỰC QUAN HÓA DỮ LIỆU ===')
    plot_distributions(df)
    plot_gender_comparison(df)
    plot_age_trend(df)
    plot_correlation(df)
    plot_class_distribution(df)
    plot_scatter(df)
    print('\n[OK] Đã tạo xong tất cả biểu đồ EDA!')


if __name__ == '__main__':
    from data_loader import load_data
    from data_cleaning import clean_data
    from feature_engineering import create_features
    df = load_data()
    df = clean_data(df)
    df = create_features(df)
    run_all_plots(df)