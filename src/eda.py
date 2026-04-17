"""
Module phân tích khám phá dữ liệu (EDA).
"""
import pandas as pd


def overview(df):
    """Thông tin tổng quan."""
    print('\n=== THÔNG TIN DATASET ===')
    df.info()
    
    print('\n=== THỐNG KÊ MÔ TẢ ===')
    print(df.describe().round(2))


def category_distribution(df):
    """Phân bố biến phân loại."""
    print('\n=== PHÂN BỐ GIỚI TÍNH ===')
    print(df['gender'].value_counts())
    nam_pct = df['gender'].value_counts(normalize=True)['M'] * 100
    nu_pct = df['gender'].value_counts(normalize=True)['F'] * 100
    print(f'Tỷ lệ: Nam {nam_pct:.1f}% - Nữ {nu_pct:.1f}%')
    
    print('\n=== PHÂN BỐ CLASS THỂ CHẤT ===')
    print(df['class'].value_counts().sort_index())


def stats_by_gender(df):
    """Chỉ số trung bình theo giới tính."""
    print('\n=== CHỈ SỐ TRUNG BÌNH THEO GIỚI TÍNH ===')
    stats = df.groupby('gender').agg({
        'age': 'mean', 'height_cm': 'mean', 'weight_kg': 'mean',
        'BMI': 'mean', 'body fat_%': 'mean',
        'gripForce': 'mean', 'sit-ups counts': 'mean', 'broad jump_cm': 'mean'
    }).round(2)
    print(stats)
    return stats


def stats_by_age(df):
    """Chỉ số thể chất theo nhóm tuổi."""
    print('\n=== CHỈ SỐ THỂ CHẤT THEO NHÓM TUỔI ===')
    stats = df.groupby('age_group').agg({
        'BMI': 'mean', 'body fat_%': 'mean',
        'gripForce': 'mean', 'sit-ups counts': 'mean',
        'broad jump_cm': 'mean', 'systolic': 'mean'
    }).round(2)
    print(stats)
    return stats


def class_by_age(df):
    """Tỷ lệ class theo nhóm tuổi."""
    print('\n=== TỶ LỆ CLASS THEO NHÓM TUỔI (%) ===')
    ct = pd.crosstab(df['age_group'], df['class'], normalize='index') * 100
    print(ct.round(1))
    return ct


def bmi_by_gender(df):
    """Phân bố BMI theo giới tính."""
    print('\n=== PHÂN BỐ BMI THEO GIỚI TÍNH (%) ===')
    ct = pd.crosstab(df['gender'], df['BMI_group'], normalize='index') * 100
    print(ct.round(1))
    return ct


def run_eda(df):
    """Chạy toàn bộ phân tích EDA."""
    overview(df)
    category_distribution(df)
    stats_by_gender(df)
    stats_by_age(df)
    class_by_age(df)
    bmi_by_gender(df)


if __name__ == '__main__':
    from data_loader import load_data
    from data_cleaning import clean_data
    from feature_engineering import create_features
    df = load_data()
    df = clean_data(df)
    df = create_features(df)
    run_eda(df)