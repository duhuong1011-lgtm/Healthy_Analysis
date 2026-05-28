"""
Module làm sạch dữ liệu:
- Xử lý giá trị thiếu (missing values)
- Phát hiện và xử lý outliers
"""
import numpy as np
import pandas as pd


def analyze_missing(df):
    """Phân tích giá trị thiếu."""
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Số lượng thiếu': missing,
        'Tỷ lệ (%)': missing_pct.round(2)
    })
    return missing_df[missing_df['Số lượng thiếu'] > 0]


def fill_missing(df):
    """Điền giá trị thiếu: biến số dùng median."""
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f'  - Dien {col}: median = {median_val:.2f}')
    
    print(f'[OK] So gia tri thieu con lai: {int(df.isnull().sum().sum())}')
    return df


def detect_outliers_iqr(series):
    """Phát hiện outliers bằng quy tắc IQR (1.5 × IQR)."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_outliers = ((series < lower) | (series > upper)).sum()
    return n_outliers, lower, upper


def analyze_outliers(df):
    """Phân tích outliers cho tất cả biến số."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    outlier_info = []
    for col in numeric_cols:
        n_out, lo, hi = detect_outliers_iqr(df[col])
        outlier_info.append({
            'Biến': col,
            'Số outliers': n_out,
            'Tỷ lệ (%)': round(n_out / len(df) * 100, 2),
            'Ngưỡng dưới': round(lo, 2),
            'Ngưỡng trên': round(hi, 2)
        })
    return pd.DataFrame(outlier_info)


def cap_outliers(df, lower_q=0.01, upper_q=0.99):
    """Giới hạn (cap) outliers ở phân vị 1-99% để không mất dữ liệu."""
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        q_lo = df[col].quantile(lower_q)
        q_hi = df[col].quantile(upper_q)
        df[col] = df[col].clip(lower=q_lo, upper=q_hi)
    print(f'[OK] Cap outliers at quantile {lower_q*100:.0f}%-{upper_q*100:.0f}%')
    return df


def clean_data(df):
    """Pipeline làm sạch dữ liệu đầy đủ."""
    print('\n=== BƯỚC 1: PHÂN TÍCH GIÁ TRỊ THIẾU ===')
    missing_df = analyze_missing(df)
    if missing_df.empty:
        print('Không có giá trị thiếu.')
    else:
        print(missing_df)
    
    print('\n=== BƯỚC 2: ĐIỀN GIÁ TRỊ THIẾU ===')
    df = fill_missing(df)
    
    print('\n=== BƯỚC 3: PHÂN TÍCH OUTLIERS ===')
    print(analyze_outliers(df).to_string(index=False))
    
    print('\n=== BƯỚC 4: GIỚI HẠN OUTLIERS ===')
    df = cap_outliers(df)
    
    print(f'\n[OK] Dataset sau làm sạch: {df.shape}')
    return df


if __name__ == '__main__':
    from data_loader import load_data
    df = load_data()
    df_clean = clean_data(df)