"""
Module tải dữ liệu.
Nếu có file CSV thật thì đọc, không có thì sinh dữ liệu tổng hợp.
"""
import os
import numpy as np
import pandas as pd
from src.config import CSV_PATH


def generate_synthetic_data(n=13393, seed=42):
    """Sinh dữ liệu tổng hợp mô phỏng Body Performance Dataset."""
    np.random.seed(seed)
    
    # Giới tính và tuổi
    gender = np.random.choice(['M', 'F'], size=n, p=[0.63, 0.37])
    age = np.random.randint(20, 65, size=n)
    
    # Chiều cao (phụ thuộc giới tính)
    height = np.where(gender == 'M',
                      np.random.normal(173, 6, n),
                      np.random.normal(160, 5.5, n))
    
    # Cân nặng (phụ thuộc chiều cao)
    weight = np.where(gender == 'M',
                      np.random.normal(72, 10, n) + (height - 173) * 0.6,
                      np.random.normal(57, 7, n) + (height - 160) * 0.5)
    
    # Tỷ lệ mỡ cơ thể
    body_fat = np.where(gender == 'M',
                        np.random.normal(21, 6, n),
                        np.random.normal(28, 6, n))
    body_fat = np.clip(body_fat, 3, 50)
    
    # Huyết áp (tăng theo tuổi)
    diastolic = np.random.normal(78, 10, n) + (age - 40) * 0.2
    systolic = np.random.normal(130, 14, n) + (age - 40) * 0.4
    
    # Các chỉ số thể chất (giảm theo tuổi)
    grip = np.where(gender == 'M',
                    np.random.normal(40, 7, n) - (age - 30) * 0.15,
                    np.random.normal(25, 5, n) - (age - 30) * 0.10)
    
    sit_bend = np.random.normal(15, 8, n) - (age - 30) * 0.05
    sit_ups = np.clip(np.random.normal(40, 12, n) - (age - 30) * 0.3, 0, 80)
    
    broad_jump = np.where(gender == 'M',
                          np.random.normal(200, 25, n) - (age - 30) * 0.5,
                          np.random.normal(150, 20, n) - (age - 30) * 0.4)
    broad_jump = np.clip(broad_jump, 50, 300)
    
    # Tính điểm tổng hợp để sinh class A/B/C/D
    score = (
        (grip - grip.mean()) / grip.std() +
        (sit_ups - sit_ups.mean()) / sit_ups.std() +
        (broad_jump - broad_jump.mean()) / broad_jump.std() +
        -(body_fat - body_fat.mean()) / body_fat.std() +
        (sit_bend - sit_bend.mean()) / sit_bend.std()
    )
    q = np.quantile(score, [0.25, 0.5, 0.75])
    cls = np.where(score >= q[2], 'A',
          np.where(score >= q[1], 'B',
          np.where(score >= q[0], 'C', 'D')))
    
    df = pd.DataFrame({
        'age': age.astype(float),
        'gender': gender,
        'height_cm': np.round(height, 1),
        'weight_kg': np.round(weight, 1),
        'body fat_%': np.round(body_fat, 1),
        'diastolic': np.round(diastolic, 0),
        'systolic': np.round(systolic, 0),
        'gripForce': np.round(grip, 1),
        'sit and bend forward_cm': np.round(sit_bend, 1),
        'sit-ups counts': np.round(sit_ups, 0),
        'broad jump_cm': np.round(broad_jump, 0),
        'class': cls
    })
    
    # Cố tình tạo missing để minh họa phần làm sạch
    miss_idx = np.random.choice(df.index, size=int(n * 0.02), replace=False)
    df.loc[miss_idx[:len(miss_idx)//2], 'body fat_%'] = np.nan
    df.loc[miss_idx[len(miss_idx)//2:], 'diastolic'] = np.nan
    
    return df


def load_data():
    """Tải dữ liệu từ file CSV, hoặc sinh dữ liệu tổng hợp nếu không có/rỗng."""
    need_generate = True
    
    if os.path.exists(CSV_PATH):
        # Kiểm tra file có rỗng không
        if os.path.getsize(CSV_PATH) > 0:
            try:
                df = pd.read_csv(CSV_PATH)
                if len(df) > 0:
                    print(f'[OK] Loaded dataset from: {CSV_PATH}')
                    need_generate = False
                else:
                    print(f'[WARN] File {CSV_PATH} is empty. Generating new data...')
            except Exception as e:
                print(f'[WARN] File {CSV_PATH} failed: {e}. Generating new data...')
        else:
            print(f'[WARN] File {CSV_PATH} is empty. Generating new data...')
    else:
        print(f'[INFO] {CSV_PATH} not found. Generating synthetic data...')
    
    if need_generate:
        df = generate_synthetic_data()
        df.to_csv(CSV_PATH, index=False)
        print(f'[OK] Saved synthetic data to: {CSV_PATH}')
    
    print(f'     Size: {df.shape[0]} rows × {df.shape[1]} cols\n')
    return df

if __name__ == '__main__':
    df = load_data()
    print(df.head())