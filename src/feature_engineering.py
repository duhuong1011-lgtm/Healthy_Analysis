"""
Module tạo biến phái sinh:
- BMI và nhóm BMI
- Nhóm tuổi
- Nhóm huyết áp
- Mã hóa giới tính
"""
from sklearn.preprocessing import LabelEncoder


def calculate_bmi(df):
    """Tính BMI = cân nặng / (chiều cao in m)²"""
    df = df.copy()
    df['BMI'] = df['weight_kg'] / ((df['height_cm'] / 100) ** 2)
    return df


def classify_bmi(bmi):
    """Phân loại BMI theo chuẩn WHO."""
    if bmi < 18.5:
        return 'Thiếu cân'
    elif bmi < 25:
        return 'Bình thường'
    elif bmi < 30:
        return 'Thừa cân'
    else:
        return 'Béo phì'


def classify_age(age):
    """Phân nhóm tuổi."""
    if age < 30:
        return '20-29'
    elif age < 40:
        return '30-39'
    elif age < 50:
        return '40-49'
    elif age < 60:
        return '50-59'
    else:
        return '60+'


def classify_blood_pressure(row):
    """Phân loại huyết áp theo AHA."""
    s, d = row['systolic'], row['diastolic']
    if s < 120 and d < 80:
        return 'Bình thường'
    elif s < 130 and d < 80:
        return 'Tiền tăng HA'
    elif s < 140 or d < 90:
        return 'Tăng HA độ 1'
    else:
        return 'Tăng HA độ 2'


def create_features(df):
    """Pipeline tạo tất cả biến phái sinh."""
    print('\n=== TẠO BIẾN PHÁI SINH ===')
    
    df = calculate_bmi(df)
    df['BMI_group'] = df['BMI'].apply(classify_bmi)
    print('[OK] Đã tạo: BMI, BMI_group')
    
    df['age_group'] = df['age'].apply(classify_age)
    print('[OK] Đã tạo: age_group')
    
    df['BP_group'] = df.apply(classify_blood_pressure, axis=1)
    print('[OK] Đã tạo: BP_group')
    
    df['gender_encoded'] = LabelEncoder().fit_transform(df['gender'])
    print('[OK] Đã tạo: gender_encoded (F=0, M=1)')
    
    print(f'\nMẫu dữ liệu sau feature engineering:')
    print(df[['BMI', 'BMI_group', 'age_group', 'BP_group', 'gender_encoded']].head())
    
    return df


if __name__ == '__main__':
    from data_loader import load_data
    from data_cleaning import clean_data
    df = load_data()
    df = clean_data(df)
    df = create_features(df)
    print(df.head())