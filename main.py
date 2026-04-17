"""
FILE CHẠY CHÍNH
Chạy lệnh: python main.py
"""
import warnings
warnings.filterwarnings('ignore')

from src.data_loader import load_data
from src.data_cleaning import clean_data
from src.feature_engineering import create_features
from src.eda import run_eda
from src.visualization import run_all_plots
from src.classification import run_classification
from src.regression import run_regression


def main():
    print('='*60)
    print('ĐỒ ÁN: PHÂN TÍCH DỮ LIỆU SỨC KHỎE VÀ THỂ CHẤT')
    print('='*60)
    
    # Bước 1: Tải dữ liệu
    print('\n[BƯỚC 1] TẢI DỮ LIỆU')
    print('-'*60)
    df = load_data()
    
    # Bước 2: Làm sạch
    print('\n[BƯỚC 2] LÀM SẠCH DỮ LIỆU')
    print('-'*60)
    df = clean_data(df)
    
    # Bước 3: Feature engineering
    print('\n[BƯỚC 3] TẠO BIẾN PHÁI SINH')
    print('-'*60)
    df = create_features(df)
    
    # Bước 4: EDA
    print('\n[BƯỚC 4] PHÂN TÍCH KHÁM PHÁ (EDA)')
    print('-'*60)
    run_eda(df)
    
    # Bước 5: Trực quan hóa
    print('\n[BƯỚC 5] TRỰC QUAN HÓA')
    print('-'*60)
    run_all_plots(df)
    
    # Bước 6: Phân loại
    print('\n[BƯỚC 6] MÔ HÌNH PHÂN LOẠI')
    print('-'*60)
    run_classification(df)
    
    # Bước 7: Hồi quy
    print('\n[BƯỚC 7] MÔ HÌNH HỒI QUY')
    print('-'*60)
    run_regression(df)
    
    print('\n' + '='*60)
    print('HOÀN TẤT DỰ ÁN! Kiểm tra thư mục figures/ để xem biểu đồ.')
    print('='*60)


if __name__ == '__main__':
    main()
	