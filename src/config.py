"""
Cấu hình chung cho toàn bộ project.
Mọi tham số có thể thay đổi đều đặt ở đây.
"""
import os

# ==================== ĐƯỜNG DẪN ====================
# Thư mục gốc của project (cha của src/)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(ROOT_DIR, 'data')
FIGURES_DIR = os.path.join(ROOT_DIR, 'figures')
CSV_PATH = os.path.join(DATA_DIR, 'bodyPerformance.csv')

# Tự động tạo thư mục nếu chưa có
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# ==================== THAM SỐ MÔ HÌNH ====================
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_ESTIMATORS = 200
MAX_DEPTH = 15

# ==================== CỘT DỮ LIỆU ====================
FEATURE_COLS = [
    'age', 'gender_encoded', 'height_cm', 'weight_kg', 'BMI',
    'body fat_%', 'diastolic', 'systolic', 'gripForce',
    'sit and bend forward_cm', 'sit-ups counts', 'broad jump_cm'
]

REGRESSION_FEATURES = [
    'age', 'gender_encoded', 'height_cm', 'weight_kg', 'BMI',
    'diastolic', 'systolic', 'gripForce',
    'sit and bend forward_cm', 'sit-ups counts', 'broad jump_cm'
]

TARGET_CLASSIFICATION = 'class'
TARGET_REGRESSION = 'body fat_%'