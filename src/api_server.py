"""
FastAPI REST API cho HealthLytics.
Chạy: uvicorn src.api_server:app --reload --port 8000
"""
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import pandas as pd
import numpy as np
import joblib
import os
from io import BytesIO

from src.data_loader import generate_synthetic_data
from src.data_cleaning import fill_missing, cap_outliers
from src.feature_engineering import create_features

app = FastAPI(
    title="HealthLytics API",
    description="REST API cho phân tích dữ liệu sức khỏe và thể chất",
    version="2.0.0"
)

# Cho phép CORS để gọi API từ trình duyệt
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = 'trained_models'
os.makedirs(MODEL_DIR, exist_ok=True)


class PersonInput(BaseModel):
    """Schema dữ liệu đầu vào cho dự đoán."""
    age: int
    gender: str  # 'M' hoặc 'F'
    height_cm: float
    weight_kg: float
    body_fat: float
    diastolic: int
    systolic: int
    grip_force: float
    sit_bend: float
    sit_ups: int
    broad_jump: int


class PredictionResponse(BaseModel):
    """Schema trả về."""
    bmi: float
    predicted_class: str
    confidence: float
    probabilities: dict
    recommendation: str


@app.get("/")
def root():
    """Thông tin API."""
    return {
        "app": "HealthLytics API",
        "version": "2.0.0",
        "endpoints": {
            "GET /": "Thông tin API",
            "GET /health": "Kiểm tra trạng thái",
            "POST /predict": "Dự đoán phân loại thể chất",
            "GET /sample": "Lấy dữ liệu mẫu",
            "POST /analyze": "Phân tích dataset upload"
        }
    }


@app.get("/health")
def health():
    """Health check."""
    model_exists = os.path.exists(os.path.join(MODEL_DIR, 'classifier.pkl'))
    return {
        "status": "ok",
        "model_loaded": model_exists,
        "timestamp": pd.Timestamp.now().isoformat()
    }


@app.get("/sample")
def get_sample(n: int = 100):
    """Lấy dữ liệu mẫu."""
    if n > 10000:
        raise HTTPException(status_code=400, detail="n phải <= 10000")
    df = generate_synthetic_data(n=n)
    return {
        "count": len(df),
        "columns": df.columns.tolist(),
        "data": df.head(10).to_dict(orient='records')
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(person: PersonInput):
    """Dự đoán phân loại thể chất cho 1 người."""
    model_path = os.path.join(MODEL_DIR, 'classifier.pkl')
    
    if not os.path.exists(model_path):
        raise HTTPException(
            status_code=404,
            detail="Model chưa được huấn luyện. Hãy train model trên web app trước."
        )
    
    # Load model đã save
    bundle = joblib.load(model_path)
    model = bundle['model']
    feature_cols = bundle['feature_cols']
    
    bmi = person.weight_kg / ((person.height_cm / 100) ** 2)
    gender_encoded = 1 if person.gender == 'M' else 0
    
    X = pd.DataFrame([{
        'age': person.age,
        'gender_encoded': gender_encoded,
        'height_cm': person.height_cm,
        'weight_kg': person.weight_kg,
        'BMI': bmi,
        'body fat_%': person.body_fat,
        'diastolic': person.diastolic,
        'systolic': person.systolic,
        'gripForce': person.grip_force,
        'sit and bend forward_cm': person.sit_bend,
        'sit-ups counts': person.sit_ups,
        'broad jump_cm': person.broad_jump
    }])[feature_cols]
    
    pred = model.predict(X)[0]
    probs = model.predict_proba(X)[0]
    
    msg_map = {
        'A': 'Xuất sắc! Thể chất rất tốt, duy trì phong độ',
        'B': 'Khá tốt! Tiếp tục phát huy',
        'C': 'Trung bình, nên tăng cường luyện tập',
        'D': 'Yếu, cần chú ý cải thiện sức khỏe ngay'
    }
    
    return PredictionResponse(
        bmi=round(bmi, 2),
        predicted_class=pred,
        confidence=round(float(max(probs)), 4),
        probabilities={cls: round(float(p), 4) for cls, p in zip(model.classes_, probs)},
        recommendation=msg_map.get(pred, '')
    )


@app.post("/analyze")
async def analyze_dataset(file: UploadFile = File(...)):
    """Phân tích dataset upload."""
    if not file.filename.endswith(('.csv', '.xlsx')):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ CSV và XLSX")
    
    contents = await file.read()
    
    try:
        if file.filename.endswith('.csv'):
            df = pd.read_csv(BytesIO(contents))
        else:
            df = pd.read_excel(BytesIO(contents))
        
        stats = {
            "filename": file.filename,
            "n_rows": len(df),
            "n_cols": df.shape[1],
            "columns": df.columns.tolist(),
            "missing_values": df.isnull().sum().to_dict(),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "numeric_summary": df.describe().round(2).to_dict() if len(df.select_dtypes(include=[np.number]).columns) > 0 else {}
        }
        return stats
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Lỗi đọc file: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)