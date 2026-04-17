# 💪 HealthLytics Pro — Phân tích Dữ liệu Sức khỏe & Thể chất

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

Web application phân tích dữ liệu sức khỏe và thể chất với Machine Learning, được xây dựng bằng Streamlit.

## 📸 Screenshot

![Screenshot](figures/screenshot.png)

## ✨ Tính năng

- 🔐 **Authentication** — Đăng nhập/đăng ký với mã hóa bcrypt
- 🌓 **Dark/Light Mode** — Chuyển đổi theme
- 📁 **So sánh Dataset** — Upload và so sánh nhiều dataset
- 📜 **Lịch sử phân tích** — Lưu tự động mọi hành động
- 🤖 **5 Mô hình ML** — Logistic, Decision Tree, Random Forest, Linear, RF Regressor
- 🎯 **Dự đoán cá nhân** — Nhập chỉ số nhận kết quả ngay
- 📊 **Xuất Excel** — Báo cáo đa sheet chuyên nghiệp
- 🔌 **REST API** — FastAPI endpoint để tích hợp

## 🚀 Cài đặt

### Yêu cầu
- Python 3.11+
- pip

### Các bước

```bash
# Clone repository
git clone https://github.com/oanhkv/health_analysis.git
cd health_analysis

# Tạo môi trường ảo
python -m venv venv

# Kích hoạt venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Cài thư viện
pip install -r requirements.txt
```

## 🎮 Sử dụng

### Chạy Web App

```bash
streamlit run app.py
```

Truy cập: `http://localhost:8501`

### Chạy REST API

```bash
uvicorn src.api_server:app --reload --port 8000
```

Swagger docs: `http://localhost:8000/docs`

### Chạy script Python thuần

```bash
python main.py
```

## 📂 Cấu trúc Project

health_analysis/
├── data/                    # Dataset
├── figures/                 # Biểu đồ xuất ra
├── src/                     # Source code
│   ├── auth.py              # Authentication
│   ├── history.py           # Lịch sử phân tích
│   ├── api_server.py        # FastAPI server
│   ├── data_loader.py       # Tải dữ liệu
│   ├── data_cleaning.py     # Làm sạch
│   ├── feature_engineering.py
│   ├── eda.py               # Phân tích khám phá
│   ├── visualization.py     # Vẽ biểu đồ
│   ├── classification.py    # ML phân loại
│   └── regression.py        # ML hồi quy
├── app.py                   # Streamlit web app
├── main.py                  # CLI runner
├── requirements.txt
└── README.md

## 📊 Dataset

Sử dụng **Body Performance Data** từ Kaggle:
- Nguồn: https://www.kaggle.com/datasets/kukuroo3/body-performance-data
- Kích thước: ~13,393 bản ghi × 12 cột
- Nhãn: A/B/C/D (A tốt nhất)

## 🛠️ Công nghệ

- **Frontend:** Streamlit, Plotly, Streamlit-option-menu
- **Backend:** FastAPI, Uvicorn
- **ML:** scikit-learn, pandas, numpy
- **Auth:** bcrypt
- **Export:** openpyxl, xlsxwriter

## 👤 Tác giả

**Vũ Kiều Oanh**
- GitHub: [@oanhkv](https://github.com/oanhkv)

## 📝 License

MIT License — xem file `LICENSE` để biết chi tiết.

---

⭐ Nếu project hữu ích, hãy cho một Star trên GitHub nhé!