"""
HEALTHLYTICS PRO v3.0
Web App Phân tích Sức khỏe & Thể chất
Chạy: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO
from datetime import datetime
import joblib
import os
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
)

from streamlit_option_menu import option_menu

from src.data_loader import generate_synthetic_data
from src.data_cleaning import fill_missing, cap_outliers, analyze_missing, analyze_outliers
from src.feature_engineering import create_features
from src.auth import register_user, login_user, add_history, get_history, change_password
from src.history import save_analysis, load_history, delete_analysis, clear_history


# ==================== CẤU HÌNH ====================
st.set_page_config(
    page_title="HealthLytics Pro",
    page_icon="💪",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================== KHỞI TẠO SESSION STATE ====================
def init_session_state():
    defaults = {
        'authenticated': False,
        'username': None,
        'user_info': None,
        'dark_mode': False,
        'df_raw': None,
        'df_clean': None,
        'df_featured': None,
        'models_clf': None,
        'models_reg': None,
        'last_prediction': None,
        'datasets': {},  # So sánh nhiều dataset: {name: df}
        'current_dataset_name': None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()


# ==================== CSS THEO THEME ====================
def get_css(dark_mode=False):
    if dark_mode:
        bg = "#0f172a"
        surface = "#1e293b"
        text = "#f1f5f9"
        subtext = "#cbd5e1"
        border = "#334155"
        card_bg = "#1e293b"
        input_bg = "#334155"
    else:
        bg = "#f8fafc"
        surface = "#ffffff"
        text = "#1e293b"
        subtext = "#64748b"
        border = "#e2e8f0"
        card_bg = "#ffffff"
        input_bg = "#ffffff"
    
    return f"""

	
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Poppins:wght@400;500;600;700&display=swap');
    
    /* Chỉ ẩn menu mặc định + footer, KHÔNG ẩn header toggle sidebar */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    
    /* QUAN TRỌNG: KHÔNG ẨN header (vì chứa nút toggle sidebar) */
    /* Chỉ ẩn phần không cần */
    header[data-testid="stHeader"] {{
        background: transparent;
        height: 3rem;
        visibility: visible !important;
        display: block !important;
        z-index: 999998 !important;
    }}
    
    /* Nút toggle sidebar - LUÔN HIỂN THỊ RÕ */
    button[data-testid="baseButton-headerNoPadding"],
    button[data-testid="stBaseButton-headerNoPadding"],
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapseButton"] {{
        display: block !important;
        visibility: visible !important;
        opacity: 1 !important;
        color: {text} !important;
        background: {card_bg} !important;
        border: 2px solid #667eea !important;
        border-radius: 8px !important;
        padding: 6px !important;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3) !important;
        z-index: 999999 !important;
    }}
    
    /* Nút mở lại sidebar khi đã đóng */
    [data-testid="collapsedControl"] {{
        position: fixed !important;
        top: 0.75rem !important;
        left: 0.75rem !important;
    }}
    
    /* Icon trong nút toggle */
    [data-testid="collapsedControl"] svg,
    button[kind="header"] svg {{
        color: #667eea !important;
        fill: #667eea !important;
        width: 24px !important;
        height: 24px !important;
    }}
    
    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
    }}
    
    .stApp {{
        background-color: {bg};
    }}
    
    .main .block-container {{
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }}
    
    /* Text colors */
    .stMarkdown, p, span, div {{
        color: {text};
    }}
    
    h1, h2, h3, h4, h5, h6 {{
        color: {text} !important;
    }}
    
    /* Sidebar */
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
        min-width: 280px !important;
        transform: none !important;
        visibility: visible !important;
        display: block !important;
    }}
    
    section[data-testid="stSidebar"] * {{
        color: #e2e8f0 !important;
    }}
    
    section[data-testid="stSidebar"] h1, 
    section[data-testid="stSidebar"] h2, 
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4 {{
        color: #f8fafc !important;
    }}
    
    /* Hero Header */
    .hero-header {{
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        padding: 2.5rem 2rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        color: white;
        box-shadow: 0 20px 60px rgba(102, 126, 234, 0.3);
    }}
    .hero-title {{
        font-size: 2.5rem;
        font-weight: 800;
        margin: 0;
        color: white !important;
        font-family: 'Poppins', sans-serif;
    }}
    .hero-subtitle {{
        font-size: 1.05rem;
        opacity: 0.95;
        margin-top: 0.5rem;
        color: white !important;
    }}
    
    /* Stat Cards */
    .stat-card {{
        background: {card_bg};
        padding: 1.5rem;
        border-radius: 16px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border-left: 4px solid #667eea;
        transition: all 0.3s ease;
        height: 100%;
    }}
    .stat-card:hover {{
        transform: translateY(-5px);
        box-shadow: 0 12px 40px rgba(0,0,0,0.15);
    }}
    .stat-card-value {{
        font-size: 2rem;
        font-weight: 700;
        color: {text};
        margin: 0.3rem 0;
    }}
    .stat-card-label {{
        font-size: 0.85rem;
        color: {subtext};
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
    }}
    .stat-card-icon {{
        font-size: 2rem;
        margin-bottom: 0.5rem;
    }}
    
    /* Feature Cards */
    .feature-card {{
        background: {card_bg};
        padding: 1.8rem;
        border-radius: 16px;
        box-shadow: 0 2px 15px rgba(0,0,0,0.06);
        transition: all 0.3s;
        border: 1px solid {border};
        height: 100%;
    }}
    .feature-card:hover {{
        border-color: #667eea;
        transform: translateY(-3px);
    }}
    .feature-icon {{
        width: 55px;
        height: 55px;
        background: linear-gradient(135deg, #667eea, #764ba2);
        border-radius: 14px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.7rem;
        margin-bottom: 1rem;
    }}
    .feature-title {{
        font-size: 1.1rem;
        font-weight: 700;
        color: {text};
        margin-bottom: 0.5rem;
    }}
    .feature-desc {{
        color: {subtext};
        font-size: 0.9rem;
        line-height: 1.6;
    }}
    
    /* Buttons */
    .stButton > button {{
        border-radius: 10px;
        font-weight: 600;
        padding: 0.6rem 1.5rem;
        border: none;
        transition: all 0.3s;
    }}
    .stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }}
    .stButton > button[kind="primary"]:hover {{
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
    }}
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        background: {surface};
        padding: 8px;
        border-radius: 12px;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 600;
        background: transparent;
        color: {text};
    }}
    .stTabs [aria-selected="true"] {{
        background: linear-gradient(135deg, #667eea, #764ba2) !important;
        color: white !important;
    }}
    
    /* Inputs */
    .stTextInput input, .stNumberInput input, .stSelectbox > div {{
        background-color: {input_bg} !important;
        color: {text} !important;
    }}
    
    /* Metrics */
    [data-testid="stMetricValue"] {{
        color: {text} !important;
    }}
    [data-testid="stMetricLabel"] {{
        color: {subtext} !important;
    }}
    
    /* Section Header */
    .section-header {{
        display: flex;
        align-items: center;
        gap: 12px;
        margin: 1.5rem 0;
        padding-bottom: 1rem;
        border-bottom: 2px solid {border};
    }}
    .section-header-icon {{
        width: 40px;
        height: 40px;
        background: linear-gradient(135deg, #667eea, #764ba2);
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-size: 1.3rem;
    }}
    .section-header-text {{
        font-size: 1.5rem;
        font-weight: 700;
        color: {text};
        margin: 0;
    }}
    
    /* Result Box */
    .result-box {{
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 16px;
        color: white;
        text-align: center;
        margin: 1rem 0;
    }}
    .result-box h1, .result-box h2, .result-box h3, .result-box p {{
        color: white !important;
    }}
    
    /* Download Card */
    .download-card {{
        background: {card_bg};
        border: 2px dashed {border};
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
    }}
    </style>
    """
    if dark_mode:
        bg = "#0f172a"
        surface = "#1e293b"
        text = "#f1f5f9"
        subtext = "#cbd5e1"
        border = "#334155"
        card_bg = "#1e293b"
        input_bg = "#334155"
    else:
        bg = "#f8fafc"
        surface = "#ffffff"
        text = "#1e293b"
        subtext = "#64748b"
        border = "#e2e8f0"
        card_bg = "#ffffff"
        input_bg = "#ffffff"
    
    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Poppins:wght@400;500;600;700&display=swap');
    
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header {{visibility: hidden;}}
    
    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
    }}
    
    .stApp {{
        background-color: {bg};
    }}
    
    .main .block-container {{
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }}
    
    /* Text colors */
    .stMarkdown, p, span, div {{
        color: {text};
    }}
    
    h1, h2, h3, h4, h5, h6 {{
        color: {text} !important;
    }}
    
    /* Sidebar - LUÔN HIỂN THỊ */
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
        min-width: 280px !important;
        max-width: 280px !important;
    }}
    
    section[data-testid="stSidebar"] * {{
        color: #e2e8f0 !important;
    }}
    
    section[data-testid="stSidebar"] h1, 
    section[data-testid="stSidebar"] h2, 
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4 {{
        color: #f8fafc !important;
    }}
    
    /* Nút toggle sidebar - luôn hiển thị */
    button[kind="header"] {{
        display: block !important;
        visibility: visible !important;
        color: {text} !important;
    }}
    
    [data-testid="collapsedControl"] {{
        display: block !important;
        visibility: visible !important;
    }}
    
    /* Hero Header */
    .hero-header {{
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        padding: 2.5rem 2rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        color: white;
        box-shadow: 0 20px 60px rgba(102, 126, 234, 0.3);
        position: relative;
        overflow: hidden;
    }}
    .hero-title {{
        font-size: 2.5rem;
        font-weight: 800;
        margin: 0;
        color: white !important;
        font-family: 'Poppins', sans-serif;
    }}
    .hero-subtitle {{
        font-size: 1.05rem;
        opacity: 0.95;
        margin-top: 0.5rem;
        color: white !important;
    }}
    
    /* Stat Cards */
    .stat-card {{
        background: {card_bg};
        padding: 1.5rem;
        border-radius: 16px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border-left: 4px solid #667eea;
        transition: all 0.3s ease;
        height: 100%;
    }}
    .stat-card:hover {{
        transform: translateY(-5px);
        box-shadow: 0 12px 40px rgba(0,0,0,0.15);
    }}
    .stat-card-value {{
        font-size: 2rem;
        font-weight: 700;
        color: {text};
        margin: 0.3rem 0;
    }}
    .stat-card-label {{
        font-size: 0.85rem;
        color: {subtext};
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
    }}
    .stat-card-icon {{
        font-size: 2rem;
        margin-bottom: 0.5rem;
    }}
    
    /* Feature Cards */
    .feature-card {{
        background: {card_bg};
        padding: 1.8rem;
        border-radius: 16px;
        box-shadow: 0 2px 15px rgba(0,0,0,0.06);
        transition: all 0.3s;
        border: 1px solid {border};
        height: 100%;
    }}
    .feature-card:hover {{
        border-color: #667eea;
        transform: translateY(-3px);
    }}
    .feature-icon {{
        width: 55px;
        height: 55px;
        background: linear-gradient(135deg, #667eea, #764ba2);
        border-radius: 14px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.7rem;
        margin-bottom: 1rem;
    }}
    .feature-title {{
        font-size: 1.1rem;
        font-weight: 700;
        color: {text};
        margin-bottom: 0.5rem;
    }}
    .feature-desc {{
        color: {subtext};
        font-size: 0.9rem;
        line-height: 1.6;
    }}
    
    /* Buttons */
    .stButton > button {{
        border-radius: 10px;
        font-weight: 600;
        padding: 0.6rem 1.5rem;
        border: none;
        transition: all 0.3s;
    }}
    .stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }}
    .stButton > button[kind="primary"]:hover {{
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
    }}
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        background: {surface};
        padding: 8px;
        border-radius: 12px;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 600;
        background: transparent;
        color: {text};
    }}
    .stTabs [aria-selected="true"] {{
        background: linear-gradient(135deg, #667eea, #764ba2) !important;
        color: white !important;
    }}
    
    /* Inputs */
    .stTextInput input, .stNumberInput input, .stSelectbox > div {{
        background-color: {input_bg} !important;
        color: {text} !important;
    }}
    
    /* Metrics */
    [data-testid="stMetricValue"] {{
        color: {text} !important;
    }}
    [data-testid="stMetricLabel"] {{
        color: {subtext} !important;
    }}
    
    /* Section Header */
    .section-header {{
        display: flex;
        align-items: center;
        gap: 12px;
        margin: 1.5rem 0;
        padding-bottom: 1rem;
        border-bottom: 2px solid {border};
    }}
    .section-header-icon {{
        width: 40px;
        height: 40px;
        background: linear-gradient(135deg, #667eea, #764ba2);
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-size: 1.3rem;
    }}
    .section-header-text {{
        font-size: 1.5rem;
        font-weight: 700;
        color: {text};
        margin: 0;
    }}
    
    /* Login Card */
    .login-card {{
        background: {card_bg};
        padding: 2.5rem;
        border-radius: 20px;
        box-shadow: 0 20px 60px rgba(0,0,0,0.1);
        max-width: 450px;
        margin: 2rem auto;
    }}
    
    /* Download Card */
    .download-card {{
        background: {card_bg};
        border: 2px dashed {border};
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
    }}
    
    /* Result Box */
    .result-box {{
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 16px;
        color: white;
        text-align: center;
        margin: 1rem 0;
    }}
    .result-box h1, .result-box h2, .result-box h3, .result-box p {{
        color: white !important;
    }}
    </style>
    """


st.markdown(get_css(st.session_state.dark_mode), unsafe_allow_html=True)


# ==================== HÀM TIỆN ÍCH ====================
def df_to_csv_bytes(df):
    return df.to_csv(index=False).encode('utf-8-sig')


def df_to_excel_bytes(dataframes_dict):
    output = BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        workbook = writer.book
        header_fmt = workbook.add_format({
            'bold': True, 'text_wrap': True, 'valign': 'vcenter', 'align': 'center',
            'fg_color': '#667eea', 'font_color': 'white', 'border': 1, 'font_size': 11
        })
        cell_fmt = workbook.add_format({
            'valign': 'vcenter', 'align': 'center', 'border': 1,
            'border_color': '#e2e8f0', 'font_size': 10
        })
        number_fmt = workbook.add_format({
            'valign': 'vcenter', 'align': 'right', 'border': 1,
            'border_color': '#e2e8f0', 'num_format': '#,##0.00', 'font_size': 10
        })
        title_fmt = workbook.add_format({
            'bold': True, 'font_size': 16, 'font_color': '#1e293b', 'align': 'left'
        })
        subtitle_fmt = workbook.add_format({
            'italic': True, 'font_size': 10, 'font_color': '#64748b', 'align': 'left'
        })
        
        for sheet_name, df in dataframes_dict.items():
            if df is None or len(df) == 0:
                continue
            safe_name = sheet_name[:31]
            df.to_excel(writer, sheet_name=safe_name, startrow=3, index=False)
            ws = writer.sheets[safe_name]
            ws.write('A1', f'HealthLytics — {sheet_name}', title_fmt)
            ws.write('A2', f'Xuất: {datetime.now().strftime("%d/%m/%Y %H:%M")}', subtitle_fmt)
            ws.set_row(0, 25)
            
            for col_num, col_name in enumerate(df.columns):
                ws.write(3, col_num, col_name, header_fmt)
            
            for i, col in enumerate(df.columns):
                max_len = max(df[col].astype(str).map(len).max(), len(str(col))) + 3
                ws.set_column(i, i, min(max_len, 25))
            
            for row_num in range(len(df)):
                for col_num in range(df.shape[1]):
                    val = df.iloc[row_num, col_num]
                    if pd.isna(val):
                        ws.write(row_num + 4, col_num, '', cell_fmt)
                    elif isinstance(val, (int, float)) and not isinstance(val, bool):
                        ws.write(row_num + 4, col_num, val, number_fmt)
                    else:
                        ws.write(row_num + 4, col_num, str(val), cell_fmt)
            ws.freeze_panes(4, 0)
    output.seek(0)
    return output.getvalue()


def render_stat_card(icon, value, label, color="#667eea"):
    return f"""
    <div class="stat-card" style="border-left-color: {color};">
        <div class="stat-card-icon">{icon}</div>
        <div class="stat-card-value">{value}</div>
        <div class="stat-card-label">{label}</div>
    </div>
    """


def section_header(icon, text):
    st.markdown(f"""
    <div class="section-header">
        <div class="section-header-icon">{icon}</div>
        <h2 class="section-header-text">{text}</h2>
    </div>
    """, unsafe_allow_html=True)


def save_model_for_api(model, feature_cols):
    """Lưu model để API dùng."""
    os.makedirs('trained_models', exist_ok=True)
    joblib.dump({
        'model': model,
        'feature_cols': feature_cols,
        'saved_at': datetime.now().isoformat()
    }, 'trained_models/classifier.pkl')


# ==================== TRANG ĐĂNG NHẬP ====================
def show_login_page():
    st.markdown("""
    <div class="hero-header" style="text-align:center;">
        <h1 class="hero-title">💪 HealthLytics Pro</h1>
        <p class="hero-subtitle">Nền tảng phân tích sức khỏe chuyên nghiệp</p>
    </div>
    """, unsafe_allow_html=True)
    
    _, col, _ = st.columns([1, 2, 1])
    with col:
        tab_login, tab_register = st.tabs(["🔐 Đăng nhập", "📝 Đăng ký"])
        
        with tab_login:
            with st.form("login_form"):
                st.markdown("### 👋 Chào mừng trở lại")
                username = st.text_input("Tên đăng nhập", placeholder="Nhập username")
                password = st.text_input("Mật khẩu", type="password",
                                        placeholder="Nhập mật khẩu")
                
                col1, col2 = st.columns(2)
                with col1:
                    submit = st.form_submit_button("🚀 Đăng nhập", type="primary",
                                                   use_container_width=True)
                with col2:
                    guest = st.form_submit_button("👤 Khách", use_container_width=True)
                
                if submit:
                    if not username or not password:
                        st.error("Vui lòng nhập đầy đủ thông tin")
                    else:
                        ok, msg, info = login_user(username, password)
                        if ok:
                            st.session_state.authenticated = True
                            st.session_state.username = username
                            st.session_state.user_info = info
                            add_history(username, "login", "Đăng nhập thành công")
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)
                
                if guest:
                    st.session_state.authenticated = True
                    st.session_state.username = "guest"
                    st.session_state.user_info = {"full_name": "Khách", "email": ""}
                    st.rerun()
        
        with tab_register:
            with st.form("register_form"):
                st.markdown("### 🎉 Tạo tài khoản mới")
                new_username = st.text_input("Tên đăng nhập *", placeholder="Min 3 ký tự")
                new_fullname = st.text_input("Họ và tên *", placeholder="Nguyễn Văn A")
                new_email = st.text_input("Email *", placeholder="email@example.com")
                new_password = st.text_input("Mật khẩu *", type="password",
                                            placeholder="Min 6 ký tự")
                confirm = st.text_input("Xác nhận mật khẩu *", type="password")
                agree = st.checkbox("Tôi đồng ý với điều khoản sử dụng")
                
                register = st.form_submit_button("✨ Đăng ký", type="primary",
                                                 use_container_width=True)
                if register:
                    if not all([new_username, new_fullname, new_email, new_password]):
                        st.error("Vui lòng điền đầy đủ thông tin")
                    elif new_password != confirm:
                        st.error("Mật khẩu xác nhận không khớp")
                    elif not agree:
                        st.error("Vui lòng đồng ý với điều khoản")
                    else:
                        ok, msg = register_user(new_username, new_password,
                                                new_email, new_fullname)
                        if ok:
                            st.success(msg + " Vui lòng đăng nhập.")
                        else:
                            st.error(msg)


# ==================== KIỂM TRA ĐĂNG NHẬP ====================
if not st.session_state.authenticated:
    show_login_page()
    st.stop()


# ==================== SIDEBAR (SAU KHI ĐÃ ĐĂNG NHẬP) ====================
with st.sidebar:
    # User info
    st.markdown(f"""
    <div style="text-align:center; padding:1rem 0;">
        <div style="font-size:2.5rem;">💪</div>
        <h3 style="margin:0; font-weight:700;">HealthLytics</h3>
        <p style="margin:0; opacity:0.7; font-size:0.8rem;">Pro Edition v3.0</p>
    </div>
    """, unsafe_allow_html=True)
    
    full_name = st.session_state.user_info.get('full_name', 'User') if st.session_state.user_info else 'Guest'
    st.markdown(f"""
    <div style="background:rgba(255,255,255,0.1); padding:0.8rem; border-radius:10px;
         margin-bottom:1rem; text-align:center;">
        <div style="font-size:0.75rem; opacity:0.7;">ĐÃ ĐĂNG NHẬP</div>
        <div style="font-weight:700;">👤 {full_name}</div>
        <div style="font-size:0.75rem; opacity:0.7;">@{st.session_state.username}</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Dark mode toggle
    col_theme1, col_theme2 = st.columns(2)
    with col_theme1:
        if st.button("☀️ Sáng", use_container_width=True,
                    type="primary" if not st.session_state.dark_mode else "secondary"):
            st.session_state.dark_mode = False
            st.rerun()
    with col_theme2:
        if st.button("🌙 Tối", use_container_width=True,
                    type="primary" if st.session_state.dark_mode else "secondary"):
            st.session_state.dark_mode = True
            st.rerun()
    
    st.markdown("---")
    
    # Menu
    selected = option_menu(
        menu_title=None,
        options=["Trang chủ", "Tải dữ liệu", "So sánh Dataset", "Tổng quan",
                 "Làm sạch", "Phân tích", "Trực quan hóa", "Phân loại ML",
                 "Hồi quy ML", "Dự đoán", "Lịch sử", "API Docs", "Cài đặt", "Xuất báo cáo"],
        icons=["house-door-fill", "cloud-arrow-up-fill", "layers-fill", "search",
               "magic", "bar-chart-line-fill", "graph-up-arrow", "cpu-fill",
               "calculator-fill", "bullseye", "clock-history", "code-slash",
               "gear-fill", "cloud-arrow-down-fill"],
        menu_icon="grid-3x3-gap-fill",
        default_index=0,
        styles={
            "container": {
                "padding": "8px 4px",
                "background-color": "transparent",
                "border-radius": "12px",
            },
            "icon": {
                "color": "#a5b4fc",
                "font-size": "17px",
            },
            "nav-link": {
                "font-size": "14px",
                "text-align": "left",
                "margin": "4px 0",
                "padding": "10px 14px",
                "border-radius": "10px",
                "color": "#e2e8f0",
                "font-weight": "500",
                "background-color": "transparent",
                "transition": "all 0.25s ease",
                "--hover-color": "rgba(102, 126, 234, 0.15)",
            },
            "nav-link-selected": {
                "background": "linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
                "color": "white",
                "font-weight": "600",
                "box-shadow": "0 4px 15px rgba(102, 126, 234, 0.4)",
                "border-left": "3px solid #f093fb",
            },
        }
    )
    
    st.markdown("---")
    
    # Logout
    if st.button("🚪 Đăng xuất", use_container_width=True):
        if st.session_state.username != "guest":
            add_history(st.session_state.username, "logout", "Đăng xuất")
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


# ==================== CÁC TRANG CHÍNH ====================

# --- TRANG CHỦ ---
if selected == "Trang chủ":
    st.markdown(f"""
    <div class="hero-header">
        <h1 class="hero-title">💪 Xin chào, {full_name}!</h1>
        <p class="hero-subtitle">Sẵn sàng phân tích dữ liệu sức khỏe của bạn hôm nay?</p>
    </div>
    """, unsafe_allow_html=True)
    
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(render_stat_card("📊", "14", "Chức năng", "#667eea"),
                   unsafe_allow_html=True)
    with c2:
        st.markdown(render_stat_card("🤖", "5", "Mô hình ML", "#10b981"),
                   unsafe_allow_html=True)
    with c3:
        n_ds = len(st.session_state.datasets)
        st.markdown(render_stat_card("📁", str(n_ds), "Dataset", "#f59e0b"),
                   unsafe_allow_html=True)
    with c4:
        if st.session_state.username != "guest":
            n_hist = len(load_history(st.session_state.username))
        else:
            n_hist = 0
        st.markdown(render_stat_card("📜", str(n_hist), "Lịch sử", "#ef4444"),
                   unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col_l, col_r = st.columns([3, 2])
    with col_l:
        st.markdown("""
        ### 🚀 Tính năng nổi bật
        
        - 🔐 **Xác thực an toàn** — Đăng nhập/đăng ký với mật khẩu mã hóa
        - 🌓 **Dark/Light mode** — Chuyển đổi theme theo sở thích
        - 📁 **So sánh nhiều Dataset** — Upload và so sánh song song
        - 📜 **Lịch sử phân tích** — Lưu lại mọi phân tích đã thực hiện
        - 🔌 **REST API** — Tích hợp vào ứng dụng khác qua FastAPI
        - 📑 **Xuất Excel đa sheet** — Báo cáo chuyên nghiệp
        
        ### 📖 Bắt đầu nhanh
        
        1. Vào **Tải dữ liệu** để upload hoặc tạo dữ liệu mẫu
        2. **Làm sạch** dữ liệu tự động
        3. **Trực quan hóa** với biểu đồ tương tác
        4. Huấn luyện **Phân loại ML** hoặc **Hồi quy ML**
        5. Dùng **Dự đoán** để test với chỉ số của bạn
        6. **Xuất báo cáo** Excel, CSV, TXT
        """)
    
    with col_r:
        st.markdown("### 💡 Gợi ý")
        st.info("""
        **Lần đầu sử dụng?**
        
        Hãy vào **Tải dữ liệu** → **Dữ liệu mẫu** → Sinh 5000 mẫu để bắt đầu khám phá!
        """)
        
        st.markdown("### ⚡ Tác vụ nhanh")
        if st.button("🎲 Tạo dữ liệu mẫu ngay", use_container_width=True, type="primary"):
            df = generate_synthetic_data(n=5000)
            st.session_state.df_raw = df
            st.session_state.datasets['Sample_5000'] = df
            st.session_state.current_dataset_name = 'Sample_5000'
            st.success("✅ Đã tạo! Vào các tab khác để phân tích.")


# --- TẢI DỮ LIỆU ---
elif selected == "Tải dữ liệu":
    section_header("📤", "Tải dữ liệu")
    
    tab1, tab2 = st.tabs(["📁 Upload file", "🎲 Dữ liệu mẫu"])
    
    with tab1:
        dataset_name = st.text_input("Tên dataset",
                                     value=f"Dataset_{len(st.session_state.datasets)+1}",
                                     help="Đặt tên để so sánh nhiều dataset")
        uploaded = st.file_uploader("Chọn file CSV/Excel", type=['csv', 'xlsx', 'xls'])
        
        if uploaded:
            try:
                with st.spinner("Đang đọc..."):
                    if uploaded.name.endswith('.csv'):
                        df = pd.read_csv(uploaded)
                    else:
                        df = pd.read_excel(uploaded)
                
                if len(df) > 0:
                    st.session_state.df_raw = df
                    st.session_state.datasets[dataset_name] = df
                    st.session_state.current_dataset_name = dataset_name
                    
                    if st.session_state.username != "guest":
                        save_analysis(st.session_state.username, {
                            'action': 'upload_data',
                            'dataset_name': dataset_name,
                            'n_rows': len(df),
                            'n_cols': df.shape[1]
                        })
                    
                    st.success(f"✅ Đã tải '{dataset_name}': {df.shape[0]:,} × {df.shape[1]}")
                    st.dataframe(df.head(10), use_container_width=True)
                else:
                    st.error("File rỗng")
            except Exception as e:
                st.error(f"Lỗi: {e}")
    
    with tab2:
        col1, col2 = st.columns([3, 1])
        with col1:
            n = st.slider("Số mẫu", 1000, 15000, 5000, step=500)
        with col2:
            name = st.text_input("Tên", value=f"Sample_{5000}")
        
        if st.button("🎲 Sinh dữ liệu", type="primary", use_container_width=True):
            with st.spinner("Đang tạo..."):
                df = generate_synthetic_data(n=n)
                st.session_state.df_raw = df
                st.session_state.datasets[name] = df
                st.session_state.current_dataset_name = name
                
                if st.session_state.username != "guest":
                    save_analysis(st.session_state.username, {
                        'action': 'generate_sample',
                        'dataset_name': name,
                        'n_rows': n
                    })
                
                st.success(f"✅ Đã tạo '{name}'")
                st.dataframe(df.head(10), use_container_width=True)


# --- SO SÁNH DATASET ---
elif selected == "So sánh Dataset":
    section_header("📁", "So sánh nhiều Dataset")
    
    if not st.session_state.datasets:
        st.warning("⚠️ Chưa có dataset nào. Vào **Tải dữ liệu** để tải lên.")
    else:
        # Danh sách dataset
        st.markdown("#### 📋 Các dataset đã tải")
        ds_info = []
        for name, df in st.session_state.datasets.items():
            ds_info.append({
                'Tên': name,
                'Số dòng': len(df),
                'Số cột': df.shape[1],
                'Thiếu': df.isnull().sum().sum(),
                'Đang dùng': '✅' if name == st.session_state.current_dataset_name else ''
            })
        st.dataframe(pd.DataFrame(ds_info), use_container_width=True, hide_index=True)
        
        # Chọn dataset để làm việc
        col1, col2 = st.columns(2)
        with col1:
            selected_ds = st.selectbox("Chọn dataset hiện tại",
                                       list(st.session_state.datasets.keys()),
                                       index=list(st.session_state.datasets.keys()).index(
                                           st.session_state.current_dataset_name)
                                       if st.session_state.current_dataset_name else 0)
            if st.button("✅ Áp dụng", use_container_width=True, type="primary"):
                st.session_state.current_dataset_name = selected_ds
                st.session_state.df_raw = st.session_state.datasets[selected_ds]
                st.session_state.df_clean = None
                st.session_state.df_featured = None
                st.success(f"Đã chuyển sang '{selected_ds}'")
                st.rerun()
        with col2:
            del_ds = st.selectbox("Xóa dataset", list(st.session_state.datasets.keys()),
                                 key="del_ds")
            if st.button("🗑️ Xóa", use_container_width=True):
                if len(st.session_state.datasets) > 1:
                    del st.session_state.datasets[del_ds]
                    st.success(f"Đã xóa '{del_ds}'")
                    st.rerun()
                else:
                    st.warning("Phải giữ ít nhất 1 dataset")
        
        # So sánh 2 dataset
        if len(st.session_state.datasets) >= 2:
            st.markdown("---")
            st.markdown("#### 🔍 So sánh 2 dataset")
            col1, col2 = st.columns(2)
            with col1:
                ds1 = st.selectbox("Dataset 1", list(st.session_state.datasets.keys()),
                                   key="ds1")
            with col2:
                ds2 = st.selectbox("Dataset 2", list(st.session_state.datasets.keys()),
                                   index=1 if len(st.session_state.datasets) > 1 else 0,
                                   key="ds2")
            
            if ds1 != ds2:
                df1 = st.session_state.datasets[ds1]
                df2 = st.session_state.datasets[ds2]
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"##### 📊 {ds1}")
                    st.metric("Số dòng", f"{len(df1):,}")
                    st.metric("Số cột", df1.shape[1])
                    if len(df1.select_dtypes(include=[np.number]).columns) > 0:
                        st.dataframe(df1.describe().round(2).T, use_container_width=True)
                with col2:
                    st.markdown(f"##### 📊 {ds2}")
                    st.metric("Số dòng", f"{len(df2):,}")
                    st.metric("Số cột", df2.shape[1])
                    if len(df2.select_dtypes(include=[np.number]).columns) > 0:
                        st.dataframe(df2.describe().round(2).T, use_container_width=True)
                
                # Biểu đồ so sánh
                common_cols = list(set(df1.select_dtypes(include=[np.number]).columns) &
                                  set(df2.select_dtypes(include=[np.number]).columns))
                if common_cols:
                    st.markdown("##### 📈 So sánh phân bố")
                    metric = st.selectbox("Chọn biến", common_cols)
                    fig = go.Figure()
                    fig.add_trace(go.Histogram(x=df1[metric], name=ds1, opacity=0.6,
                                              marker_color='#667eea'))
                    fig.add_trace(go.Histogram(x=df2[metric], name=ds2, opacity=0.6,
                                              marker_color='#f59e0b'))
                    fig.update_layout(barmode='overlay', height=400,
                                     title=f"Phân bố '{metric}'")
                    st.plotly_chart(fig, use_container_width=True)


# --- TỔNG QUAN ---
elif selected == "Tổng quan":
    section_header("🔍", "Tổng quan dữ liệu")
    if st.session_state.df_raw is None:
        st.warning("⚠️ Vui lòng tải dữ liệu trước")
    else:
        df = st.session_state.df_raw
        c1, c2, c3, c4 = st.columns(4)
        with c1: st.markdown(render_stat_card("📊", f"{df.shape[0]:,}", "Dòng"),
                            unsafe_allow_html=True)
        with c2: st.markdown(render_stat_card("📋", f"{df.shape[1]}", "Cột"),
                            unsafe_allow_html=True)
        with c3:
            nm = df.isnull().sum().sum()
            st.markdown(render_stat_card("❓", f"{nm:,}", "Thiếu",
                                        "#ef4444" if nm > 0 else "#10b981"),
                       unsafe_allow_html=True)
        with c4: st.markdown(render_stat_card("🔢",
                            f"{len(df.select_dtypes(include=[np.number]).columns)}",
                            "Biến số"), unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        tab1, tab2, tab3 = st.tabs(["📄 Dữ liệu", "📈 Thống kê", "🔤 Schema"])
        with tab1:
            n = st.slider("Số dòng", 5, 100, 20)
            st.dataframe(df.head(n), use_container_width=True)
        with tab2:
            st.dataframe(df.describe().round(2).T, use_container_width=True)
        with tab3:
            info = pd.DataFrame({
                'Cột': df.columns, 'Kiểu': df.dtypes.astype(str).values,
                'Null': df.isnull().sum().values,
                'Unique': [df[c].nunique() for c in df.columns]
            })
            st.dataframe(info, use_container_width=True, hide_index=True)


# --- LÀM SẠCH ---
elif selected == "Làm sạch":
    section_header("🧹", "Làm sạch dữ liệu")
    if st.session_state.df_raw is None:
        st.warning("⚠️ Vui lòng tải dữ liệu")
    else:
        df = st.session_state.df_raw.copy()
        col_l, col_r = st.columns([2, 1])
        with col_l:
            st.markdown("#### Missing values")
            m = analyze_missing(df)
            if m.empty:
                st.success("Không có missing")
            else:
                st.dataframe(m, use_container_width=True)
            st.markdown("#### Outliers")
            st.dataframe(analyze_outliers(df), use_container_width=True, hide_index=True)
        with col_r:
            st.markdown("#### ⚙️ Tùy chọn")
            fill_m = st.selectbox("Missing",
                ["Median (khuyến nghị)", "Mean", "Xóa dòng"])
            cap_o = st.checkbox("Cap outliers", value=True)
            if st.button("🚀 Xử lý", type="primary", use_container_width=True):
                with st.spinner("..."):
                    df_c = df.copy()
                    if fill_m == "Median (khuyến nghị)":
                        df_c = fill_missing(df_c)
                    elif fill_m == "Mean":
                        for c in df_c.select_dtypes(include=[np.number]).columns:
                            df_c[c].fillna(df_c[c].mean(), inplace=True)
                    else:
                        df_c = df_c.dropna()
                    if cap_o:
                        df_c = cap_outliers(df_c)
                    df_f = create_features(df_c)
                    st.session_state.df_clean = df_c
                    st.session_state.df_featured = df_f
                    
                    if st.session_state.username != "guest":
                        save_analysis(st.session_state.username, {
                            'action': 'clean_data',
                            'n_before': len(df),
                            'n_after': len(df_f)
                        })
                    
                    st.success(f"✅ Hoàn tất: {df_f.shape}")
                    st.dataframe(df_f.head(10), use_container_width=True)


# --- PHÂN TÍCH ---
elif selected == "Phân tích":
    section_header("📊", "Phân tích theo nhóm")
    if st.session_state.df_featured is None:
        st.warning("⚠️ Vui lòng làm sạch dữ liệu")
    else:
        df = st.session_state.df_featured
        tab1, tab2, tab3 = st.tabs(["👫 Giới tính", "🎂 Tuổi", "⚖️ BMI"])
        with tab1:
            s = df.groupby('gender').agg({
                'BMI': 'mean', 'body fat_%': 'mean', 'gripForce': 'mean',
                'sit-ups counts': 'mean', 'broad jump_cm': 'mean'}).round(2)
            st.dataframe(s, use_container_width=True)
            m = st.selectbox("Chỉ số", ['gripForce', 'sit-ups counts',
                                       'broad jump_cm', 'body fat_%'])
            fig = px.box(df, x='gender', y=m, color='gender',
                        color_discrete_map={'M': '#3b82f6', 'F': '#ec4899'})
            st.plotly_chart(fig, use_container_width=True)
        with tab2:
            s = df.groupby('age_group').agg({
                'BMI': 'mean', 'gripForce': 'mean',
                'sit-ups counts': 'mean'}).round(2)
            st.dataframe(s, use_container_width=True)
            m = st.selectbox("Chỉ số", ['gripForce', 'sit-ups counts'], key="am")
            t = df.groupby('age_group')[m].mean().reset_index()
            fig = px.bar(t, x='age_group', y=m, color=m,
                        color_continuous_scale='Viridis', text_auto='.2f')
            st.plotly_chart(fig, use_container_width=True)
        with tab3:
            ct = pd.crosstab(df['BMI_group'], df['class'], normalize='index') * 100
            ct = ct.reindex(['Thiếu cân', 'Bình thường', 'Thừa cân', 'Béo phì'])
            st.dataframe(ct.round(1), use_container_width=True)


# --- TRỰC QUAN HÓA ---
elif selected == "Trực quan hóa":
    section_header("📈", "Trực quan hóa")
    if st.session_state.df_featured is None:
        st.warning("⚠️ Vui lòng làm sạch dữ liệu")
    else:
        df = st.session_state.df_featured
        ct = st.radio("Loại", ["Histogram", "Boxplot", "Correlation", "Scatter"],
                     horizontal=True)
        if ct == "Histogram":
            col = st.selectbox("Biến", ['age', 'BMI', 'body fat_%', 'gripForce'])
            fig = px.histogram(df, x=col, nbins=30, marginal="box",
                              color_discrete_sequence=['#667eea'])
            st.plotly_chart(fig, use_container_width=True)
        elif ct == "Boxplot":
            col = st.selectbox("Biến", ['BMI', 'body fat_%', 'gripForce'])
            g = st.radio("Nhóm", ['gender', 'class', 'age_group'], horizontal=True)
            fig = px.box(df, x=g, y=col, color=g)
            st.plotly_chart(fig, use_container_width=True)
        elif ct == "Correlation":
            nc = ['age', 'BMI', 'body fat_%', 'gripForce', 'sit-ups counts',
                 'broad jump_cm', 'systolic', 'diastolic']
            corr = df[nc].corr()
            fig = px.imshow(corr, text_auto='.2f', color_continuous_scale='RdBu_r',
                           zmin=-1, zmax=1, aspect='auto')
            fig.update_layout(height=600)
            st.plotly_chart(fig, use_container_width=True)
        else:
            c1, c2, c3 = st.columns(3)
            with c1: x = st.selectbox("X", ['gripForce', 'BMI'])
            with c2: y = st.selectbox("Y", ['sit-ups counts', 'body fat_%'])
            with c3: c = st.selectbox("Màu", ['class', 'gender'])
            fig = px.scatter(df, x=x, y=y, color=c, opacity=0.6)
            st.plotly_chart(fig, use_container_width=True)


# --- PHÂN LOẠI ML ---
elif selected == "Phân loại ML":
    section_header("🤖", "Mô hình phân loại")
    if st.session_state.df_featured is None:
        st.warning("⚠️ Vui lòng làm sạch dữ liệu")
    else:
        df = st.session_state.df_featured
        c1, c2, c3 = st.columns(3)
        with c1: ts = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
        with c2: ne = st.slider("N trees", 50, 500, 200, 50)
        with c3: md = st.slider("Max depth", 5, 30, 15)
        
        if st.button("🚀 Huấn luyện", type="primary", use_container_width=True):
            with st.spinner("Training..."):
                fc = ['age', 'gender_encoded', 'height_cm', 'weight_kg', 'BMI',
                      'body fat_%', 'diastolic', 'systolic', 'gripForce',
                      'sit and bend forward_cm', 'sit-ups counts', 'broad jump_cm']
                X, y = df[fc], df['class']
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X, y, test_size=ts, random_state=42, stratify=y)
                sc = StandardScaler()
                X_tr_s = sc.fit_transform(X_tr)
                X_te_s = sc.transform(X_te)
                models = {
                    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
                    'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),
                    'Random Forest': RandomForestClassifier(n_estimators=ne, max_depth=md,
                                                           random_state=42, n_jobs=-1)
                }
                res = {}
                for name, m in models.items():
                    if name == 'Logistic Regression':
                        m.fit(X_tr_s, y_tr)
                        yp = m.predict(X_te_s)
                    else:
                        m.fit(X_tr, y_tr)
                        yp = m.predict(X_te)
                    res[name] = {
                        'model': m, 'y_pred': yp,
                        'accuracy': accuracy_score(y_te, yp),
                        'precision': precision_score(y_te, yp, average='weighted'),
                        'recall': recall_score(y_te, yp, average='weighted'),
                        'f1': f1_score(y_te, yp, average='weighted'),
                    }
                st.session_state.models_clf = {
                    'results': res, 'y_test': y_te, 'scaler': sc, 'feature_cols': fc
                }
                
                # Lưu model cho API
                best_n = max(res, key=lambda n: res[n]['f1'])
                save_model_for_api(res[best_n]['model'], fc)
                
                if st.session_state.username != "guest":
                    save_analysis(st.session_state.username, {
                        'action': 'train_classifier',
                        'best_model': best_n,
                        'accuracy': res[best_n]['accuracy'],
                        'f1': res[best_n]['f1']
                    })
                
                st.success("✅ Xong!")
        
        if st.session_state.models_clf:
            res = st.session_state.models_clf['results']
            y_te = st.session_state.models_clf['y_test']
            best_n = max(res, key=lambda n: res[n]['f1'])
            
            st.markdown(f"#### 🏆 Best: **{best_n}**")
            c1, c2, c3, c4 = st.columns(4)
            with c1: st.markdown(render_stat_card("🎯",
                f"{res[best_n]['accuracy']:.1%}", "Accuracy", "#10b981"),
                unsafe_allow_html=True)
            with c2: st.markdown(render_stat_card("📐",
                f"{res[best_n]['precision']:.1%}", "Precision", "#3b82f6"),
                unsafe_allow_html=True)
            with c3: st.markdown(render_stat_card("🔍",
                f"{res[best_n]['recall']:.1%}", "Recall", "#f59e0b"),
                unsafe_allow_html=True)
            with c4: st.markdown(render_stat_card("⭐",
                f"{res[best_n]['f1']:.1%}", "F1", "#8b5cf6"),
                unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            cmp = pd.DataFrame({
                n: [r['accuracy'], r['precision'], r['recall'], r['f1']]
                for n, r in res.items()
            }, index=['Acc', 'Prec', 'Rec', 'F1']).T.round(4)
            st.dataframe(cmp, use_container_width=True)
            
            cm = confusion_matrix(y_te, res[best_n]['y_pred'],
                                 labels=['A', 'B', 'C', 'D'])
            fig = px.imshow(cm, text_auto=True, color_continuous_scale='Blues',
                           labels=dict(x="Dự đoán", y="Thực tế"),
                           x=['A', 'B', 'C', 'D'], y=['A', 'B', 'C', 'D'])
            fig.update_layout(title="Confusion Matrix", height=400)
            st.plotly_chart(fig, use_container_width=True)


# --- HỒI QUY ML ---
elif selected == "Hồi quy ML":
    section_header("📉", "Mô hình hồi quy")
    if st.session_state.df_featured is None:
        st.warning("⚠️ Vui lòng làm sạch dữ liệu")
    else:
        df = st.session_state.df_featured
        if st.button("🚀 Huấn luyện", type="primary", use_container_width=True):
            with st.spinner("Training..."):
                rf = ['age', 'gender_encoded', 'height_cm', 'weight_kg', 'BMI',
                      'diastolic', 'systolic', 'gripForce',
                      'sit and bend forward_cm', 'sit-ups counts', 'broad jump_cm']
                X, y = df[rf], df['body fat_%']
                X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                                          random_state=42)
                models = {
                    'Linear Regression': LinearRegression(),
                    'Random Forest': RandomForestRegressor(n_estimators=200,
                                                           max_depth=15, random_state=42)
                }
                res = {}
                for n, m in models.items():
                    m.fit(X_tr, y_tr)
                    yp = m.predict(X_te)
                    res[n] = {'model': m, 'y_pred': yp,
                             'MAE': mean_absolute_error(y_te, yp),
                             'RMSE': np.sqrt(mean_squared_error(y_te, yp)),
                             'R2': r2_score(y_te, yp)}
                st.session_state.models_reg = {'results': res, 'y_test': y_te,
                                              'features': rf}
                st.success("✅ Xong!")
        
        if st.session_state.models_reg:
            res = st.session_state.models_reg['results']
            y_te = st.session_state.models_reg['y_test']
            cols = st.columns(len(res))
            for col, (n, r) in zip(cols, res.items()):
                with col:
                    st.markdown(f"##### {n}")
                    a, b, c = st.columns(3)
                    a.metric("MAE", f"{r['MAE']:.2f}%")
                    b.metric("RMSE", f"{r['RMSE']:.2f}%")
                    c.metric("R²", f"{r['R2']:.3f}")


# --- DỰ ĐOÁN (ĐÃ FIX) ---
elif selected == "Dự đoán":
    section_header("🎯", "Dự đoán thể chất cá nhân")
    
    if st.session_state.models_clf is None:
        st.warning("⚠️ Vui lòng huấn luyện mô hình phân loại trước (vào tab **Phân loại ML**)")
    else:
        st.markdown("#### 📝 Nhập thông tin của bạn")
        
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### 👤 Thông tin cá nhân")
            age = st.number_input("Tuổi", 18, 80, 25, key="age_input")
            gender = st.radio("Giới tính", ["Nam (M)", "Nữ (F)"],
                             horizontal=True, key="gender_input")
            height = st.number_input("Chiều cao (cm)", 140.0, 210.0, 170.0, key="h_input")
            weight = st.number_input("Cân nặng (kg)", 40.0, 150.0, 65.0, key="w_input")
            body_fat = st.number_input("% Mỡ cơ thể", 5.0, 50.0, 20.0, key="bf_input")
        with c2:
            st.markdown("##### 🏃 Chỉ số thể chất")
            systolic = st.number_input("Huyết áp tâm thu", 80, 200, 120, key="sys_input")
            diastolic = st.number_input("Huyết áp tâm trương", 40, 130, 80, key="dia_input")
            grip = st.number_input("Lực nắm tay (kg)", 5.0, 80.0, 35.0, key="grip_input")
            sit_bend = st.number_input("Độ dẻo (cm)", -20.0, 40.0, 15.0, key="sb_input")
            sit_ups = st.number_input("Số lần sit-ups", 0, 100, 35, key="su_input")
            broad_jump = st.number_input("Bật xa (cm)", 50, 300, 180, key="bj_input")
        
        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("🔮 DỰ ĐOÁN NGAY", type="primary",
                               use_container_width=True, key="predict_btn")
        
        if predict_btn:
            try:
                bmi = weight / ((height / 100) ** 2)
                ge = 1 if "Nam" in gender else 0
                
                feature_cols = st.session_state.models_clf['feature_cols']
                X_new = pd.DataFrame([{
                    'age': float(age),
                    'gender_encoded': float(ge),
                    'height_cm': float(height),
                    'weight_kg': float(weight),
                    'BMI': float(bmi),
                    'body fat_%': float(body_fat),
                    'diastolic': float(diastolic),
                    'systolic': float(systolic),
                    'gripForce': float(grip),
                    'sit and bend forward_cm': float(sit_bend),
                    'sit-ups counts': float(sit_ups),
                    'broad jump_cm': float(broad_jump)
                }])[feature_cols]
                
                results = st.session_state.models_clf['results']
                best_name = max(results, key=lambda n: results[n]['f1'])
                model = results[best_name]['model']
                
                if best_name == 'Logistic Regression':
                    sc = st.session_state.models_clf['scaler']
                    X_scaled = sc.transform(X_new)
                    pred = model.predict(X_scaled)[0]
                    probs = model.predict_proba(X_scaled)[0]
                else:
                    pred = model.predict(X_new)[0]
                    probs = model.predict_proba(X_new)[0]
                
                # Hiển thị kết quả
                st.markdown("---")
                
                emoji_map = {'A': '🏆', 'B': '💪', 'C': '👌', 'D': '⚠️'}
                color_map = {'A': '#10b981', 'B': '#3b82f6',
                            'C': '#f59e0b', 'D': '#ef4444'}
                msg_map = {
                    'A': 'Xuất sắc! Thể chất rất tốt, duy trì phong độ',
                    'B': 'Khá tốt! Tiếp tục phát huy',
                    'C': 'Trung bình, nên tăng cường luyện tập',
                    'D': 'Yếu, cần chú ý cải thiện sức khỏe ngay'
                }
                
                # Result banner lớn
                st.markdown(f"""
                <div class="result-box" style="background: linear-gradient(135deg, {color_map[pred]} 0%, {color_map[pred]}dd 100%);">
                    <div style="font-size:4rem;">{emoji_map[pred]}</div>
                    <h1 style="font-size:3rem; margin:0.5rem 0;">Class {pred}</h1>
                    <p style="font-size:1.2rem; margin:0;">{msg_map[pred]}</p>
                    <div style="font-size:0.9rem; opacity:0.9; margin-top:0.5rem;">
                        Độ tin cậy: <b>{max(probs)*100:.1f}%</b>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Chi tiết
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown(render_stat_card("⚖️", f"{bmi:.1f}", "BMI của bạn",
                                                 "#667eea"), unsafe_allow_html=True)
                with c2:
                    bmi_status = ("Bình thường" if 18.5 <= bmi < 25
                                  else "Thiếu cân" if bmi < 18.5
                                  else "Thừa cân" if bmi < 30
                                  else "Béo phì")
                    st.markdown(render_stat_card("📏", bmi_status, "Phân loại BMI",
                                                 "#10b981"), unsafe_allow_html=True)
                with c3:
                    st.markdown(render_stat_card("🤖", best_name.split()[0],
                                                 "Mô hình sử dụng", "#8b5cf6"),
                                                 unsafe_allow_html=True)
                
                # Biểu đồ xác suất
                st.markdown("##### 📊 Xác suất cho từng phân loại")
                prob_df = pd.DataFrame({
                    'Class': list(model.classes_),
                    'Xác suất (%)': [p * 100 for p in probs]
                })
                fig = px.bar(prob_df, x='Class', y='Xác suất (%)', color='Class',
                            color_discrete_map=color_map, text_auto='.1f')
                fig.update_traces(textposition='outside', textfont_size=14)
                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
                
                # Lưu dự đoán
                st.session_state.last_prediction = {
                    'bmi': float(bmi),
                    'prediction': pred,
                    'confidence': float(max(probs)),
                    'timestamp': datetime.now().isoformat()
                }
                
                if st.session_state.username != "guest":
                    save_analysis(st.session_state.username, {
                        'action': 'prediction',
                        'input': {'age': age, 'gender': gender, 'bmi': round(bmi, 2)},
                        'result': pred,
                        'confidence': round(float(max(probs)), 3)
                    })
                
                st.success("✅ Dự đoán hoàn tất! Kết quả đã được lưu vào lịch sử.")
            
            except Exception as e:
                st.error(f"❌ Lỗi khi dự đoán: {str(e)}")
                st.exception(e)


# --- LỊCH SỬ ---
elif selected == "Lịch sử":
    section_header("📜", "Lịch sử phân tích")
    
    if st.session_state.username == "guest":
        st.info("⚠️ Chế độ khách không lưu lịch sử. Vui lòng đăng nhập để sử dụng tính năng này.")
    else:
        history = load_history(st.session_state.username)
        
        if not history:
            st.info("Chưa có lịch sử. Hãy thực hiện các phân tích để xem lịch sử tại đây.")
        else:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(render_stat_card("📊", str(len(history)),
                                             "Tổng phân tích"), unsafe_allow_html=True)
            with c2:
                actions = [h.get('action', '') for h in history]
                unique_actions = len(set(actions))
                st.markdown(render_stat_card("🎯", str(unique_actions),
                                             "Loại hành động"), unsafe_allow_html=True)
            with c3:
                predictions = [h for h in history if h.get('action') == 'prediction']
                st.markdown(render_stat_card("🔮", str(len(predictions)),
                                             "Dự đoán"), unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Bộ lọc
            filter_action = st.multiselect("Lọc theo hành động",
                                          list(set(actions)), default=[])
            
            # Hiển thị lịch sử
            filtered = history if not filter_action else [
                h for h in history if h.get('action') in filter_action
            ]
            
            for h in reversed(filtered[-20:]):  # 20 mục gần nhất
                ts = h.get('timestamp', '')[:19].replace('T', ' ')
                action = h.get('action', 'unknown')
                action_emoji = {
                    'upload_data': '📤', 'generate_sample': '🎲',
                    'clean_data': '🧹', 'train_classifier': '🤖',
                    'prediction': '🔮', 'login': '🔐', 'logout': '🚪'
                }.get(action, '📌')
                
                with st.expander(f"{action_emoji} **{action}** — {ts}"):
                    st.json({k: v for k, v in h.items() if k not in ['id', 'timestamp', 'action']})
            
            st.markdown("---")
            if st.button("🗑️ Xóa toàn bộ lịch sử", use_container_width=True):
                clear_history(st.session_state.username)
                st.success("Đã xóa lịch sử")
                st.rerun()


# --- API DOCS ---
elif selected == "API Docs":
    section_header("🔌", "REST API Documentation")
    
    st.markdown("""
    ### 🚀 Hướng dẫn sử dụng API
    
    HealthLytics cung cấp REST API để tích hợp với ứng dụng khác.
    
    #### Khởi động API server
    
    Mở terminal thứ 2 (giữ nguyên Streamlit đang chạy) và chạy:
    """)
    
    st.code("uvicorn src.api_server:app --reload --port 8000", language="bash")
    
    st.markdown("API sẽ chạy ở: **http://localhost:8000**")
    st.markdown("Swagger docs: **http://localhost:8000/docs**")
    
    st.markdown("---")
    
    tab1, tab2, tab3, tab4 = st.tabs(["📋 Endpoints", "🧪 Test API", "💻 Code mẫu", "📦 Response"])
    
    with tab1:
        st.markdown("""
        #### Các endpoints có sẵn
        
        | Method | Path | Mô tả |
        |---|---|---|
        | GET | `/` | Thông tin API |
        | GET | `/health` | Kiểm tra trạng thái |
        | GET | `/sample?n=100` | Lấy dữ liệu mẫu |
        | POST | `/predict` | Dự đoán phân loại |
        | POST | `/analyze` | Phân tích file upload |
        """)
    
    with tab2:
        st.markdown("#### 🧪 Test API trực tiếp")
        endpoint = st.selectbox("Chọn endpoint", ["/health", "/sample", "/predict"])
        
        if st.button("📡 Gửi request", type="primary"):
            try:
                import requests
                if endpoint == "/health":
                    r = requests.get("http://localhost:8000/health", timeout=3)
                    st.json(r.json())
                elif endpoint == "/sample":
                    r = requests.get("http://localhost:8000/sample?n=10", timeout=3)
                    st.json(r.json())
                elif endpoint == "/predict":
                    payload = {
                        "age": 25, "gender": "M", "height_cm": 170,
                        "weight_kg": 65, "body_fat": 20,
                        "diastolic": 80, "systolic": 120,
                        "grip_force": 35, "sit_bend": 15,
                        "sit_ups": 35, "broad_jump": 180
                    }
                    r = requests.post("http://localhost:8000/predict",
                                    json=payload, timeout=3)
                    st.json(r.json())
            except Exception as e:
                st.error(f"❌ Không kết nối được API. Đảm bảo server đang chạy.\n\n{e}")
    
    with tab3:
        st.markdown("#### 💻 Python client mẫu")
        st.code("""
import requests

# Dự đoán cho 1 người
response = requests.post(
    "http://localhost:8000/predict",
    json={
        "age": 25,
        "gender": "M",
        "height_cm": 170,
        "weight_kg": 65,
        "body_fat": 20,
        "diastolic": 80,
        "systolic": 120,
        "grip_force": 35,
        "sit_bend": 15,
        "sit_ups": 35,
        "broad_jump": 180
    }
)
print(response.json())
# {
#   "bmi": 22.49,
#   "predicted_class": "B",
#   "confidence": 0.78,
#   "probabilities": {...},
#   "recommendation": "..."
# }
        """, language="python")
        
        st.markdown("#### JavaScript (Browser)")
        st.code("""
fetch('http://localhost:8000/predict', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({
    age: 25, gender: 'M',
    height_cm: 170, weight_kg: 65,
    body_fat: 20, diastolic: 80, systolic: 120,
    grip_force: 35, sit_bend: 15,
    sit_ups: 35, broad_jump: 180
  })
}).then(r => r.json()).then(console.log);
        """, language="javascript")
    
    with tab4:
        st.markdown("#### Response schema của /predict")
        st.code("""
{
  "bmi": 22.49,
  "predicted_class": "B",
  "confidence": 0.7823,
  "probabilities": {
    "A": 0.1234,
    "B": 0.7823,
    "C": 0.0789,
    "D": 0.0154
  },
  "recommendation": "Khá tốt! Tiếp tục phát huy"
}
        """, language="json")


# --- CÀI ĐẶT ---
elif selected == "Cài đặt":
    section_header("⚙️", "Cài đặt tài khoản")
    
    if st.session_state.username == "guest":
        st.info("Chế độ khách không có tùy chọn cài đặt. Vui lòng đăng nhập.")
    else:
        info = st.session_state.user_info
        
        tab1, tab2 = st.tabs(["👤 Thông tin", "🔒 Đổi mật khẩu"])
        
        with tab1:
            c1, c2 = st.columns(2)
            with c1:
                st.text_input("Username", value=st.session_state.username, disabled=True)
                st.text_input("Họ tên", value=info.get('full_name', ''), disabled=True)
            with c2:
                st.text_input("Email", value=info.get('email', ''), disabled=True)
                st.text_input("Đăng ký lúc",
                            value=info.get('created_at', '')[:10], disabled=True)
        
        with tab2:
            with st.form("change_pwd"):
                old_pwd = st.text_input("Mật khẩu hiện tại", type="password")
                new_pwd = st.text_input("Mật khẩu mới", type="password")
                confirm = st.text_input("Xác nhận mật khẩu mới", type="password")
                if st.form_submit_button("🔐 Đổi mật khẩu", type="primary"):
                    if new_pwd != confirm:
                        st.error("Mật khẩu xác nhận không khớp")
                    else:
                        ok, msg = change_password(st.session_state.username,
                                                  old_pwd, new_pwd)
                        if ok:
                            st.success(msg)
                        else:
                            st.error(msg)


# --- XUẤT BÁO CÁO ---
elif selected == "Xuất báo cáo":
    section_header("📥", "Xuất báo cáo")
    
    export = {}
    if st.session_state.df_raw is not None:
        export['Du_lieu_goc'] = st.session_state.df_raw
    if st.session_state.df_featured is not None:
        df = st.session_state.df_featured
        export['Du_lieu_da_xu_ly'] = df
        export['Thong_ke_mo_ta'] = df.describe().round(2).T.reset_index()
    if st.session_state.models_clf:
        res = st.session_state.models_clf['results']
        export['Ket_qua_phan_loai'] = pd.DataFrame({
            'Model': list(res.keys()),
            'Accuracy': [r['accuracy'] for r in res.values()],
            'F1': [r['f1'] for r in res.values()]
        }).round(4)
    
    if not export:
        st.info("Chưa có dữ liệu để xuất")
    else:
        st.success(f"✅ Có {len(export)} bảng sẵn sàng")
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="download-card"><div style="font-size:2.5rem;">📊</div><h4>Excel</h4></div>',
                       unsafe_allow_html=True)
            st.download_button("⬇️ Tải Excel",
                             df_to_excel_bytes(export),
                             f"report_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                             use_container_width=True, type="primary")
        with c2:
            st.markdown('<div class="download-card"><div style="font-size:2.5rem;">📄</div><h4>CSV</h4></div>',
                       unsafe_allow_html=True)
            if st.session_state.df_featured is not None:
                st.download_button("⬇️ Tải CSV",
                                 df_to_csv_bytes(st.session_state.df_featured),
                                 f"data_{datetime.now().strftime('%Y%m%d')}.csv",
                                 use_container_width=True)
        with c3:
            st.markdown('<div class="download-card"><div style="font-size:2.5rem;">📝</div><h4>TXT</h4></div>',
                       unsafe_allow_html=True)
            report = f"HealthLytics Report\n{datetime.now()}\n"
            if st.session_state.models_clf:
                for n, r in st.session_state.models_clf['results'].items():
                    report += f"\n{n}: Acc={r['accuracy']:.3f}"
            st.download_button("⬇️ Tải TXT", report.encode('utf-8-sig'),
                             f"report_{datetime.now().strftime('%Y%m%d')}.txt",
                             use_container_width=True)