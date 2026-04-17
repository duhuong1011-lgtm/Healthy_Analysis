"""
Module lưu/quản lý lịch sử phân tích của user.
"""
import json
import os
from datetime import datetime

HISTORY_DIR = 'user_data'
os.makedirs(HISTORY_DIR, exist_ok=True)


def get_user_history_file(username):
    """Lấy đường dẫn file lịch sử của user."""
    return os.path.join(HISTORY_DIR, f'{username}_history.json')


def save_analysis(username, analysis_data):
    """Lưu một phân tích vào lịch sử."""
    file_path = get_user_history_file(username)
    
    history = []
    if os.path.exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            history = json.load(f)
    
    analysis_data['id'] = len(history) + 1
    analysis_data['timestamp'] = datetime.now().isoformat()
    history.append(analysis_data)
    
    # Giới hạn 50 phân tích gần nhất
    history = history[-50:]
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, ensure_ascii=False, default=str)
    
    return analysis_data['id']


def load_history(username):
    """Đọc toàn bộ lịch sử phân tích."""
    file_path = get_user_history_file(username)
    if not os.path.exists(file_path):
        return []
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def delete_analysis(username, analysis_id):
    """Xóa một phân tích khỏi lịch sử."""
    file_path = get_user_history_file(username)
    if not os.path.exists(file_path):
        return False
    
    with open(file_path, 'r', encoding='utf-8') as f:
        history = json.load(f)
    
    history = [h for h in history if h.get('id') != analysis_id]
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, ensure_ascii=False, default=str)
    
    return True


def clear_history(username):
    """Xóa toàn bộ lịch sử."""
    file_path = get_user_history_file(username)
    if os.path.exists(file_path):
        os.remove(file_path)
    return True