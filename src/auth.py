"""
Module xác thực người dùng.
Lưu user trong file JSON với mật khẩu đã hash.
"""
import json
import os
import bcrypt
from datetime import datetime

USERS_FILE = 'users.json'


def load_users():
    """Đọc danh sách user từ file."""
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def save_users(users):
    """Lưu danh sách user vào file."""
    with open(USERS_FILE, 'w', encoding='utf-8') as f:
        json.dump(users, f, indent=2, ensure_ascii=False)


def hash_password(password):
    """Hash mật khẩu bằng bcrypt."""
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')


def verify_password(password, hashed):
    """Kiểm tra mật khẩu."""
    return bcrypt.checkpw(password.encode('utf-8'), hashed.encode('utf-8'))


def register_user(username, password, email, full_name):
    """Đăng ký user mới."""
    users = load_users()
    
    if username in users:
        return False, "Tên đăng nhập đã tồn tại"
    
    if len(username) < 3:
        return False, "Tên đăng nhập phải có ít nhất 3 ký tự"
    
    if len(password) < 6:
        return False, "Mật khẩu phải có ít nhất 6 ký tự"
    
    users[username] = {
        'password': hash_password(password),
        'email': email,
        'full_name': full_name,
        'created_at': datetime.now().isoformat(),
        'last_login': None,
        'history': []
    }
    save_users(users)
    return True, "Đăng ký thành công!"


def login_user(username, password):
    """Đăng nhập user."""
    users = load_users()
    
    if username not in users:
        return False, "Tên đăng nhập không tồn tại", None
    
    if not verify_password(password, users[username]['password']):
        return False, "Mật khẩu không đúng", None
    
    users[username]['last_login'] = datetime.now().isoformat()
    save_users(users)
    
    return True, "Đăng nhập thành công!", users[username]


def add_history(username, action, details=""):
    """Thêm vào lịch sử hành động của user."""
    users = load_users()
    if username in users:
        if 'history' not in users[username]:
            users[username]['history'] = []
        users[username]['history'].append({
            'timestamp': datetime.now().isoformat(),
            'action': action,
            'details': details
        })
        # Giới hạn 100 entry gần nhất
        users[username]['history'] = users[username]['history'][-100:]
        save_users(users)


def get_history(username):
    """Lấy lịch sử của user."""
    users = load_users()
    if username in users:
        return users[username].get('history', [])
    return []


def change_password(username, old_password, new_password):
    """Đổi mật khẩu."""
    users = load_users()
    if username not in users:
        return False, "User không tồn tại"
    if not verify_password(old_password, users[username]['password']):
        return False, "Mật khẩu cũ không đúng"
    if len(new_password) < 6:
        return False, "Mật khẩu mới phải có ít nhất 6 ký tự"
    
    users[username]['password'] = hash_password(new_password)
    save_users(users)
    return True, "Đổi mật khẩu thành công"