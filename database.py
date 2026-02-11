import sqlite3
import hashlib
from datetime import datetime
import os
import uuid

DB_PATH = os.environ.get('DATABASE_PATH', 'ankylosing_spondylitis.db')

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uuid TEXT UNIQUE,
            user_id INTEGER NOT NULL,
            image_path TEXT NOT NULL,
            as_status TEXT NOT NULL,
            stage TEXT NOT NULL,
            confidence REAL,
            stage_confidence REAL,
            segmentation_mask TEXT,
            gradcam_overlay TEXT,
            segmentation_overlay TEXT,
            model_results TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')

    new_columns = [
        ('uuid', 'TEXT'),
        ('stage_confidence', 'REAL'),
        ('segmentation_mask', 'TEXT'),
        ('gradcam_overlay', 'TEXT'),
        ('segmentation_overlay', 'TEXT'),
        ('model_results', 'TEXT'),
    ]
    for col_name, col_type in new_columns:
        try:
            cursor.execute(f'ALTER TABLE predictions ADD COLUMN {col_name} {col_type}')
        except sqlite3.OperationalError:
            pass
    
    conn.commit()
    conn.close()

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def create_user(email, password):
    conn = get_db_connection()
    cursor = conn.cursor()
    
    hashed_password = hash_password(password)
    
    try:
        cursor.execute('INSERT INTO users (email, password) VALUES (?, ?)', 
                      (email, hashed_password))
        conn.commit()
        user_id = cursor.lastrowid
        conn.close()
        return user_id
    except sqlite3.IntegrityError:
        conn.close()
        return None

def verify_user(email, password):
    conn = get_db_connection()
    cursor = conn.cursor()
    
    hashed_password = hash_password(password)
    
    cursor.execute('SELECT * FROM users WHERE email = ? AND password = ?', 
                  (email, hashed_password))
    user = cursor.fetchone()
    conn.close()
    
    return dict(user) if user else None

def save_prediction(user_id, image_path, as_status, stage, confidence, 
                   stage_confidence=None, segmentation_mask=None, 
                   gradcam_overlay=None, segmentation_overlay=None,
                   model_results=None, uuid_str=None):
    conn = get_db_connection()
    cursor = conn.cursor()
    
    if uuid_str:
        prediction_uuid = uuid_str
    else:
        prediction_uuid = uuid.uuid4().hex
    
    cursor.execute('''
        INSERT INTO predictions 
        (uuid, user_id, image_path, as_status, stage, confidence, stage_confidence,
         segmentation_mask, gradcam_overlay, segmentation_overlay, model_results)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (prediction_uuid, user_id, image_path, as_status, stage, confidence,
          stage_confidence, segmentation_mask, gradcam_overlay, segmentation_overlay,
          model_results))
    
    conn.commit()
    conn.close()
    
    return prediction_uuid

def get_prediction(prediction_uuid):
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('SELECT * FROM predictions WHERE uuid = ?', (prediction_uuid,))
    prediction = cursor.fetchone()
    conn.close()
    
    return dict(prediction) if prediction else None

def get_user_predictions(user_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT * FROM predictions 
        WHERE user_id = ? 
        ORDER BY timestamp DESC
    ''', (user_id,))
    
    predictions = cursor.fetchall()
    conn.close()
    
    return [dict(pred) for pred in predictions]