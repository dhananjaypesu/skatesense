import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or os.urandom(32).hex()
    
    # Database will be set in app.py with absolute path
    SQLALCHEMY_DATABASE_URI = None  # Will be set in app.py
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    
    UPLOAD_FOLDER = os.path.join('static', 'uploads')
    MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500MB
    ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}
    
    # Model files - relative to project root
    MODEL_FILE = os.path.join('model_files', 'skating_bilstm.keras')
    LABEL_FILE = os.path.join('model_files', 'skating_label_encoder.pkl')
    SCALER_FILE = os.path.join('model_files', 'skating_scaler.pkl')
    
    # Analysis config
    SEQ_LEN = 30
    N_FEATURES = 99
    OUTPUT_VIDEO = os.path.join('static', 'uploads', 'result_')