from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime

db = SQLAlchemy()

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    videos = db.relationship('Video', backref='user', lazy=True)

class Video(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    filename = db.Column(db.String(255), nullable=False)
    original_filename = db.Column(db.String(255), nullable=False)
    file_path = db.Column(db.String(500), nullable=False)
    result_video_path = db.Column(db.String(500))
    
    predicted_type = db.Column(db.String(50))
    confidence = db.Column(db.Float)
    
    frame_count = db.Column(db.Integer)
    duration = db.Column(db.Float)
    
    processed = db.Column(db.Boolean, default=False)
    processing_status = db.Column(db.String(50), default='pending')
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    processed_at = db.Column(db.DateTime)
    
    reports = db.relationship('Report', backref='video', lazy=True)

class Report(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    video_id = db.Column(db.Integer, db.ForeignKey('video.id'), nullable=False)
    report_type = db.Column(db.String(50), default='full')
    
    # Store correction data as JSON
    corrections_data = db.Column(db.Text)
    
    # Summary statistics
    total_issues = db.Column(db.Integer, default=0)
    issue_frames = db.Column(db.Text)  # JSON list of frame numbers
    overall_status = db.Column(db.String(20), default='pending')
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # PDF report path
    pdf_path = db.Column(db.String(500))