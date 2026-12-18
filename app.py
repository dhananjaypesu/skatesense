import os
import json
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_file
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from werkzeug.utils import secure_filename
from datetime import datetime
import threading
import time
import numpy as np
from config import Config
from models import db, User, Video, Report
from utils import SkatingAnalyzer, hash_password, verify_password, allowed_file

# Initialize Flask app
app = Flask(__name__)
app.config.from_object(Config)

# ============================================================
# ENSURE DIRECTORIES EXIST - FIX FOR DATABASE ERROR
# ============================================================

# Create instance directory for SQLite database
instance_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'instance')
if not os.path.exists(instance_dir):
    os.makedirs(instance_dir, exist_ok=True)
    print(f"Created instance directory: {instance_dir}")

# Ensure upload folder exists
upload_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), app.config['UPLOAD_FOLDER'])
if not os.path.exists(upload_dir):
    os.makedirs(upload_dir, exist_ok=True)
    print(f"Created upload directory: {upload_dir}")

# Ensure model_files directory exists
model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model_files')
if not os.path.exists(model_dir):
    os.makedirs(model_dir, exist_ok=True)
    print(f"Created model_files directory: {model_dir}")
    print("WARNING: Please place your model files in the model_files directory")

# ============================================================
# DATABASE URI - USE ABSOLUTE PATH
# ============================================================

# Fix database URI to use absolute path
db_path = os.path.join(instance_dir, 'skating.db')
app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{db_path.replace(os.sep, "/")}'
print(f"Database will be created at: {db_path}")

# ============================================================
# INITIALIZE EXTENSIONS
# ============================================================

# Initialize extensions
db.init_app(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Please log in to access this page.'

# Initialize analyzer
analyzer = SkatingAnalyzer(app)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ============================================================
# CONTEXT PROCESSOR
# ============================================================

@app.context_processor
def inject_now():
    return {'now': datetime.utcnow()}

# ============================================================
# ROUTES
# ============================================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        
        if user and verify_password(password, user.password_hash):
            login_user(user)
            flash('Logged in successfully!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password.', 'danger')
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        # Validation
        if not all([username, email, password]):
            flash('Please fill all required fields.', 'danger')
            return render_template('register.html')
        
        if password != confirm_password:
            flash('Passwords do not match.', 'danger')
            return render_template('register.html')
        
        if User.query.filter_by(username=username).first():
            flash('Username already exists.', 'danger')
            return render_template('register.html')
        
        if User.query.filter_by(email=email).first():
            flash('Email already registered.', 'danger')
            return render_template('register.html')
        
        # Create user
        user = User(
            username=username,
            email=email,
            password_hash=hash_password(password)
        )
        db.session.add(user)
        db.session.commit()
        
        flash('Registration successful! Please log in.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    videos = Video.query.filter_by(user_id=current_user.id).order_by(Video.created_at.desc()).all()
    return render_template('dashboard.html', videos=videos)

@app.route('/upload', methods=['POST'])
@login_required
def upload_video():
    if 'video' not in request.files:
        flash('No video file selected.', 'warning')
        return redirect(url_for('dashboard'))
    
    file = request.files['video']
    
    if file.filename == '':
        flash('No video file selected.', 'warning')
        return redirect(url_for('dashboard'))
    
    if not allowed_file(file.filename):
        flash('Invalid file format. Please upload MP4, AVI, MOV, MKV, or WEBM.', 'danger')
        return redirect(url_for('dashboard'))
    
    try:
        # Save file
        original_filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{original_filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Create video record
        video = Video(
            user_id=current_user.id,
            filename=filename,
            original_filename=original_filename,
            file_path=filepath,
            processing_status='pending'
        )
        db.session.add(video)
        db.session.commit()
        
        # Process video in background
        thread = threading.Thread(target=process_video_task, args=(video.id, filepath))
        thread.daemon = True
        thread.start()
        
        flash('Video uploaded successfully! Processing has started.', 'success')
        
    except Exception as e:
        flash(f'Error uploading video: {str(e)}', 'danger')
    
    return redirect(url_for('dashboard'))

def process_video_task(video_id, filepath):
    """Background task to process video with real-time streaming"""
    with app.app_context():
        try:
            video = Video.query.get(video_id)
            if not video:
                return
            
            video.processing_status = 'processing'
            db.session.commit()
            
            def progress_callback(progress, message):
                video.processing_status = f'processing_{progress}'
                db.session.commit()
            
            # Analyze video with streaming enabled
            result, error = analyzer.analyze_video(
                filepath, 
                progress_callback,
                stream=True  # Enable real-time streaming
            )
            
            if error:
                video.processing_status = 'failed'
                video.processed = True
                db.session.commit()
                print(f"Processing failed: {error}")
            else:
                # Update video record
                video.predicted_type = result['predicted_type']
                video.confidence = result['confidence']
                video.frame_count = result['total_frames']
                video.processed = True
                video.processed_at = datetime.utcnow()
                video.processing_status = 'completed'
                
                if result.get('result_video_path'):
                    video.result_video_path = result['result_video_path']
                
                # Create report
                report = Report(
                    video_id=video.id,
                    corrections_data=json.dumps(result['corrections_data']),
                    total_issues=result['total_issues'],
                    issue_frames=json.dumps(result['issue_frames']),
                    overall_status=result['overall_status']
                )
                db.session.add(report)
                db.session.commit()
            
        except Exception as e:
            if video:
                video.processing_status = 'failed'
                video.processed = True
                db.session.commit()
            print(f"Error processing video {video_id}: {str(e)}")

@app.route('/video/<int:video_id>')
@login_required
def view_video(video_id):
    video = Video.query.filter_by(id=video_id, user_id=current_user.id).first_or_404()
    return render_template('video_detail.html', video=video)

@app.route('/video/<int:video_id>/delete', methods=['POST'])
@login_required
def delete_video(video_id):
    video = Video.query.filter_by(id=video_id, user_id=current_user.id).first_or_404()
    
    try:
        # Delete video files
        if os.path.exists(video.file_path):
            os.remove(video.file_path)
        if video.result_video_path and os.path.exists(video.result_video_path):
            os.remove(video.result_video_path)
        
        # Delete report and video from DB
        Report.query.filter_by(video_id=video.id).delete()
        db.session.delete(video)
        db.session.commit()
        
        flash('Video deleted successfully.', 'success')
    except Exception as e:
        flash(f'Error deleting video: {str(e)}', 'danger')
    
    return redirect(url_for('dashboard'))

@app.route('/history')
@login_required
def history():
    videos = Video.query.filter_by(user_id=current_user.id).order_by(Video.created_at.desc()).all()
    return render_template('history.html', videos=videos)

@app.route('/report/<int:video_id>')
@login_required
def view_report(video_id):
    video = Video.query.filter_by(id=video_id, user_id=current_user.id).first_or_404()
    report = Report.query.filter_by(video_id=video.id).first()
    
    if not report:
        flash('Report not found for this video.', 'warning')
        return redirect(url_for('history'))
    
    # Parse data safely
    try:
        corrections = json.loads(report.corrections_data) if report.corrections_data else []
    except:
        corrections = []
    
    try:
        issue_frames = json.loads(report.issue_frames) if report.issue_frames else []
    except:
        issue_frames = []
    
    return render_template('report.html', video=video, report=report, corrections=corrections, issue_frames=issue_frames)

@app.route('/report/<int:video_id>/download')
@login_required
def download_report(video_id):
    video = Video.query.filter_by(id=video_id, user_id=current_user.id).first_or_404()
    report = Report.query.filter_by(video_id=video.id).first()
    
    if not report:
        flash('Report not found.', 'warning')
        return redirect(url_for('history'))
    
    # Parse data safely
    try:
        corrections = json.loads(report.corrections_data) if report.corrections_data else []
    except:
        corrections = []
    
    try:
        issue_frames = json.loads(report.issue_frames) if report.issue_frames else []
    except:
        issue_frames = []
    
    # Generate PDF report with ALL frames
    from reportlab.lib.pagesizes import letter, landscape
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.units import inch
    import io
    
    buffer = io.BytesIO()
    
    # Use landscape for more columns, or keep portrait with smaller font
    doc = SimpleDocTemplate(buffer, pagesize=letter, leftMargin=0.5*inch, rightMargin=0.5*inch)
    styles = getSampleStyleSheet()
    story = []
    
    # Title
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=20,
        textColor=colors.darkblue
    )
    story.append(Paragraph("Skating Analysis Report", title_style))
    story.append(Spacer(1, 0.2*inch))
    
    # Video Info
    story.append(Paragraph(f"<b>Video:</b> {video.original_filename}", styles['Normal']))
    story.append(Paragraph(f"<b>Uploaded:</b> {video.created_at.strftime('%Y-%m-%d %H:%M')}", styles['Normal']))
    story.append(Paragraph(f"<b>Processed:</b> {video.processed_at.strftime('%Y-%m-%d %H:%M') if video.processed_at else 'N/A'}", styles['Normal']))
    story.append(Spacer(1, 0.2*inch))
    
    # Results
    story.append(Paragraph("Analysis Results", styles['Heading2']))
    story.append(Paragraph(f"<b>Skating Type:</b> {video.predicted_type}", styles['Normal']))
    story.append(Paragraph(f"<b>Confidence:</b> {video.confidence * 100:.1f}%", styles['Normal']))
    story.append(Paragraph(f"<b>Total Issues:</b> {report.total_issues}", styles['Normal']))
    story.append(Paragraph(f"<b>Overall Status:</b> {report.overall_status.upper()}", styles['Normal']))
    story.append(Spacer(1, 0.2*inch))
    
    # Issue Summary
    if issue_frames and len(issue_frames) > 0:
        story.append(Paragraph("Issue Frames", styles['Heading2']))
        # Show all issue frames
        issue_text = ", ".join([str(f) for f in issue_frames])
        story.append(Paragraph(f"<b>Frames with issues ({len(issue_frames)} total):</b> {issue_text}", styles['Normal']))
        story.append(Spacer(1, 0.2*inch))
    
    # Detailed Corrections - ALL FRAMES
    if corrections and len(corrections) > 0:
        story.append(Paragraph(f"Frame-by-Frame Corrections ({len(corrections)} frames)", styles['Heading2']))
        story.append(Spacer(1, 0.1*inch))
        
        # Split frames into chunks for multiple pages
        chunk_size = 40  # Frames per page
        
        for chunk_start in range(0, len(corrections), chunk_size):
            chunk_end = min(chunk_start + chunk_size, len(corrections))
            chunk = corrections[chunk_start:chunk_end]
            
            # Create table data for this chunk
            table_data = [['Frame', 'Status', 'Angles', 'Issues']]
            
            for frame in chunk:
                frame_num = frame.get('frame', 0)
                overall_good = frame.get('overall_good', True)
                status = "✓ GOOD" if overall_good else "⚠ ISSUE"
                status_color = colors.green if overall_good else colors.red
                
                # Get angles
                angles = frame.get('angles', {})
                angle_status = frame.get('angle_status', {})
                angle_texts = []
                for name, value in angles.items():
                    if np.isfinite(value):
                        is_good = angle_status.get(name, True)
                        symbol = "✓" if is_good else "✗"
                        display_name = name.replace('_', ' ').title()
                        angle_texts.append(f"{display_name}: {value:.0f}° {symbol}")
                
                angles_text = "\n".join(angle_texts) if angle_texts else "N/A"
                
                # Get issues
                issues = frame.get('issues', [])
                issues_text = "\n".join(issues) if issues else "No issues"
                
                # Truncate if too long
                if len(issues_text) > 200:
                    issues_text = issues_text[:200] + "..."
                
                table_data.append([
                    str(frame_num),
                    status,
                    angles_text,
                    issues_text
                ])
            
            # Create table with appropriate column widths
            col_widths = [0.6*inch, 0.8*inch, 2.2*inch, 2.4*inch]
            table = Table(table_data, colWidths=col_widths, repeatRows=1)
            
            # Style the table
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 8),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 1), (-1, -1), 7),
                ('TOPPADDING', (0, 0), (-1, -1), 4),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ]))
            
            # Color rows based on status
            for i, frame in enumerate(chunk, start=1):
                if not frame.get('overall_good', True):
                    table.setStyle(TableStyle([
                        ('BACKGROUND', (0, i), (-1, i), colors.pink),
                    ]))
            
            story.append(table)
            story.append(Spacer(1, 0.1*inch))
            
            # Add page break if not the last chunk
            if chunk_end < len(corrections):
                story.append(PageBreak())
                story.append(Paragraph(f"Frame-by-Frame Corrections (continued)", styles['Heading2']))
                story.append(Spacer(1, 0.1*inch))
    
    # Build PDF
    doc.build(story)
    buffer.seek(0)
    
    return send_file(
        buffer,
        as_attachment=True,
        download_name=f"skating_report_{video.id}.pdf",
        mimetype='application/pdf'
    )

@app.route('/api/video/<int:video_id>/status')
@login_required
def video_status(video_id):
    video = Video.query.filter_by(id=video_id, user_id=current_user.id).first_or_404()
    return jsonify({
        'id': video.id,
        'status': video.processing_status,
        'processed': video.processed
    })

@app.route('/about')
def about():
    return render_template('about.html')

# ============================================================
# CREATE TABLES
# ============================================================

with app.app_context():
    # Create all tables
    db.create_all()
    print(f"Database created successfully at: {db_path}")
    
    # Create an admin account only when ADMIN_PASSWORD is set in the environment
    admin_password = os.environ.get('ADMIN_PASSWORD')
    if admin_password and not User.query.filter_by(username='admin').first():
        admin = User(
            username='admin',
            email=os.environ.get('ADMIN_EMAIL', 'admin@localhost'),
            password_hash=hash_password(admin_password)
        )
        db.session.add(admin)
        db.session.commit()
        print("Admin user created from ADMIN_PASSWORD.")

# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':
    print("\n" + "="*60)
    print("     SKATEANALYZER - Figure Skating Analysis System")
    print("="*60)
    print(f"Database: {db_path}")
    print(f"Upload folder: {upload_dir}")
    print("\nServer starting at: http://localhost:5000")
    print("="*60 + "\n")
    debug = os.environ.get('FLASK_DEBUG') == '1'
    app.run(debug=debug, host='127.0.0.1', port=5000)