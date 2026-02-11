from flask import Flask, render_template, request, redirect, url_for, session, flash, send_from_directory
import os
from werkzeug.utils import secure_filename
from database import init_db, create_user, verify_user, save_prediction, get_user_predictions
from predict import predict_as

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'ankylosing_spondylitis_secret_key_2026')

UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'static/results'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.before_request
def initialize_database():
    init_db()

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        if not email or not password:
            flash('Email and password are required')
            return redirect(url_for('signup'))
        
        user_id = create_user(email, password)
        
        if user_id:
            flash('Account created successfully! Please login.')
            return redirect(url_for('login'))
        else:
            flash('Email already exists')
            return redirect(url_for('signup'))
    
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        user = verify_user(email, password)
        
        if user:
            session['user_id'] = user['id']
            session['email'] = user['email']
            return redirect(url_for('upload'))
        else:
            flash('Invalid email or password')
            return redirect(url_for('login'))
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        if 'mri_image' not in request.files:
            flash('No file uploaded')
            return redirect(url_for('upload'))
        
        file = request.files['mri_image']
        
        if file.filename == '':
            flash('No file selected')
            return redirect(url_for('upload'))
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            result = predict_as(filepath, output_dir=RESULTS_FOLDER)
            
            save_prediction(
                session['user_id'],
                filepath,
                result['as_status'],
                result['stage'],
                result['binary_confidence']
            )
            
            session['prediction_result'] = result
            session['uploaded_image'] = filepath
            
            return redirect(url_for('results'))
        else:
            flash('Invalid file type. Please upload PNG, JPG, or JPEG')
            return redirect(url_for('upload'))
    
    return render_template('upload.html')

@app.route('/results')
def results():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    if 'prediction_result' not in session:
        return redirect(url_for('upload'))
    
    result = session['prediction_result']
    uploaded_image = session['uploaded_image']
    
    return render_template('results.html', 
                         result=result, 
                         uploaded_image=uploaded_image)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8000)