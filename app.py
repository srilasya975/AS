from flask import Flask, render_template, request, redirect, url_for, session, flash, send_from_directory
import os
import json
import uuid
from werkzeug.utils import secure_filename
from database import init_db, create_user, verify_user, save_prediction, get_prediction, get_user_predictions
from predict import predict_as
from model_loader import get_segmentation_models, get_classifier_models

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
            
            seg_models = request.form.getlist('seg_models')
            clf_models = request.form.getlist('clf_models')
            
            if not seg_models:
                seg_models = ['attention_unet']
            if not clf_models:
                clf_models = ['cnn_classifier']
            
            # Generate UUID for this run
            run_id = str(uuid.uuid4())
            
            result = predict_as(filepath, run_id, seg_models=seg_models, clf_models=clf_models, output_dir=RESULTS_FOLDER)
            
            model_results_json = json.dumps({
                'segmentation_results': result['segmentation_results'],
                'classifier_results': result['classifier_results'],
            })
            
            # Extract primary model results for top-level columns
            primary_seg = result['segmentation_results'].get(seg_models[0], {})
            primary_clf = result['classifier_results'].get(clf_models[0], {})

            prediction_id = save_prediction(
                session['user_id'],
                filepath,
                result['as_status'],
                result['stage'],
                result['binary_confidence'],
                stage_confidence=result['stage_confidence'],
                segmentation_mask=primary_seg.get('mask'),
                segmentation_overlay=primary_seg.get('overlay'),
                gradcam_overlay=primary_clf.get('gradcam'),
                model_results=model_results_json,
                uuid_str=run_id
            )
            
            return redirect(url_for('results', uuid=prediction_id))
        else:
            flash('Invalid file type. Please upload PNG, JPG, or JPEG')
            return redirect(url_for('upload'))
    
    seg_models = get_segmentation_models()
    clf_models = get_classifier_models()
    return render_template('upload.html', seg_models=seg_models, clf_models=clf_models)

@app.route('/history')
def history():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    predictions = get_user_predictions(session['user_id'])
    return render_template('history.html', predictions=predictions)

@app.route('/results/<uuid>')
def results(uuid):
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    prediction = get_prediction(uuid)
    
    if not prediction or prediction['user_id'] != session['user_id']:
        return redirect(url_for('upload'))
    
    model_results = {}
    if prediction.get('model_results'):
        model_results = json.loads(prediction['model_results'])
    
    # Render with proper objects
    return render_template('results.html', prediction=prediction, model_results=model_results)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8000)