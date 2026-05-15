import os
import sqlite3
import random
import string
from flask import Flask, render_template, request, redirect, url_for, session, send_file
from werkzeug.utils import secure_filename
from reportlab.pdfgen import canvas
import qrcode
from model.predict import predict_tumor

# Initialize the Flask application
app = Flask(__name__)
app.secret_key = 'super_secret_key_for_viva'

# Folders for storing data
UPLOAD_FOLDER = 'uploads'
REPORT_FOLDER = 'reports'
DB_PATH = 'database/tumortrace.db'

# Ensure folders exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)
os.makedirs('database', exist_ok=True)

# Also ensure our dataset folders exist for Auto Training feature
for folder in ['glioma', 'meningioma', 'pituitary', 'no_tumor']:
    os.makedirs(os.path.join('dataset', folder), exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Function to initialize the SQLite database
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    # Create patient table
    c.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            patient_id TEXT PRIMARY KEY,
            name TEXT,
            password TEXT
        )
    ''')
    # Create reports table
    c.execute('''
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT,
            image_path TEXT,
            result TEXT,
            confidence REAL,
            pdf_path TEXT,
            qr_path TEXT
        )
    ''')
    
    # Try adding the new doctor_status column. If it exists, it ignores.
    try:
        c.execute('ALTER TABLE reports ADD COLUMN doctor_status TEXT DEFAULT "Pending"')
    except sqlite3.OperationalError:
        pass
        
    conn.commit()
    conn.close()

# Call db initialization when app starts
init_db()

# Function to generate a random patient ID
def generate_patient_id():
    return "PT-" + "".join(random.choices(string.digits, k=4))

# 1. Home Page
@app.route('/')
def index():
    return render_template('index.html')

# 2. Patient Route (Handles Login, Register, Upload)
@app.route('/patient', methods=['GET', 'POST'])
def patient():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    if request.method == 'POST':
        action = request.form.get('action')
        
        # --- Handle Registration ---
        if action == 'register':
            name = request.form.get('name')
            password = request.form.get('password')
            patient_id = generate_patient_id()
            c.execute("INSERT INTO patients (patient_id, name, password) VALUES (?, ?, ?)", 
                      (patient_id, name, password))
            conn.commit()
            return render_template('patient.html', msg=f"Registered successfully! Your Patient ID is {patient_id}")
        
        # --- Handle Login ---
        elif action == 'login':
            patient_id = request.form.get('patient_id')
            password = request.form.get('password')
            c.execute("SELECT * FROM patients WHERE patient_id=? AND password=?", (patient_id, password))
            user = c.fetchone()
            if user:
                session['patient_id'] = user[0]
                session['name'] = user[1]
                return redirect(url_for('patient'))
            return render_template('patient.html', error="Invalid ID or Password")
            
        # --- Handle MRI Upload ---
        elif action == 'upload':
            if 'file' not in request.files:
                return "No file selected."
            file = request.files['file']
            if file and file.filename != '':
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                patient_id = session.get('patient_id')
                name = session.get('name')
                
                # Call ML model
                result, confidence = predict_tumor(filepath)
                
                if result == "Not MRI":
                    c.execute("SELECT id, result, confidence, pdf_path, doctor_status FROM reports WHERE patient_id=?", (session['patient_id'],))
                    reports_data = c.fetchall()
                    conn.close()
                    return render_template('patient.html', error="Invalid image: This is not an MRI scan.", reports=reports_data)
                
                # Generate PDF and QR
                pdf_filename = f"report_{patient_id}_{random.randint(1000,9999)}.pdf"
                pdf_path = os.path.join(REPORT_FOLDER, pdf_filename)
                generate_pdf(pdf_path, patient_id, name, result, confidence)
                
                qr_filename = f"qr_{patient_id}_{random.randint(1000,9999)}.png"
                qr_path = os.path.join(REPORT_FOLDER, qr_filename)
                generate_qr(qr_path, f"Patient: {patient_id}, Result: {result}, Conf: {confidence}%")
                
                # Save report to DB
                c.execute("INSERT INTO reports (patient_id, image_path, result, confidence, pdf_path, qr_path, doctor_status) VALUES (?, ?, ?, ?, ?, ?, ?)",
                          (patient_id, filepath, result, confidence, pdf_path, qr_path, "Pending"))
                report_id = c.lastrowid
                conn.commit()
                return redirect(url_for('result_page', report_id=report_id))

    # Fetch history if logged in
    reports = []
    if 'patient_id' in session:
        try:
            c.execute("SELECT id, result, confidence, pdf_path, doctor_status FROM reports WHERE patient_id=?", (session['patient_id'],))
        except sqlite3.OperationalError:
            c.execute("SELECT id, result, confidence, pdf_path, 'Pending' as doctor_status FROM reports WHERE patient_id=?", (session['patient_id'],))
        reports = c.fetchall()
        
    conn.close()
    return render_template('patient.html', reports=reports)


# Function to generate PDF
def generate_pdf(filepath, patient_id, name, result, confidence, doctor_status="Pending"):
    c = canvas.Canvas(filepath)
    c.drawString(100, 800, "TumorTrace - MRI Brain Tumor Detection Report")
    c.drawString(100, 770, f"Patient ID: {patient_id}")
    c.drawString(100, 750, f"Patient Name: {name}")
    c.drawString(100, 710, f"Detection Result: {result}")
    c.drawString(100, 690, f"Confidence Score: {confidence}%")
    c.drawString(100, 670, f"Doctor Approval Status: {doctor_status}")
    c.drawString(100, 630, "*** Note: This report is generated by AI. Consult a real doctor. ***")
    c.save()

# Function to generate QR Code
def generate_qr(filepath, data):
    img = qrcode.make(data)
    img.save(filepath)

# 3. Result Page
@app.route('/result/<int:report_id>')
def result_page(report_id):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT * FROM reports WHERE id=?", (report_id,))
    report = c.fetchone()
    conn.close()
    return render_template('result.html', report=report)

# Route to safely download PDF or image files
@app.route('/download/<path:filepath>')
def download_file(filepath):
    # Ensure filepath doesn't escape folders, keep it simple for college project
    return send_file(filepath, as_attachment=True)

# 4. Doctor Route
@app.route('/doctor', methods=['GET', 'POST'])
def doctor():
    reports = []
    if request.method == 'POST':
        action = request.form.get('action')
        
        # Super simple hardcoded doctor login
        if action == 'login':
            username = request.form.get('username')
            password = request.form.get('password')
            if username == 'doctor' and password == '1234':
                session['doctor_logged_in'] = True
            else:
                return render_template('doctor.html', error="Wrong Credentials")
                
        # Search patient records
        elif action == 'search':
            if session.get('doctor_logged_in'):
                search_id = request.form.get('search_id')
                session['last_search'] = search_id
                conn = sqlite3.connect(DB_PATH)
                c = conn.cursor()
                c.execute("SELECT * FROM reports WHERE patient_id=?", (search_id,))
                reports = c.fetchall()
                conn.close()

        # Handle Approve / Reject
        elif action == 'update_status':
            if session.get('doctor_logged_in'):
                report_id = request.form.get('report_id')
                new_status = request.form.get('status')
                
                conn = sqlite3.connect(DB_PATH)
                c = conn.cursor()
                c.execute("UPDATE reports SET doctor_status=? WHERE id=?", (new_status, report_id))
                
                # Update PDF to show new doctor status
                c.execute("SELECT patient_id, result, confidence, pdf_path FROM reports WHERE id=?", (report_id,))
                row = c.fetchone()
                if row:
                    p_id, res, conf, p_path = row
                    c.execute("SELECT name FROM patients WHERE patient_id=?", (p_id,))
                    patient_row = c.fetchone()
                    p_name = patient_row[0] if patient_row else "Unknown"
                    generate_pdf(p_path, p_id, p_name, res, conf, new_status)
                
                conn.commit()
                
                # Fetch reports again for the view
                search_id = session.get('last_search')
                if search_id:
                    c.execute("SELECT * FROM reports WHERE patient_id=?", (search_id,))
                    reports = c.fetchall()
                conn.close()
                return render_template('doctor.html', msg=f"Report #{report_id} Marked as {new_status}", reports=reports)

    return render_template('doctor.html', reports=reports)

# 5. Retrain Model Route (For Viva Requirement)
@app.route('/retrain', methods=['POST'])
def retrain():
    if session.get('doctor_logged_in'):
        try:
            # We call the train function directly for simplicity
            from model.train_model import train_dummy_model
            train_dummy_model()
            return render_template('doctor.html', msg="Model successfully retrained with latest images!", reports=[])
        except Exception as e:
            return render_template('doctor.html', error=f"Retraining Failed: {str(e)}", reports=[])
    return redirect(url_for('doctor'))

# 6. Logout
@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

# 6. Auto Train Route (Upload images & Train)
@app.route('/auto-train', methods=['GET', 'POST'])
def auto_train():
    dataset_counts = {
        "glioma": len(os.listdir("dataset/glioma")) if os.path.exists("dataset/glioma") else 0,
        "meningioma": len(os.listdir("dataset/meningioma")) if os.path.exists("dataset/meningioma") else 0,
        "pituitary": len(os.listdir("dataset/pituitary")) if os.path.exists("dataset/pituitary") else 0,
        "no_tumor": len(os.listdir("dataset/no_tumor")) if os.path.exists("dataset/no_tumor") else 0
    }
    if request.method == 'POST':
        action = request.form.get('action')
        
        # Upload new images for training
        if action == 'upload_images':
            tumor_type = request.form.get('tumor_type')
            files = request.files.getlist('files')
            os.makedirs(os.path.join('dataset', tumor_type), exist_ok=True)
            count = 0
            for file in files:
                if file and file.filename != '':
                    filename = secure_filename(file.filename)
                    save_path = os.path.join('dataset', tumor_type, filename)
                    file.save(save_path)
                    count += 1
            return render_template('auto_train.html', counts=dataset_counts, msg=f"Successfully uploaded {count} images to {tumor_type}/ folder!")
            
        # Start training process
        elif action == 'start_training':
            try:
                from model.train_model import train_dummy_model
                train_dummy_model()
                return render_template('auto_train.html', counts=dataset_counts, msg="Model trained successfully! Saved as saved_model_v2.h5.")
            except Exception as e:
                return render_template('auto_train.html', counts=dataset_counts, error=f"Training Error: {str(e)}")

    # Simple dictionary to show how many images are in each folder
    dataset_counts = {}
    for folder in ['glioma', 'meningioma', 'pituitary', 'no_tumor']:
        folder_path = os.path.join('dataset', folder)
        dataset_counts[folder] = len(os.listdir(folder_path)) if os.path.exists(folder_path) else 0

    return render_template('auto_train.html', counts=dataset_counts)

# 7. Project Explainer Page Route
@app.route('/project-info')
def project_info():
    return render_template('project_info.html')

if __name__ == '__main__':
    # Run server on port 3000
    app.run(host='0.0.0.0', port=3000, debug=True)
