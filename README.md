# TumorTrace - MRI Brain Tumor Detection System

## 🎓 College Project - 1st Year B.Tech CSE

TumorTrace is a simple, beginner-friendly Machine Learning web application designed to help diagnose brain tumors from MRI scans using a Convolutional Neural Network (MobileNetV2 transfer learning). 

This project uses **Python** primarily, avoiding complex JS frameworks (No React!), to keep the learning curve minimal and Viva-friendly.

## 🛠️ Tech Stack
- **Frontend**: HTML5, CSS3, Jinja2 Templates (Rendered by Flask)
- **Backend**: Python 3, Flask Web Framework
- **Database**: SQLite (built-in Python, no server needed)
- **Machine Learning**: TensorFlow & Keras
- **Other Utilities**: 
  - `ReportLab` for generating PDF medical reports.
  - `qrcode` for generating Quick Response codes for reports.

## 📂 Project Structure Explained
- `app.py`: The brain of the web app. Handles routing, sessions, database connections, and coordinates ML predictions.
- `model/train_model.py`: Script to train the MobileNetV2 model on MRI images.
- `model/predict.py`: Script used by `app.py` to load the trained model and predict logic.
- `templates/`: HTML files with Jinja2 syntax to show UI dynamically.
- `static/style.css`: Clean, beginner-friendly CSS to make the app look nice.
- `database/`: Automatically created folder holding `tumortrace.db`.
- `uploads/ & reports/`: Automatically created folders holding user MRI uploads and PDFs respectively.

## 🚀 How to Run Locally

1. **Install Python**: Ensure you have Python 3 installed.
2. **Setup Environment**: Open terminal/CMD in this folder.
   *(Optional but recommended: `python -m venv venv` and activate it)*
3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Train Model (Optional)**: 
   If you want to create the `.h5` model file, run:
   ```bash
   python model/train_model.py
   ```
   *(Note: The app will simulate results automatically if you skip this step!)*
5. **Start Flask Server**:
   ```bash
   python app.py
   ```
6. **Open Browser**: Go to `http://localhost:3000` (or the IP listed in your terminal).

## 🩺 Features Done:
✔️ Patient Registration & Login
✔️ Doctor Portal with Patient Search
✔️ MRI Image Upload
✔️ TensorFlow ML prediction logic (or safe fallback Simulation)
✔️ Real-time PDF Report Generation
✔️ QR Code Generation
✔️ SQLite Data persistence

Good luck with your Viva!
