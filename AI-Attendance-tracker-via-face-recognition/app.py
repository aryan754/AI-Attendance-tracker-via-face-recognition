"""
AI Attendance Tracker - Flask Application
Main application file with all routes
"""

from flask import Flask, render_template, request, jsonify, Response
import cv2
import base64
import numpy as np
from utils.face_utils import (
    detect_faces_in_image, encode_face, save_face_data,
    load_known_faces, compare_faces, validate_single_face, draw_face_box
)
from utils.attendance_utils import (
    mark_attendance, get_all_attendance, get_attendance_by_date,
    check_already_marked, get_attendance_stats
)
import io
from PIL import Image

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-change-this-in-production'

# Global variable to store known faces (loaded once at startup)
known_faces = {}

def load_faces_on_startup():
    """Load known faces when app starts"""
    global known_faces
    known_faces = load_known_faces()
    print(f"Loaded {len(known_faces)} known faces")

@app.route('/')
def index():
    """Home page"""
    stats = get_attendance_stats()
    return render_template('index.html', stats=stats)

@app.route('/register', methods=['GET', 'POST'])
def register():
    """Face registration page"""
    if request.method == 'GET':
        return render_template('register.html')
    
    # POST request - handle registration
    try:
        # Get form data
        name = request.form.get('name', '').strip()
        roll_no = request.form.get('roll_no', '').strip()
        image_data = request.form.get('image_data', '')
        
        # Validate inputs
        if not name or not roll_no:
            return jsonify({'success': False, 'message': 'Name and Roll Number are required!'})
        
        if not image_data:
            return jsonify({'success': False, 'message': 'No image captured!'})
        
        # Decode base64 image
        image_data = image_data.split(',')[1]  # Remove data:image/jpeg;base64, prefix
        image_bytes = base64.b64decode(image_data)
        
        # Convert to numpy array
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Validate single face
        success, message, face_location = validate_single_face(image)
        
        if not success:
            return jsonify({'success': False, 'message': message})
        
        # Generate face encoding
        encoding = encode_face(image, face_location)
        
        if encoding is None:
            return jsonify({'success': False, 'message': 'Failed to generate face encoding. Please try again.'})
        
        # Crop face region (face_location is (x, y, w, h) from Haar Cascade)
        x, y, w, h = face_location
        face_image = image[y:y+h, x:x+w]
        
        # Save face data
        if save_face_data(name, roll_no, face_image, encoding):
            # Reload known faces
            global known_faces
            known_faces = load_known_faces()
            
            return jsonify({
                'success': True,
                'message': f'Registration successful! {name} (Roll No: {roll_no}) has been registered.'
            })
        else:
            return jsonify({'success': False, 'message': 'Failed to save face data. Please try again.'})
    
    except Exception as e:
        print(f"Registration error: {e}")
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

@app.route('/mark-attendance', methods=['GET', 'POST'])
def mark_attendance_page():
    """Attendance marking page"""
    if request.method == 'GET':
        return render_template('mark_attendance.html')
    
    # POST request - recognize face and mark attendance
    try:
        image_data = request.form.get('image_data', '')
        
        if not image_data:
            return jsonify({'success': False, 'message': 'No image captured!'})
        
        # Decode base64 image
        image_data = image_data.split(',')[1]
        image_bytes = base64.b64decode(image_data)
        
        # Convert to numpy array
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Detect faces
        face_locations = detect_faces_in_image(image)
        
        if len(face_locations) == 0:
            return jsonify({'success': False, 'message': 'No face detected! Please position your face clearly.'})
        
        if len(face_locations) > 1:
            return jsonify({'success': False, 'message': 'Multiple faces detected! Please ensure only you are visible.'})
        
        # Get face encoding
        face_location = face_locations[0]
        face_encoding = encode_face(image, face_location)
        
        if face_encoding is None:
            return jsonify({'success': False, 'message': 'Failed to process face. Please try again.'})
        
        # Compare with known faces (ViT uses cosine similarity, higher is better)
        global known_faces
        match = compare_faces(known_faces, face_encoding, tolerance=0.85)
        
        if match is None:
            return jsonify({
                'success': False,
                'message': '❌ Face Not Recognized! Please register first.',
                'recognized': False
            })
        
        roll_no, name, similarity = match
        confidence = round(similarity * 100, 2)  # Cosine similarity is already 0-1
        
        # Mark attendance
        success, message = mark_attendance(roll_no, name)
        
        return jsonify({
            'success': success,
            'message': message,
            'recognized': True,
            'name': name,
            'roll_no': roll_no,
            'confidence': confidence
        })
    
    except Exception as e:
        print(f"Attendance marking error: {e}")
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

@app.route('/view-attendance')
def view_attendance():
    """View attendance records"""
    # Get filter parameters
    date_filter = request.args.get('date', None)
    
    if date_filter:
        df = get_attendance_by_date(date_filter)
    else:
        df = get_all_attendance()
    
    # Convert DataFrame to list of dictionaries
    if df.empty:
        records = []
    else:
        records = df.to_dict('records')
    
    stats = get_attendance_stats()
    
    return render_template('view_attendance.html', records=records, stats=stats, date_filter=date_filter)

@app.route('/api/check-camera')
def check_camera():
    """API endpoint to check camera availability"""
    try:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.release()
            return jsonify({'success': True, 'message': 'Camera is available'})
        else:
            return jsonify({'success': False, 'message': 'Camera not accessible'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/stats')
def api_stats():
    """API endpoint for attendance statistics"""
    stats = get_attendance_stats()
    return jsonify(stats)

if __name__ == '__main__':
    # Load known faces on startup
    load_faces_on_startup()
    
    print("="*60)
    print("🎓 AI ATTENDANCE TRACKER - STARTING")
    print("="*60)
    print(f"✅ Known faces loaded: {len(known_faces)}")
    print("🌐 Access the application at: http://127.0.0.1:5000")
    print("="*60)
    
    # Run Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)
