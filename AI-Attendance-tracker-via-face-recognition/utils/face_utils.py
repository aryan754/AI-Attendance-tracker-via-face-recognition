"""
Face Recognition Utility Functions
Uses Vision Transformer (ViT) for face encoding
"""

import cv2
import torch
import numpy as np
import os
import pickle
from transformers import ViTImageProcessor, ViTModel
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity

# Directory paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACES_DIR = os.path.join(BASE_DIR, 'data', 'faces')
ENCODINGS_FILE = os.path.join(BASE_DIR, 'data', 'face_encodings.pkl')

# Global model variables (loaded once)
_processor = None
_model = None

def ensure_directories():
    """Create necessary directories if they don't exist"""
    os.makedirs(FACES_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(ENCODINGS_FILE), exist_ok=True)

def load_vit_model():
    """Load ViT model and processor (cached globally)"""
    global _processor, _model
    
    if _processor is None or _model is None:
        print("🔥 Loading ViT model... (this may take a moment)")
        _processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
        _model = ViTModel.from_pretrained("google/vit-base-patch16-224")
        _model.eval()  # Set to evaluation mode
        print("✅ ViT model loaded successfully!")
    
    return _processor, _model

def detect_faces_in_image(image):
    """
    Detect faces in an image using OpenCV Haar Cascade
    
    Args:
        image: numpy array (BGR format from OpenCV)
    
    Returns:
        face_locations: list of tuples (x, y, w, h)
    """
    # Load Haar Cascade classifier
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(80, 80)
    )
    
    # Convert to list of tuples
    return [(x, y, w, h) for (x, y, w, h) in faces]

def encode_face(image, face_location=None):
    """
    Generate 768-dimensional face encoding using ViT
    
    Args:
        image: numpy array (BGR format)
        face_location: optional tuple (x, y, w, h)
    
    Returns:
        encoding: 768-d numpy array, or None if no face found
    """
    processor, model = load_vit_model()
    
    try:
        # If face location provided, crop to face region
        if face_location:
            x, y, w, h = face_location
            face_img = image[y:y+h, x:x+w]
        else:
            face_img = image
        
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        
        # Resize to 224x224 (ViT input size)
        rgb_image = cv2.resize(rgb_image, (224, 224))
        
        # Convert to PIL Image
        pil_image = Image.fromarray(rgb_image)
        
        # Process image
        inputs = processor(images=pil_image, return_tensors="pt")
        
        # Get embedding
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Extract CLS token embedding (768-d)
        embedding = outputs.last_hidden_state[:, 0, :].numpy().flatten()
        
        return embedding
    except Exception as e:
        print(f"Error encoding face: {e}")
        return None

def save_face_data(name, roll_no, image, encoding):
    """
    Save face image and encoding to disk
    
    Args:
        name: student name
        roll_no: student roll number
        image: face image (numpy array)
        encoding: 768-d face encoding
    
    Returns:
        success: boolean
    """
    try:
        ensure_directories()
        
        # Save image as <roll_no>.jpg
        image_path = os.path.join(FACES_DIR, f'{roll_no}.jpg')
        cv2.imwrite(image_path, image)
        
        # Load existing encodings or create new dict
        if os.path.exists(ENCODINGS_FILE):
            with open(ENCODINGS_FILE, 'rb') as f:
                encodings_dict = pickle.load(f)
        else:
            encodings_dict = {}
        
        # Add new encoding
        encodings_dict[roll_no] = {
            'name': name,
            'encoding': encoding,
            'image_path': image_path
        }
        
        # Save updated encodings
        with open(ENCODINGS_FILE, 'wb') as f:
            pickle.dump(encodings_dict, f)
        
        print(f"✅ Saved face data for {name} (Roll: {roll_no})")
        return True
    except Exception as e:
        print(f"❌ Error saving face data: {e}")
        return False

def load_known_faces():
    """
    Load all known face encodings from disk
    
    Returns:
        encodings_dict: dictionary {roll_no: {'name': name, 'encoding': encoding, 'image_path': path}}
    """
    ensure_directories()
    
    if os.path.exists(ENCODINGS_FILE):
        try:
            with open(ENCODINGS_FILE, 'rb') as f:
                encodings = pickle.load(f)
            print(f"📚 Loaded {len(encodings)} known face(s)")
            return encodings
        except Exception as e:
            print(f"⚠️ Error loading encodings: {e}")
            return {}
    return {}

def compare_faces(known_encodings, face_encoding, tolerance=0.85):
    """
    Compare a face encoding with known encodings using cosine similarity
    
    Args:
        known_encodings: dict of {roll_no: {'name': name, 'encoding': encoding}}
        face_encoding: 768-d numpy array to compare
        tolerance: similarity threshold (0.85 = 85% similarity required)
    
    Returns:
        match: tuple (roll_no, name, similarity) or None if no match
    """
    if not known_encodings:
        return None
    
    best_match = None
    max_similarity = 0.0
    
    for roll_no, data in known_encodings.items():
        known_encoding = data['encoding']
        
        # Calculate cosine similarity (higher is better match)
        # Reshape for sklearn
        face_enc_reshaped = face_encoding.reshape(1, -1)
        known_enc_reshaped = known_encoding.reshape(1, -1)
        
        similarity = cosine_similarity(face_enc_reshaped, known_enc_reshaped)[0][0]
        
        if similarity >= tolerance and similarity > max_similarity:
            max_similarity = similarity
            best_match = (roll_no, data['name'], similarity)
    
    return best_match

def draw_face_box(image, face_location, label="", color=(0, 255, 0)):
    """
    Draw bounding box around detected face
    
    Args:
        image: numpy array
        face_location: tuple (x, y, w, h)
        label: text to display
        color: BGR color tuple
    
    Returns:
        image: image with box drawn
    """
    x, y, w, h = face_location
    
    # Draw rectangle
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
    
    # Draw label
    if label:
        # Background for text
        cv2.rectangle(image, (x, y - 25), (x + w, y), color, cv2.FILLED)
        # Text
        cv2.putText(image, label, (x + 6, y - 6), 
                   cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
    
    return image

def validate_single_face(image):
    """
    Validate that exactly one face is present in image
    
    Args:
        image: numpy array
    
    Returns:
        (success, message, face_location)
    """
    face_locations = detect_faces_in_image(image)
    
    if len(face_locations) == 0:
        return False, "No face detected! Please position your face clearly in front of the camera.", None
    elif len(face_locations) > 1:
        return False, f"Multiple faces detected ({len(face_locations)})! Please ensure only one person is visible.", None
    else:
        return True, "Face detected successfully!", face_locations[0]
