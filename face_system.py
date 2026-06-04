"""
COMPLETE FACE DETECTION & RECOGNITION SYSTEM
============================================
Single script with all functionalities:
- Face Detection (Haar Cascades & DNN)
- Face Registration
- Real-time Recognition
- Image Recognition
"""

import cv2
import face_recognition
import numpy as np
import pickle
import os
import time
import argparse
from pathlib import Path
from datetime import datetime

# ============================================
# STEP 1: CONFIGURATION & SETUP
# ============================================

class Config:
    """Configuration settings for the face recognition system"""
    
    # Base directory setup
    BASE_DIR = Path(__file__).parent
    KNOWN_FACES_DIR = BASE_DIR / "known_faces"
    MODELS_DIR = BASE_DIR / "models"
    
    # Create directories if they don't exist
    KNOWN_FACES_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    
    # Detection settings
    FACE_MATCH_TOLERANCE = 0.6  # Lower = stricter matching (0.0-1.0)
    MIN_FACE_SIZE = (30, 30)
    DNN_CONFIDENCE = 0.5  # Minimum confidence for DNN detection
    
    # Display settings
    KNOWN_COLOR = (0, 255, 0)  # Green for known faces
    UNKNOWN_COLOR = (0, 0, 255)  # Red for unknown faces
    TEXT_COLOR = (255, 255, 255)  # White text
    BOX_THICKNESS = 2
    
    # File for storing face encodings
    ENCODINGS_FILE = "face_encodings.pkl"
    
    # Camera settings
    CAMERA_INDEX = 0  # Default camera
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480
    FPS_DISPLAY_INTERVAL = 30  # Update FPS every 30 frames

# ============================================
# STEP 2: FACE DETECTION MODULE
# ============================================

class FaceDetector:
    """
    Face detection using two methods:
    1. Haar Cascades (fast, good for real-time)
    2. DNN (more accurate, slower)
    """
    
    def __init__(self, method='haar'):
        """
        Initialize the face detector
        
        Args:
            method: 'haar' for Haar cascades or 'dnn' for deep learning
        """
        self.method = method
        
        if method == 'haar':
            # Load Haar cascade classifier (comes with OpenCV)
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.detector = cv2.CascadeClassifier(cascade_path)
            print("✓ Haar Cascade detector initialized")
            
        elif method == 'dnn':
            # Load DNN-based face detector
            self.prototxt = str(Config.MODELS_DIR / "deploy.prototxt")
            self.caffemodel = str(Config.MODELS_DIR / "res10_300x300_ssd_iter_140000.caffemodel")
            
            if not (os.path.exists(self.prototxt) and os.path.exists(self.caffemodel)):
                print("⚠ DNN models not found. Downloading...")
                self._download_dnn_models()
            
            self.detector = cv2.dnn.readNetFromCaffe(self.prototxt, self.caffemodel)
            print("✓ DNN detector initialized")
    
    def _download_dnn_models(self):
        """Download required DNN model files"""
        import urllib.request
        
        urls = {
            self.prototxt: "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
            self.caffemodel: "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
        }
        
        for filepath, url in urls.items():
            print(f"Downloading {os.path.basename(filepath)}...")
            urllib.request.urlretrieve(url, filepath)
            print(f"✓ Downloaded {os.path.basename(filepath)}")
    
    def detect_haar(self, image):
        """
        Detect faces using Haar cascades
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            List of face locations as (x, y, w, h)
        """
        # Convert to grayscale for Haar detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces with optimized parameters
        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.1,  # Scale reduction at each image scale
            minNeighbors=5,   # Minimum neighbors for a detection
            minSize=Config.MIN_FACE_SIZE,
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        # Convert to list of tuples
        face_locations = [(x, y, w, h) for (x, y, w, h) in faces]
        return face_locations
    
    def detect_dnn(self, image):
        """
        Detect faces using OpenCV DNN
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            List of face locations as (x, y, w, h)
        """
        h, w = image.shape[:2]
        
        # Create blob from image
        blob = cv2.dnn.blobFromImage(
            cv2.resize(image, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0)  # Mean subtraction values
        )
        
        # Forward pass through network
        self.detector.setInput(blob)
        detections = self.detector.forward()
        
        face_locations = []
        
        # Process detections
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > Config.DNN_CONFIDENCE:
                # Get bounding box coordinates
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                
                # Ensure coordinates are within image bounds
                startX = max(0, startX)
                startY = max(0, startY)
                endX = min(w, endX)
                endY = min(h, endY)
                
                # Convert to (x, y, w, h) format
                face_locations.append((
                    startX,
                    startY,
                    endX - startX,
                    endY - startY
                ))
        
        return face_locations
    
    def detect_faces(self, image):
        """
        Main face detection method
        
        Args:
            image: Input image
            
        Returns:
            List of face locations as (x, y, w, h)
        """
        if self.method == 'haar':
            return self.detect_haar(image)
        elif self.method == 'dnn':
            return self.detect_dnn(image)
        else:
            raise ValueError(f"Unknown detection method: {self.method}")

# ============================================
# STEP 3: FACE RECOGNITION MODULE
# ============================================

class FaceRecognizer:
    """
    Face recognition using face embeddings
    """
    
    def __init__(self):
        """Initialize the face recognizer"""
        self.known_face_encodings = []  # Face embeddings
        self.known_face_names = []      # Person names
        
        # Load existing encodings
        self.load_encodings()
        
        if self.known_face_names:
            print(f"✓ Loaded {len(self.known_face_names)} registered people: {', '.join(self.known_face_names)}")
        else:
            print("⚠ No faces registered yet")
    
    def register_face(self, name, image):
        """
        Register a new person's face
        
        Args:
            name: Person's name
            image: Image containing the person's face
            
        Returns:
            bool: True if registration successful
        """
        # Convert BGR to RGB (face_recognition uses RGB)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Detect face locations
        face_locations = face_recognition.face_locations(rgb_image)
        
        if not face_locations:
            print("❌ No face detected in the image")
            return False
        
        # Get face encodings (embeddings)
        face_encodings = face_recognition.face_encodings(rgb_image, face_locations)
        
        if not face_encodings:
            print("❌ Could not encode face")
            return False
        
        # Add the first face found
        self.known_face_encodings.append(face_encodings[0])
        self.known_face_names.append(name)
        
        # Save to disk
        self.save_encodings()
        
        # Save face image for reference
        person_dir = Config.KNOWN_FACES_DIR / name
        person_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        image_path = person_dir / f"{name}_{timestamp}.jpg"
        cv2.imwrite(str(image_path), image)
        
        print(f"✓ Successfully registered {name}")
        return True
    
    def recognize_faces(self, image, face_locations):
        """
        Recognize faces in an image
        
        Args:
            image: Input image (BGR format)
            face_locations: List of detected face locations
            
        Returns:
            List of (name, confidence) tuples
        """
        if not self.known_face_encodings:
            return [("Unknown", 0.0)] * len(face_locations)
        
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Convert face locations to face_recognition format
        # Our format: (x, y, w, h)
        # face_recognition format: (top, right, bottom, left)
        face_locations_rgb = [
            (y, x + w, y + h, x) for (x, y, w, h) in face_locations
        ]
        
        # Get face encodings for detected faces
        face_encodings = face_recognition.face_encodings(rgb_image, face_locations_rgb)
        
        results = []
        
        for face_encoding in face_encodings:
            # Compare with known faces
            matches = face_recognition.compare_faces(
                self.known_face_encodings,
                face_encoding,
                tolerance=Config.FACE_MATCH_TOLERANCE
            )
            
            name = "Unknown"
            confidence = 0.0
            
            if True in matches:
                # Find the best match
                face_distances = face_recognition.face_distance(
                    self.known_face_encodings,
                    face_encoding
                )
                best_match_index = np.argmin(face_distances)
                
                if matches[best_match_index]:
                    name = self.known_face_names[best_match_index]
                    confidence = 1 - face_distances[best_match_index]
            
            results.append((name, confidence))
        
        return results
    
    def save_encodings(self):
        """Save face encodings to disk"""
        data = {
            'encodings': self.known_face_encodings,
            'names': self.known_face_names
        }
        with open(Config.ENCODINGS_FILE, 'wb') as f:
            pickle.dump(data, f)
    
    def load_encodings(self):
        """Load face encodings from disk"""
        if os.path.exists(Config.ENCODINGS_FILE):
            try:
                with open(Config.ENCODINGS_FILE, 'rb') as f:
                    data = pickle.load(f)
                    self.known_face_encodings = data['encodings']
                    self.known_face_names = data['names']
            except Exception as e:
                print(f"⚠ Error loading encodings: {e}")
                self.known_face_encodings = []
                self.known_face_names = []
    
    def get_registered_people(self):
        """Get list of registered people"""
        return self.known_face_names.copy()

# ============================================
# STEP 4: VISUALIZATION MODULE
# ============================================

class Visualizer:
    """Handle drawing and display functions"""
    
    @staticmethod
    def draw_results(image, face_locations, recognition_results):
        """
        Draw bounding boxes and labels on the image
        
        Args:
            image: Input image
            face_locations: List of face locations
            recognition_results: List of (name, confidence) tuples
            
        Returns:
            Image with drawings
        """
        result_image = image.copy()
        
        for (x, y, w, h), (name, confidence) in zip(face_locations, recognition_results):
            # Choose color based on recognition
            if name == "Unknown":
                color = Config.UNKNOWN_COLOR
                label = name
            else:
                color = Config.KNOWN_COLOR
                label = f"{name} ({confidence:.2%})"
            
            # Draw rectangle around face
            cv2.rectangle(
                result_image,
                (x, y),
                (x + w, y + h),
                color,
                Config.BOX_THICKNESS
            )
            
            # Create background for label
            label_size = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                2
            )[0]
            
            # Draw filled rectangle for label background
            cv2.rectangle(
                result_image,
                (x, y - label_size[1] - 10),
                (x + label_size[0] + 5, y),
                color,
                cv2.FILLED
            )
            
            # Draw label text
            cv2.putText(
                result_image,
                label,
                (x + 3, y - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                Config.TEXT_COLOR,
                2
            )
        
        return result_image
    
    @staticmethod
    def add_overlay_info(image, text_lines, position=(10, 30)):
        """
        Add information overlay to image
        
        Args:
            image: Input image
            text_lines: List of text strings to display
            position: Starting position (x, y)
        """
        x, y = position
        for i, text in enumerate(text_lines):
            cv2.putText(
                image,
                text,
                (x, y + i * 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

# ============================================
# STEP 5: FACE REGISTRATION MODULE
# ============================================

class FaceRegistration:
    """Handle face registration process"""
    
    def __init__(self, detector, recognizer):
        self.detector = detector
        self.recognizer = recognizer
    
    def register_from_camera(self, name, num_samples=5):
        """
        Register a new face using webcam
        
        Args:
            name: Person's name
            num_samples: Number of samples to capture
        """
        print(f"\n{'='*50}")
        print(f"REGISTERING: {name}")
        print(f"{'='*50}")
        print(f"Capturing {num_samples} samples from camera")
        print("Instructions:")
        print("  - Look directly at the camera")
        print("  - Slightly vary your head position for each sample")
        print("  - Press SPACE to capture a sample")
        print("  - Press ESC to cancel\n")
        
        # Initialize camera
        cap = cv2.VideoCapture(Config.CAMERA_INDEX)
        if not cap.isOpened():
            print("❌ Error: Could not open camera")
            return
        
        samples_captured = 0
        last_capture_time = 0
        
        while samples_captured < num_samples:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect faces
            faces = self.detector.detect_faces(frame)
            
            # Draw rectangles and instructions
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Add overlay information
            info_lines = [
                f"Registering: {name}",
                f"Captured: {samples_captured}/{num_samples}",
                "SPACE: Capture | ESC: Cancel"
            ]
            Visualizer.add_overlay_info(frame, info_lines)
            
            # Show progress bar
            progress = int((samples_captured / num_samples) * frame.shape[1])
            cv2.rectangle(frame, (0, frame.shape[0]-20), (progress, frame.shape[0]), (0, 255, 0), -1)
            
            cv2.imshow('Face Registration', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27:  # ESC
                print("⚠ Registration cancelled")
                break
            elif key == 32:  # SPACE
                current_time = time.time()
                if current_time - last_capture_time > 1:  # Wait 1 second between captures
                    if len(faces) == 1:
                        # Extract face region
                        x, y, w, h = faces[0]
                        face_img = frame[y:y+h, x:x+w]
                        
                        # Resize for consistency
                        face_img = cv2.resize(face_img, (200, 200))
                        
                        # Register face
                        if self.recognizer.register_face(name, face_img):
                            samples_captured += 1
                            last_capture_time = current_time
                            print(f"✓ Sample {samples_captured}/{num_samples} captured")
                        else:
                            print("❌ Failed to register face. Try again.")
                    elif len(faces) == 0:
                        print("⚠ No face detected. Please position yourself in front of camera.")
                    else:
                        print(f"⚠ Multiple faces detected ({len(faces)}). Please ensure only one person is visible.")
        
        cap.release()
        cv2.destroyAllWindows()
        
        if samples_captured > 0:
            print(f"\n✅ Successfully registered {name} with {samples_captured} samples\n")
        else:
            print(f"\n❌ Registration failed for {name}\n")
    
    def register_from_image(self, name, image_path):
        """
        Register a new face from an image file
        
        Args:
            name: Person's name
            image_path: Path to the image file
        """
        print(f"\n{'='*50}")
        print(f"REGISTERING FROM IMAGE: {name}")
        print(f"{'='*50}\n")
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ Error: Could not load image from {image_path}")
            return
        
        # Detect faces
        faces = self.detector.detect_faces(image)
        
        if not faces:
            print("❌ No faces detected in the image")
            return
        
        print(f"Detected {len(faces)} face(s)")
        
        if len(faces) > 1:
            print("Multiple faces detected. Using the largest face.")
        
        # Use the largest face
        largest_face = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = largest_face
        
        # Add margin to the face region
        margin = int(min(w, h) * 0.2)
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(image.shape[1] - x, w + 2 * margin)
        h = min(image.shape[0] - y, h + 2 * margin)
        
        face_img = image[y:y+h, x:x+w]
        
        # Register face
        if self.recognizer.register_face(name, face_img):
            print(f"✅ Successfully registered {name} from image\n")
        else:
            print(f"❌ Failed to register {name}\n")

# ============================================
# STEP 6: REAL-TIME RECOGNITION MODULE
# ============================================

class RealTimeRecognition:
    """Handle real-time face recognition"""
    
    def __init__(self, detector, recognizer):
        self.detector