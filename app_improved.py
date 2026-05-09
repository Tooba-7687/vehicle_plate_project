"""
Vehicle Plate Detection - Flask Web Application
Advanced license plate detection and OCR recognition
"""

from flask import Flask, render_template, request, jsonify
import torch
import cv2
import os
import easyocr
import numpy as np
from pathlib import Path
from werkzeug.utils import secure_filename
from functools import wraps
import logging
from datetime import datetime

# Import configuration and logger
from config import (
    DEBUG, UPLOAD_FOLDER, MAX_UPLOAD_SIZE, ALLOWED_EXTENSIONS,
    MODEL_PATH, FALLBACK_MODEL, CONFIDENCE_THRESHOLD,
    OCR_CONFIDENCE_THRESHOLD, TESSERACT_PATH
)
from logger import logger

# Try importing different YOLO implementations
try:
    from ultralytics import YOLO as YOLOv8
    USE_ULTRALYTICS = True
    logger.info("✅ ultralytics library available")
except ImportError:
    USE_ULTRALYTICS = False
    logger.warning("⚠️ ultralytics not available, using torch.hub")

# Try importing Tesseract
try:
    import pytesseract
    from PIL import Image
    TESSERACT_AVAILABLE = True
    pytesseract.pytesseract.pytesseract_cmd = TESSERACT_PATH
    logger.info("✅ Tesseract initialized")
except (ImportError, Exception) as e:
    TESSERACT_AVAILABLE = False
    logger.warning(f"⚠️ Tesseract not available: {e}")

# Try importing PaddleOCR
try:
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
    logger.info("✅ PaddleOCR initializing...")
    paddle = PaddleOCR(use_angle_cls=True, lang='en')
    logger.info("✅ PaddleOCR initialized successfully")
except ImportError:
    PADDLE_AVAILABLE = False
    logger.warning("⚠️ PaddleOCR not available")

# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_SIZE
app.config['DEBUG'] = DEBUG

# Create upload folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Global model variables
model = None
model_loaded = False
reader = None

def initialize_models():
    """Initialize detection and OCR models on startup"""
    global model, model_loaded, reader
    
    logger.info("=" * 60)
    logger.info("🚀 Initializing models...")
    logger.info("=" * 60)
    
    # Load detection model
    if os.path.exists(MODEL_PATH):
        try:
            logger.info(f"📦 Loading trained model from {MODEL_PATH}")
            if USE_ULTRALYTICS:
                model = YOLOv8(MODEL_PATH)
                model.conf = CONFIDENCE_THRESHOLD
                logger.info("✅ Trained model loaded (ultralytics)")
            else:
                model = torch.hub.load('ultralytics/yolov5', 'custom', 
                                      path=MODEL_PATH, force_reload=True)
                model.conf = CONFIDENCE_THRESHOLD
                model.iou = 0.45
                logger.info("✅ Trained model loaded (torch.hub)")
            model_loaded = True
        except Exception as e:
            logger.error(f"❌ Error loading trained model: {e}")
            logger.info("⚠️ Falling back to pretrained YOLOv5s")
    else:
        logger.warning(f"⚠️ Trained model not found at {MODEL_PATH}")
        logger.info("ℹ️ Using pretrained YOLOv5s (may not detect plates well)")
        logger.info("ℹ️ To train: python train_model.py")
    
    # Load fallback model if trained model failed
    if not model_loaded:
        try:
            if USE_ULTRALYTICS:
                model = YOLOv8(FALLBACK_MODEL)
                model.conf = CONFIDENCE_THRESHOLD
                logger.info("✅ Loaded fallback YOLOv5s (ultralytics)")
            else:
                model = torch.hub.load('ultralytics/yolov5', 'yolov5s', 
                                      pretrained=True, force_reload=True)
                model.conf = CONFIDENCE_THRESHOLD
                model.iou = 0.45
                logger.info("✅ Loaded fallback YOLOv5s (torch.hub)")
        except Exception as e:
            logger.error(f"❌ Error loading fallback model: {e}")
            model = None
    
    # Load OCR reader
    try:
        logger.info("📚 Loading EasyOCR reader...")
        reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
        logger.info("✅ EasyOCR reader loaded")
    except Exception as e:
        logger.error(f"❌ Error loading EasyOCR: {e}")
        reader = None
    
    logger.info("=" * 60)
    logger.info("✅ Model initialization complete")
    logger.info("=" * 60)

def allowed_file(filename):
    """Check if file has allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def validate_upload(f):
    """Validate uploaded file"""
    if not f or f.filename == '':
        return False, "No file selected"
    
    if not allowed_file(f.filename):
        return False, f"File type not allowed. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
    
    if f.content_length and f.content_length > MAX_UPLOAD_SIZE:
        return False, f"File too large. Max: {MAX_UPLOAD_SIZE / 1024 / 1024:.0f} MB"
    
    return True, "OK"

def preprocess_plate(plate_crop):
    """
    Preprocess license plate image for better OCR accuracy
    
    Args:
        plate_crop: Cropped plate image
    
    Returns:
        Preprocessed binary image or None
    """
    try:
        if plate_crop is None or plate_crop.size == 0:
            return None
        
        # Convert to grayscale
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY) if len(plate_crop.shape) == 3 else plate_crop
        
        # Increase contrast using CLAHE
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        contrast = clahe.apply(gray)
        
        # Light denoising
        denoised = cv2.bilateralFilter(contrast, 5, 50, 50)
        
        # Thresholding
        _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Invert if needed
        inverted = cv2.bitwise_not(binary)
        black_pixels_normal = cv2.countNonZero(255 - binary)
        black_pixels_inverted = cv2.countNonZero(255 - inverted)
        
        if black_pixels_inverted > black_pixels_normal:
            binary = inverted
        
        # Minimal resize if very small
        height, width = binary.shape
        if width < 100 or height < 30:
            binary = cv2.resize(binary, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        
        return binary
    except Exception as e:
        logger.error(f"Preprocessing error: {e}")
        return None

def correct_ocr_text(text):
    """
    Correct common OCR mistakes in license plate text
    UK format: 2 letters + 2 numbers + 3 letters + 1-3 numbers
    
    Args:
        text: Raw OCR text
    
    Returns:
        Corrected text
    """
    try:
        core = text.upper().replace(' ', '')
        
        if len(core) >= 8:
            result = ""
            for i, char in enumerate(core):
                if i < 2:  # First 2 should be letters
                    result += char if char.isalpha() else ''
                elif i < 4:  # Next 2 should be digits
                    result += char if char.isdigit() else ''
                elif i < 7:  # Next 3 should be letters
                    result += char if char.isalpha() else ''
                else:  # Rest should be digits
                    result += char if char.isdigit() else ''
            
            if len(result) >= 7:
                return result
        
        return core
    except Exception as e:
        logger.error(f"Error correcting OCR text: {e}")
        return text

def extract_plate_text_paddle(plate_crop):
    """Extract text using PaddleOCR"""
    try:
        if not PADDLE_AVAILABLE:
            return "", 0
        
        results = paddle.ocr(plate_crop, cls=True)
        
        if results and results[0]:
            plate_text = ""
            confidences = []
            
            for line in results:
                for word_info in line:
                    text = word_info[1]
                    confidence = word_info[2]
                    
                    if confidence > OCR_CONFIDENCE_THRESHOLD:
                        plate_text += text
                        confidences.append(confidence)
            
            if plate_text and len(plate_text) > 2:
                avg_confidence = sum(confidences) / len(confidences) if confidences else 0
                plate_text = ''.join(c for c in plate_text if c.isalnum() or c.isspace())
                plate_text = ' '.join(plate_text.split())
                plate_text = correct_ocr_text(plate_text)
                logger.info(f"✅ PaddleOCR: {plate_text} ({avg_confidence:.2%})")
                return plate_text, avg_confidence
        
        return "", 0
    except Exception as e:
        logger.error(f"PaddleOCR Error: {e}")
        return "", 0

def extract_plate_text_tesseract(plate_crop):
    """Extract text using Tesseract OCR"""
    try:
        if not TESSERACT_AVAILABLE:
            return "", 0
        
        processed = preprocess_plate(plate_crop)
        if processed is None:
            return "", 0
        
        pil_img = Image.fromarray(processed)
        config = '--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
        text = pytesseract.image_to_string(pil_img, config=config)
        
        if text.strip():
            text = correct_ocr_text(text)
            confidence = 0.75 if len(text) > 6 else 0.5
            logger.info(f"✅ Tesseract: {text} ({confidence:.2%})")
            return text, confidence
        
        return "", 0
    except Exception as e:
        logger.error(f"Tesseract Error: {e}")
        return "", 0

def extract_plate_text_easyocr(plate_crop):
    """Extract text using EasyOCR"""
    try:
        if reader is None:
            return "", 0
        
        results = reader.readtext(plate_crop)
        
        if results:
            plate_text = ""
            total_confidence = 0
            
            for detection in results:
                text = detection[1]
                confidence = detection[2]
                
                if confidence > 0.10:
                    plate_text += text
                    total_confidence += confidence
            
            if plate_text and len(plate_text) > 2:
                avg_confidence = total_confidence / len(results) if results else 0
                plate_text = ''.join(c for c in plate_text if c.isalnum() or c.isspace())
                plate_text = ' '.join(plate_text.split())
                plate_text = correct_ocr_text(plate_text)
                logger.info(f"✅ EasyOCR: {plate_text} ({avg_confidence:.2%})")
                return plate_text, avg_confidence
        
        return "", 0
    except Exception as e:
        logger.error(f"EasyOCR Error: {e}")
        return "", 0

def extract_plate_text(plate_crop):
    """
    Extract text from license plate using cascading OCR methods
    Priority: PaddleOCR > Tesseract > EasyOCR
    """
    try:
        # Try PaddleOCR first
        if PADDLE_AVAILABLE:
            logger.info("[OCR] Trying PaddleOCR...")
            text, conf = extract_plate_text_paddle(plate_crop)
            if text and len(text) > 2:
                return text, conf
        
        # Try Tesseract second
        if TESSERACT_AVAILABLE:
            logger.info("[OCR] Trying Tesseract...")
            text, conf = extract_plate_text_tesseract(plate_crop)
            if text and len(text) > 2:
                return text, conf
        
        # Fallback to EasyOCR
        logger.info("[OCR] Trying EasyOCR...")
        text, conf = extract_plate_text_easyocr(plate_crop)
        if text and len(text) > 2:
            return text, conf
        
        logger.warning("[OCR] All methods failed to extract text")
        return "", 0
    
    except Exception as e:
        logger.error(f"❌ OCR Error: {e}")
        return "", 0

@app.route("/", methods=["GET", "POST"])
def index():
    """Main detection endpoint"""
    image_path = None
    plate_text = "Not detected"
    confidence = 0
    detection_confidence = 0
    debug_info = ""

    if request.method == "POST":
        file = request.files.get("image")
        
        # Validate upload
        valid, message = validate_upload(file)
        if not valid:
            logger.warning(f"❌ Upload validation failed: {message}")
            return render_template("index.html", 
                                 error=message,
                                 image_path=None,
                                 plate_text="Error",
                                 confidence=0)
        
        try:
            # Save uploaded file
            filename = secure_filename(file.filename)
            img_path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(img_path)
            logger.info(f"📁 Image saved: {filename}")

            # Read image
            img = cv2.imread(img_path)
            if img is None:
                logger.error("ERROR: Could not read image")
                return render_template("index.html",
                                     error="Could not read image file",
                                     image_path=None)

            # Detection
            if model is None:
                logger.error("❌ Detection model not loaded")
                return render_template("index.html",
                                     error="Detection model not available",
                                     image_path=None)

            logger.info("🔍 Starting detection...")
            
            # Run detection
            try:
                if USE_ULTRALYTICS:
                    results = model(img_path)
                    detections = []
                    if len(results) > 0 and len(results[0].boxes) > 0:
                        for box in results[0].boxes:
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            conf = float(box.conf[0])
                            cls = float(box.cls[0])
                            detections.append([x1, y1, x2, y2, conf, cls])
                    detections = np.array(detections) if detections else np.array([])
                else:
                    results = model(img_path)
                    detections = results.xyxy[0].cpu().numpy() if len(results.xyxy) > 0 else np.array([])
                
                logger.info(f"📊 Detections found: {len(detections)}")
            except Exception as e:
                logger.error(f"Detection error: {e}")
                detections = np.array([])

            # Find best detection
            best_detection = None
            best_confidence = 0

            if len(detections) > 0:
                for det in detections:
                    try:
                        x1, y1, x2, y2, conf = det[0], det[1], det[2], det[3], det[4]
                        conf = float(conf)
                        if conf > best_confidence:
                            best_confidence = conf
                            best_detection = (x1, y1, x2, y2, conf)
                    except Exception as e:
                        logger.error(f"Error processing detection: {e}")
                        continue

            # Process best detection
            if best_detection:
                x1, y1, x2, y2, conf = best_detection
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                
                # Validate coordinates
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(img.shape[1], x2)
                y2 = min(img.shape[0], y2)
                
                # Add padding
                pad_x = int((x2 - x1) * 0.05)
                pad_y = int((y2 - y1) * 0.1)
                
                x1_padded = max(0, x1 - pad_x)
                y1_padded = max(0, y1 - pad_y)
                x2_padded = min(img.shape[1], x2 + pad_x)
                y2_padded = min(img.shape[0], y2 + pad_y)
                
                if (x2 - x1) >= 10 and (y2 - y1) >= 10:
                    # Draw bounding box
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Extract plate region
                    plate_crop = img[y1_padded:y2_padded, x1_padded:x2_padded].copy()
                    
                    # OCR
                    plate_text, ocr_confidence = extract_plate_text(plate_crop)
                    
                    if not plate_text:
                        plate_text = "Could not read text"
                    
                    # Draw text on image
                    cv2.putText(img, f"Plate: {plate_text}", (x1, y1 - 40),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(img, f"Det: {conf:.2%} OCR: {ocr_confidence:.2%}", 
                               (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    detection_confidence = round(conf * 100, 2)
                    confidence = round(ocr_confidence * 100, 2)
                    
                    logger.info(f"✅ Detection result: {plate_text} ({confidence}%)")
                else:
                    logger.warning("Detection too small, invalid")
                    plate_text = "No license plate found"
            else:
                logger.info("No plate detected in image")
                plate_text = "No license plate found"

            # Save output
            output_path = "static/output.jpg"
            cv2.imwrite(output_path, img)
            image_path = output_path
            
            # Log result
            with open("detected_license_plates.txt", "a") as f:
                f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {plate_text} | Detection: {detection_confidence}% | OCR: {confidence}%\n")

        except Exception as e:
            logger.error(f"Error processing image: {e}", exc_info=True)
            plate_text = f"Error: {str(e)[:50]}"
            return render_template("index.html",
                                 error=str(e),
                                 image_path=None,
                                 plate_text="Error")

    return render_template(
        "index.html",
        image_path=image_path,
        plate_text=plate_text,
        confidence=confidence,
        detection_confidence=detection_confidence,
        debug=debug_info
    )

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    logger.error("File too large")
    return jsonify({'error': 'File too large'}), 413

@app.errorhandler(500)
def internal_error(e):
    """Handle internal server error"""
    logger.error(f"Internal server error: {e}")
    return jsonify({'error': 'Internal server error'}), 500

@app.errorhandler(404)
def not_found(e):
    """Handle not found error"""
    return jsonify({'error': 'Not found'}), 404

if __name__ == "__main__":
    # Initialize models on startup
    initialize_models()
    
    # Run Flask app
    app.run(debug=DEBUG, use_reloader=False, host='0.0.0.0', port=5000)
