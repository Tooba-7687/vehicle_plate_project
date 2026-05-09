from flask import Flask, render_template, request
import torch
import cv2
import os
import easyocr
import numpy as np
from pathlib import Path
try:
    from ultralytics import YOLO as YOLOv8
    USE_ULTRALYTICS = True
except:
    USE_ULTRALYTICS = False
    print("⚠️ ultralytics not available, using torch.hub")

try:
    import pytesseract
    from PIL import Image
    TESSERACT_AVAILABLE = True
    # Path to Tesseract on Windows - adjust if installed elsewhere
    try:
        pytesseract.pytesseract.pytesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    except:
        pass
except:
    TESSERACT_AVAILABLE = False
    print("⚠️ Tesseract not available, using PaddleOCR")

try:
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
    print("✅ PaddleOCR initialized...")
    paddle = PaddleOCR(use_angle_cls=True, lang='en')
except:
    PADDLE_AVAILABLE = False
    print("⚠️ PaddleOCR not available")

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load trained YOLOv5 license plate model
model_path = 'runs/detect/license_plate_detector/weights/best.pt'
model_loaded = False

# Check if trained model exists
if os.path.exists(model_path):
    try:
        print(f"✅ Loading trained model from {model_path}")
        if USE_ULTRALYTICS:
            print("Using ultralytics YOLO...")
            model = YOLOv8(model_path)
            model_loaded = True
        else:
            print("Using torch.hub with force_reload...")
            model = torch.hub.load('ultralytics/yolov5', 'custom', 
                                  path=model_path, 
                                  force_reload=True)  # Force cache update
            model_loaded = True
        print("✅ Trained model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading trained model: {e}")
        print("⚠️ Falling back to pretrained YOLOv5s")
else:
    print(f"⚠️ Trained model not found at {model_path}")
    print("⚠️ Using pretrained YOLOv5s (may not detect license plates well)")
    print("ℹ️ Train the model first: python train_model.py")

if not model_loaded:
    try:
        if USE_ULTRALYTICS:
            print("Using ultralytics YOLOv5s...")
            model = YOLOv8('yolov5s.pt')
        else:
            print("Using torch.hub YOLOv5s...")
            model = torch.hub.load('ultralytics/yolov5', 'yolov5s', 
                                  pretrained=True, force_reload=True)
    except Exception as e:
        print(f"Error loading fallback model: {e}")
        model = None

# Set confidence thresholds
if model is not None:
    if USE_ULTRALYTICS:
        model.conf = 0.15
    else:
        model.conf = 0.15
        model.iou = 0.45

# Load OCR reader
reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())

def preprocess_plate(plate_crop):
    """
    Preprocess license plate image for better OCR accuracy
    """
    if plate_crop is None or plate_crop.size == 0:
        return None
    
    try:
        # Convert to grayscale
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY) if len(plate_crop.shape) == 3 else plate_crop
        
        # Increase contrast using CLAHE
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        contrast = clahe.apply(gray)
        
        # Light denoising
        denoised = cv2.bilateralFilter(contrast, 5, 50, 50)
        
        # Thresholding - try to get clean black and white
        _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Invert if needed
        inverted = cv2.bitwise_not(binary)
        black_pixels_normal = cv2.countNonZero(255 - binary)
        black_pixels_inverted = cv2.countNonZero(255 - inverted)
        
        if black_pixels_inverted > black_pixels_normal:
            binary = inverted
        
        # Minimal resize - only if very small
        height, width = binary.shape
        if width < 100 or height < 30:
            binary = cv2.resize(binary, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        
        return binary
    except Exception as e:
        print(f"Preprocessing error: {e}")
        return None

def correct_ocr_text(text):
    """
    Correct common OCR mistakes in license plate text
    UK format: 2 letters + 2 numbers + 3 letters + 1-3 numbers (e.g., KA G5 HG 1909)
    """
    original = text
    
    # More aggressive character corrections for UK plates
    char_fixes = {
        'O': ['0'],        # O to 0
        'I': ['1', 'L'],   # I/L to 1
        'Z': ['2'],        # Z to 2
        'S': ['5'],        # S to 5
        'G': ['6', '9'],   # G/9 confusion
        'B': ['8'],        # B to 8
        '0': ['O'],        # 0 to O (in letter sections)
        '1': ['I', 'L'],   # 1 to I/L
        '5': ['S'],        # 5 to S
        '6': ['G'],        # 6 to G
        '9': ['G'],        # 9 to G
        '@': ['0'],        # @ to 0
    }
    
    core = text.upper().replace(' ', '')
    
    # For UK plates, expected format is roughly:
    # 2 letters + 2 digits + 3 letters + 1-3 digits
    # Try to find the most likely interpretation
    
    if len(core) >= 8:
        # Force interpretation of UK plate format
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
        
        # Clean up missing chars
        if len(result) >= 7:
            return result
    
    return core

def extract_plate_text_paddle(plate_crop):
    """
    Extract text using PaddleOCR (excellent for license plates)
    """
    try:
        # First try with minimal preprocessing (raw image)
        results = paddle.ocr(plate_crop, cls=True)
        
        if results and results[0]:
            # Extract text from results
            plate_text = ""
            confidences = []
            
            for line in results:
                for word_info in line:
                    text = word_info[1]
                    confidence = word_info[2]
                    
                    if confidence > 0.20:  # Lower threshold
                        plate_text += text
                        confidences.append(confidence)
            
            if plate_text and len(plate_text) > 2:
                avg_confidence = sum(confidences) / len(confidences) if confidences else 0
                plate_text = ''.join(c for c in plate_text if c.isalnum() or c.isspace())
                plate_text = ' '.join(plate_text.split())
                plate_text = correct_ocr_text(plate_text)
                print(f"✅ PaddleOCR (raw): {plate_text} ({avg_confidence:.2%})")
                return plate_text, avg_confidence
        
        # If raw didn't work, try with preprocessing
        processed = preprocess_plate(plate_crop)
        if processed is None:
            return "", 0
        
        results = paddle.ocr(processed, cls=True)
        
        if not results or not results[0]:
            return "", 0
        
        # Extract text from results
        plate_text = ""
        confidences = []
        
        for line in results:
            for word_info in line:
                text = word_info[1]
                confidence = word_info[2]
                
                if confidence > 0.20:
                    plate_text += text
                    confidences.append(confidence)
        
        if plate_text:
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            plate_text = ''.join(c for c in plate_text if c.isalnum() or c.isspace())
            plate_text = ' '.join(plate_text.split())
            plate_text = correct_ocr_text(plate_text)
            print(f"✅ PaddleOCR (processed): {plate_text} ({avg_confidence:.2%})")
            return plate_text, avg_confidence
        
        return "", 0
    except Exception as e:
        print(f"PaddleOCR Error: {e}")
        import traceback
        traceback.print_exc()
        return "", 0

def extract_plate_text_tesseract(plate_crop):
    """
    Extract text using Tesseract OCR (if available)
    """
    try:
        if not TESSERACT_AVAILABLE:
            return "", 0
        
        from PIL import Image
        
        # Preprocess the image
        processed = preprocess_plate(plate_crop)
        if processed is None:
            return "", 0
        
        # Convert to PIL for Tesseract
        pil_img = Image.fromarray(processed)
        
        # Tesseract config for plates
        config = '--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
        text = pytesseract.image_to_string(pil_img, config=config)
        
        if text.strip():
            text = correct_ocr_text(text)
            # Estimate confidence
            confidence = 0.75 if len(text) > 6 else 0.5
            return text, confidence
        
        return "", 0
    except Exception as e:
        print(f"Tesseract Error: {e}")
        return "", 0

def extract_plate_text(plate_crop):
    """
    Extract text from license plate using best available OCR
    Priority: PaddleOCR > Tesseract > EasyOCR
    """
    try:
        # Try PaddleOCR first (best for plates)
        if PADDLE_AVAILABLE:
            print("[OCR] Trying PaddleOCR...")
            text, conf = extract_plate_text_paddle(plate_crop)
            if text and len(text) > 2:
                return text, conf
            else:
                print("[OCR] PaddleOCR returned no valid text")
        
        # Try Tesseract second
        if TESSERACT_AVAILABLE:
            print("[OCR] Trying Tesseract...")
            text, conf = extract_plate_text_tesseract(plate_crop)
            if text and len(text) > 2:
                return text, conf
            else:
                print("[OCR] Tesseract returned no valid text")
        
        # Fallback to EasyOCR with raw image first
        print("[OCR] Trying EasyOCR (raw)...")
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
                print(f"✅ EasyOCR (raw): {plate_text} ({avg_confidence:.2%})")
                return plate_text, avg_confidence
        
        # Last resort: Try EasyOCR with preprocessing
        print("[OCR] Trying EasyOCR (processed)...")
        processed = preprocess_plate(plate_crop)
        if processed is not None:
            results = reader.readtext(processed)
            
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
                    print(f"✅ EasyOCR (processed): {plate_text} ({avg_confidence:.2%})")
                    return plate_text, avg_confidence
        
        print("[OCR] All OCR methods failed to extract text")
        return "", 0
    
    except Exception as e:
        print(f"❌ OCR Error: {e}")
        import traceback
        traceback.print_exc()
        return "", 0

@app.route("/", methods=["GET", "POST"])
def index():
    image_path = None
    plate_text = "Not detected"
    confidence = 0
    detection_confidence = 0
    debug_info = ""

    if request.method == "POST":
        file = request.files.get("image")
        if file and file.filename != "":
            try:
                img_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
                file.save(img_path)
                debug_info += f"Image saved: {file.filename}\n"

                # Detection with trained model
                if USE_ULTRALYTICS and model_loaded:
                    # ultralytics YOLO format
                    results = model(img_path)
                    detections = results[0].boxes.xyxy.cpu().numpy() if len(results) > 0 else []
                    detections_list = []
                    if len(detections) > 0:
                        for box in results[0].boxes:
                            x1, y1, x2, y2 = box.xyxy[0]
                            conf = float(box.conf[0])
                            cls = float(box.cls[0])
                            detections_list.append([x1, y1, x2, y2, conf, cls])
                        detections = np.array(detections_list)
                else:
                    # torch.hub format
                    try:
                        results = model(img_path)
                        detections = results.xyxy[0]
                    except Exception as e:
                        debug_info += f"Detection error: {str(e)}\n"
                        detections = np.array([])
                
                debug_info += f"Detections from trained model: {len(detections)}\n"

                # If trained model found nothing, try generic COCO model with lower threshold
                if len(detections) == 0:
                    debug_info += "Trying generic object detection (cars)...\n"
                    try:
                        if USE_ULTRALYTICS:
                            generic_model = YOLOv8('yolov5s.pt')
                        else:
                            generic_model = torch.hub.load('ultralytics/yolov5', 'yolov5s', 
                                                           pretrained=True, force_reload=True)
                        generic_model.conf = 0.15
                        if not USE_ULTRALYTICS:
                            generic_model.iou = 0.45
                        
                        generic_results = generic_model(img_path)
                        
                        if USE_ULTRALYTICS:
                            detections_list = []
                            if len(generic_results) > 0 and len(generic_results[0].boxes) > 0:
                                for box in generic_results[0].boxes:
                                    x1, y1, x2, y2 = box.xyxy[0]
                                    conf = float(box.conf[0])
                                    cls = float(box.cls[0])
                                    detections_list.append([x1, y1, x2, y2, conf, cls])
                            detections = np.array(detections_list) if detections_list else np.array([])
                        else:
                            detections = generic_results.xyxy[0]
                        
                        debug_info += f"Detections from generic model (conf=0.15): {len(detections)}\n"
                    except Exception as e:
                        debug_info += f"Generic model error: {str(e)}\n"

                img = cv2.imread(img_path)
                if img is None:
                    debug_info += "ERROR: Could not read image\n"
                    return render_template("index.html", image_path=None, 
                                         plate_text="Error reading image", 
                                         confidence=0,
                                         debug=debug_info)

                best_detection = None
                best_confidence = 0

                # Find best detection
                if len(detections) > 0:
                    for det in detections:
                        try:
                            if isinstance(det, (list, np.ndarray)) and len(det) >= 5:
                                x1, y1, x2, y2, conf = det[0], det[1], det[2], det[3], det[4]
                            else:
                                continue
                            
                            conf = float(conf)
                            if conf > best_confidence:
                                best_confidence = conf
                                best_detection = (x1, y1, x2, y2, conf)
                        except Exception as e:
                            debug_info += f"Error processing detection: {str(e)}\n"
                            continue

                if best_detection:
                    x1, y1, x2, y2, conf = best_detection
                    x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                    
                    # Validate coordinates
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(img.shape[1], x2)
                    y2 = min(img.shape[0], y2)
                    
                    # Add padding to get cleaner crop
                    pad_x = int((x2 - x1) * 0.05)
                    pad_y = int((y2 - y1) * 0.1)
                    
                    x1_padded = max(0, x1 - pad_x)
                    y1_padded = max(0, y1 - pad_y)
                    x2_padded = min(img.shape[1], x2 + pad_x)
                    y2_padded = min(img.shape[0], y2 + pad_y)
                    
                    # Ensure minimum size
                    if (x2 - x1) < 10 or (y2 - y1) < 10:
                        debug_info += "Detection too small, invalid\n"
                    else:
                        # Draw bounding box
                        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # Extract plate region with padding
                        plate_crop = img[y1_padded:y2_padded, x1_padded:x2_padded].copy()
                        
                        # Save cropped plate for debugging
                        debug_crop_path = os.path.join(app.config['UPLOAD_FOLDER'], 'debug_crop.jpg')
                        cv2.imwrite(debug_crop_path, plate_crop)
                        
                        # OCR with preprocessing
                        plate_text, ocr_confidence = extract_plate_text(plate_crop)
                        debug_info += f"OCR Result: {plate_text} (confidence: {ocr_confidence:.2%})\n"
                        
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
                else:
                    debug_info += "No plate detected in image\n"
                    plate_text = "No license plate found"

                output_path = "static/output.jpg"
                cv2.imwrite(output_path, img)
                image_path = output_path

                # Save result
                with open("detected_license_plates.txt", "a") as f:
                    f.write(f"Plate: {plate_text} (Detection: {detection_confidence}%, OCR: {confidence}%)\n")

            except Exception as e:
                print(f"Error processing image: {e}")
                import traceback
                traceback.print_exc()
                debug_info += f"ERROR: {str(e)}\n"
                plate_text = f"Error: {str(e)}"

    return render_template(
        "index.html",
        image_path=image_path,
        plate_text=plate_text,
        confidence=confidence,
        detection_confidence=detection_confidence,
        debug=debug_info
    )

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
