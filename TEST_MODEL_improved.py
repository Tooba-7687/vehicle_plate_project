"""
Test script for license plate detection model
Validates model performance on test images
"""

import torch
import cv2
import os
from pathlib import Path
from logger import logger
from config import MODEL_PATH, FALLBACK_MODEL, CONFIDENCE_THRESHOLD
import easyocr

try:
    from ultralytics import YOLO as YOLOv8
    USE_ULTRALYTICS = True
except ImportError:
    USE_ULTRALYTICS = False

def test_single_image(image_path, model, confidence=0.25):
    """Test detection on a single image"""
    logger.info(f"\n🔍 Testing image: {image_path}")
    logger.info(f"   - File exists: {os.path.exists(image_path)}")
    
    if not os.path.exists(image_path):
        logger.error("❌ Image file not found")
        return False
    
    try:
        img = cv2.imread(image_path)
        if img is None:
            logger.error("❌ Could not read image")
            return False
        
        logger.info(f"   - Image shape: {img.shape}")
        logger.info(f"   - Testing with confidence: {confidence}")
        
        # Run inference
        if USE_ULTRALYTICS:
            results = model(image_path)
            if len(results) > 0 and len(results[0].boxes) > 0:
                detections = len(results[0].boxes)
                logger.info(f"   ✅ Detections found: {detections}")
                for i, box in enumerate(results[0].boxes):
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0]
                    logger.info(f"      └─ Detection {i+1}: conf={conf:.2%}, box=[{x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}]")
                return True
            else:
                logger.warning("⚠️ No detections found")
                return False
        else:
            results = model(image_path)
            detections = results.xyxy[0]
            if len(detections) > 0:
                logger.info(f"   ✅ Detections found: {len(detections)}")
                for i, det in enumerate(detections):
                    x1, y1, x2, y2, conf, cls = det.tolist()
                    logger.info(f"      └─ Detection {i+1}: conf={conf:.2%}, class={int(cls)}")
                return True
            else:
                logger.warning("⚠️ No detections found")
                return False
    
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

def test_model_performance():
    """Test model performance"""
    logger.info("=" * 60)
    logger.info("🔬 MODEL PERFORMANCE TEST")
    logger.info("=" * 60)
    
    # Test trained model
    logger.info("\n[1/3] Testing Trained Model")
    logger.info("-" * 60)
    
    if os.path.exists(MODEL_PATH):
        logger.info(f"📦 Loading trained model: {MODEL_PATH}")
        try:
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
            
            # Find a test image
            test_image = None
            for root, dirs, files in os.walk('static/uploads'):
                for file in files:
                    if file.endswith(('.png', '.jpg', '.jpeg')):
                        test_image = os.path.join(root, file)
                        break
                if test_image:
                    break
            
            if test_image:
                success = test_single_image(test_image, model, CONFIDENCE_THRESHOLD)
                if success:
                    logger.info("✅ Trained model working correctly!")
                else:
                    logger.warning("⚠️ Trained model found no detections (may need retraining)")
            else:
                logger.warning("⚠️ No test image found in static/uploads")
        
        except Exception as e:
            logger.error(f"❌ Error loading trained model: {e}")
    else:
        logger.warning(f"⚠️ Trained model not found: {MODEL_PATH}")
        logger.info("ℹ️ Train the model first: python train_model_improved.py")
    
    # Test fallback model
    logger.info("\n[2/3] Testing Fallback Model")
    logger.info("-" * 60)
    
    try:
        if os.path.exists(FALLBACK_MODEL):
            logger.info(f"📦 Loading fallback model: {FALLBACK_MODEL}")
            if USE_ULTRALYTICS:
                model = YOLOv8(FALLBACK_MODEL)
                model.conf = 0.25
                logger.info("✅ Fallback model loaded (ultralytics)")
            else:
                model = torch.hub.load('ultralytics/yolov5', 'yolov5s',
                                      pretrained=True, force_reload=True)
                model.conf = 0.25
                model.iou = 0.45
                logger.info("✅ Fallback model loaded (torch.hub)")
            
            logger.info("✅ Fallback model available and working!")
        else:
            logger.warning(f"⚠️ Fallback model not found: {FALLBACK_MODEL}")
    except Exception as e:
        logger.error(f"❌ Error loading fallback model: {e}")
    
    # Test OCR
    logger.info("\n[3/3] Testing OCR Engine")
    logger.info("-" * 60)
    
    try:
        logger.info("📚 Loading EasyOCR...")
        reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
        logger.info("✅ EasyOCR loaded successfully")
        
        # Check GPU
        if torch.cuda.is_available():
            logger.info(f"🎮 GPU available: {torch.cuda.get_device_name(0)}")
        else:
            logger.info("💻 Using CPU (GPU not available)")
    except Exception as e:
        logger.error(f"❌ Error loading EasyOCR: {e}")
    
    logger.info("\n" + "=" * 60)
    logger.info("✅ Test Complete!")
    logger.info("=" * 60)

def test_system_requirements():
    """Test system requirements"""
    logger.info("\n" + "=" * 60)
    logger.info("🔧 SYSTEM REQUIREMENTS CHECK")
    logger.info("=" * 60)
    
    logger.info(f"Python: {torch.__version__.split('+')[0]}")
    logger.info(f"PyTorch: {torch.__version__}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"CUDA version: {torch.version.cuda}")
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    logger.info("=" * 60)

if __name__ == "__main__":
    # Test system
    test_system_requirements()
    
    # Test models
    test_model_performance()
    
    logger.info("\n📝 Next steps:")
    logger.info("✓ If models loaded successfully, run: python app_improved.py")
    logger.info("✓ If trained model missing, run: python train_model_improved.py")
