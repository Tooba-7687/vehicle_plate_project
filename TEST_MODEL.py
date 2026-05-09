"""
Test script to debug model detection on a single image
"""
import torch
import cv2
import os

print("=" * 60)
print("🔍 MODEL DETECTION TEST")
print("=" * 60)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_IMAGE = os.path.join(BASE_DIR, "static/uploads/Cars97.png")
TRAINED_MODEL_PATH = os.path.join(BASE_DIR, "runs/detect/license_plate_detector/weights/best.pt")

print(f"\n📁 Test image: {TEST_IMAGE}")
print(f"✓ Image exists: {os.path.exists(TEST_IMAGE)}")

if os.path.exists(TEST_IMAGE):
    img = cv2.imread(TEST_IMAGE)
    print(f"✓ Image shape: {img.shape if img is not None else 'None'}")

print(f"\n🤖 Trained model: {TRAINED_MODEL_PATH}")
print(f"✓ Model exists: {os.path.exists(TRAINED_MODEL_PATH)}")

if os.path.exists(TRAINED_MODEL_PATH):
    print("\n🚀 Testing trained model...")
    try:
        print("[1/3] Loading model with force_reload=True...")
        model = torch.hub.load('ultralytics/yolov5', 'custom', 
                              path=TRAINED_MODEL_PATH, 
                              force_reload=True)  # Force cache update
        print("✓ Model loaded successfully")
        
        # Try different confidence thresholds
        for conf in [0.10, 0.25, 0.35, 0.45]:
            print(f"\n[2/3] Testing with confidence threshold: {conf}")
            model.conf = conf
            
            results = model(TEST_IMAGE)
            detections = results.xyxy[0]
            
            print(f"   ├─ Detections found: {len(detections)}")
            if len(detections) > 0:
                for i, det in enumerate(detections):
                    x1, y1, x2, y2, conf_score, cls = det.tolist()
                    print(f"   ├─ Detection {i+1}: conf={conf_score:.2f}, class={int(cls)}")
                print(f"   └─ ✅ FOUND DETECTION!")
                break
        
        if len(detections) == 0:
            print("\n❌ No detections found at any confidence threshold")
            print("\nPossible issues:")
            print("1. Model wasn't trained properly")
            print("2. Image format incompatible with model")
            print("3. Model weights are corrupted")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

# Test generic YOLO
print("\n" + "=" * 60)
print("🚀 Testing generic YOLO model...")
try:
    print("[1/3] Loading generic YOLOv5s with force_reload=True...")
    generic_model = torch.hub.load('ultralytics/yolov5', 'yolov5s', 
                                   pretrained=True, force_reload=True)
    generic_model.conf = 0.25
    print("✓ Model loaded")
    
    print("[2/3] Running inference...")
    results = generic_model(TEST_IMAGE)
    detections = results.xyxy[0]
    
    print(f"[3/3] Results: {len(detections)} detections")
    if len(detections) > 0:
        print("\n✅ Generic model detected something:")
        for i, det in enumerate(detections[:5]):  # Show first 5
            x1, y1, x2, y2, conf, cls = det.tolist()
            print(f"   ├─ Detection {i+1}: conf={conf:.2f}")
    else:
        print("\n❌ Generic model found nothing")
        print("\nThis is unusual! The image might be corrupted or in wrong format.")

except Exception as e:
    print(f"❌ Error: {e}")

print("\n" + "=" * 60)
print("📋 RECOMMENDATIONS:")
print("=" * 60)
print("\nIf trained model found detections: ✅ Issue might be threshold")
print("If no detections at all:")
print("  1. Re-train model: python train_model.py")
print("  2. Use different confidence: Lower to 0.1-0.2")
print("  3. Check training output for errors")
