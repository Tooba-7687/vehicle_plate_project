"""
Quick diagnostic script to check training status and model availability
"""
import os
import torch

print("=" * 60)
print("🔍 LICENSE PLATE DETECTION - DIAGNOSTIC CHECK")
print("=" * 60)

# Check paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ANNOTATIONS_DIR = os.path.join(DATA_DIR, "annotations")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
YOLO_DIR = os.path.join(DATA_DIR, "yolo_format")
TRAINED_MODEL = os.path.join(BASE_DIR, "runs/detect/license_plate_detector/weights/best.pt")

print("\n📁 DIRECTORY CHECK:")
print(f"✓ Data folder: {os.path.exists(DATA_DIR)}")
print(f"✓ Annotations: {os.path.exists(ANNOTATIONS_DIR)} ({len(os.listdir(ANNOTATIONS_DIR)) if os.path.exists(ANNOTATIONS_DIR) else 0} files)")
print(f"✓ Images: {os.path.exists(IMAGES_DIR)} ({len(os.listdir(IMAGES_DIR)) if os.path.exists(IMAGES_DIR) else 0} files)")
print(f"✓ YOLO Format: {os.path.exists(YOLO_DIR)}")

if os.path.exists(YOLO_DIR):
    train_imgs = os.path.join(YOLO_DIR, "images", "train")
    val_imgs = os.path.join(YOLO_DIR, "images", "val")
    if os.path.exists(train_imgs):
        print(f"  ├─ Training images: {len(os.listdir(train_imgs))}")
    if os.path.exists(val_imgs):
        print(f"  └─ Validation images: {len(os.listdir(val_imgs))}")

print("\n🤖 MODEL CHECK:")
print(f"✓ Trained model exists: {os.path.exists(TRAINED_MODEL)}")

if os.path.exists(TRAINED_MODEL):
    size_mb = os.path.getsize(TRAINED_MODEL) / (1024*1024)
    print(f"  ├─ Model size: {size_mb:.1f} MB")
    print(f"  └─ Model ready to use!")
else:
    print(f"  └─ ❌ Model not found at: {TRAINED_MODEL}")

print("\n📊 TRAINING STATUS:")
runs_dir = os.path.join(BASE_DIR, "runs/detect")
if os.path.exists(runs_dir):
    training_runs = [d for d in os.listdir(runs_dir) if os.path.isdir(os.path.join(runs_dir, d))]
    print(f"✓ Training runs found: {len(training_runs)}")
    for run in training_runs[-3:]:  # Show last 3 runs
        run_path = os.path.join(runs_dir, run)
        weights_path = os.path.join(run_path, "weights")
        if os.path.exists(weights_path):
            best = os.path.exists(os.path.join(weights_path, "best.pt"))
            last = os.path.exists(os.path.join(weights_path, "last.pt"))
            print(f"  ├─ {run}: best.pt={best}, last.pt={last}")
else:
    print("❌ No training runs found")

print("\n🔧 PYTORCH CHECK:")
print(f"✓ PyTorch version: {torch.__version__}")
print(f"✓ CUDA available: {torch.cuda.is_available()}")

print("\n" + "=" * 60)
print("📋 NEXT STEPS:")
print("=" * 60)
if not os.path.exists(TRAINED_MODEL):
    print("❌ Trained model not found!")
    print("\n1. Run training: python train_model.py")
    print("2. Wait for training to complete (1-3 hours)")
    print("3. Check console output for training progress")
    print("4. Once done, trained model will be at:")
    print(f"   {TRAINED_MODEL}")
    print("5. Then reload the web app and test detection")
else:
    print("✅ Trained model is ready!")
    print("\nWhat to do:")
    print("1. Restart the Flask app: python app.py")
    print("2. Upload test images with license plates")
    print("3. Check debug info if detection fails")

print("\n" + "=" * 60)
