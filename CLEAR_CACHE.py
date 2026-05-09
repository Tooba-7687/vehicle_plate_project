"""
Clear deprecated PyTorch cache to fix compatibility issues
"""
import os
import shutil
from pathlib import Path

print("🧹 Clearing PyTorch Hub Cache...")

# Find and clear cache
cache_dir = Path.home() / ".cache" / "torch" / "hub"

if cache_dir.exists():
    print(f"Found cache at: {cache_dir}")
    
    # Backup and remove old ultralytics_yolov5_master if it exists
    old_yolo = cache_dir / "ultralytics_yolov5_master"
    if old_yolo.exists():
        backup_path = cache_dir / "ultralytics_yolov5_master.backup"
        print(f"Moving old YOLOv5 cache to backup...")
        if backup_path.exists():
            shutil.rmtree(backup_path)
        shutil.move(str(old_yolo), str(backup_path))
        print(f"✓ Backed up to: {backup_path}")
    
    print("✅ Cache cleared! Fresh YOLOv5 will be downloaded on next use.")
else:
    print(f"Cache directory not found at: {cache_dir}")

print("\n📝 Next steps:")
print("1. Run: python TEST_MODEL.py")
print("2. Or restart Flask: python app.py")
print("3. Cache will be automatically updated on first run")
