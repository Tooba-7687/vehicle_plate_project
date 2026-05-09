"""
Project setup and installation helper
"""

import os
import sys
import subprocess
from pathlib import Path
from logger import logger

def check_python_version():
    """Check Python version requirement"""
    logger.info(f"🐍 Python version: {sys.version}")
    if sys.version_info < (3, 8):
        logger.error("❌ Python 3.8+ required")
        return False
    logger.info("✅ Python version OK")
    return True

def check_dependencies():
    """Check if all dependencies are installed"""
    logger.info("\n📋 Checking dependencies...")
    
    required_packages = {
        'flask': 'Flask',
        'torch': 'PyTorch',
        'cv2': 'OpenCV',
        'numpy': 'NumPy',
        'easyocr': 'EasyOCR',
        'ultralytics': 'Ultralytics',
        'paddleocr': 'PaddleOCR',
    }
    
    missing = []
    for module, name in required_packages.items():
        try:
            __import__(module)
            logger.info(f"   ✅ {name}")
        except ImportError:
            logger.warning(f"   ❌ {name} - NOT INSTALLED")
            missing.append(name)
    
    if missing:
        logger.error(f"\n❌ Missing packages: {', '.join(missing)}")
        logger.info("Install with: pip install -r requirements.txt")
        return False
    
    logger.info("\n✅ All dependencies installed!")
    return True

def check_data_structure():
    """Check if required directories exist"""
    logger.info("\n📁 Checking data structure...")
    
    required_dirs = [
        'data/images',
        'data/annotations',
        'static/uploads',
        'templates',
    ]
    
    all_exist = True
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            logger.info(f"   ✅ {dir_path}")
        else:
            logger.warning(f"   ⚠️ {dir_path} - NOT FOUND")
            all_exist = False
    
    if not all_exist:
        logger.info("\n📝 Creating missing directories...")
        for dir_path in required_dirs:
            os.makedirs(dir_path, exist_ok=True)
            logger.info(f"   ✓ Created {dir_path}")
    
    logger.info("✅ Data structure OK")
    return True

def check_models():
    """Check if model files exist"""
    logger.info("\n🤖 Checking model files...")
    
    model_files = {
        'yolov5s.pt': 'YOLOv5s pretrained model',
        'runs/detect/license_plate_detector/weights/best.pt': 'Trained license plate model',
    }
    
    for model_path, description in model_files.items():
        if os.path.exists(model_path):
            size_mb = os.path.getsize(model_path) / (1024 * 1024)
            logger.info(f"   ✅ {description} ({size_mb:.1f} MB)")
        else:
            logger.warning(f"   ⚠️ {description} - NOT FOUND")
    
    logger.info("\n📝 Model notes:")
    logger.info("   - yolov5s.pt will be downloaded on first use")
    logger.info("   - Train custom model: python train_model_improved.py")
    return True

def setup_environment():
    """Setup project environment"""
    logger.info("\n" + "=" * 60)
    logger.info("🚀 VEHICLE PLATE DETECTION - SETUP WIZARD")
    logger.info("=" * 60)
    
    # Check Python
    if not check_python_version():
        return False
    
    # Check dependencies
    if not check_dependencies():
        logger.info("\n📥 Installing dependencies...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    
    # Check data structure
    check_data_structure()
    
    # Check models
    check_models()
    
    # Check environment file
    logger.info("\n⚙️ Checking environment configuration...")
    if not os.path.exists('.env'):
        logger.info("   ℹ️ .env file not found, creating from .env.example")
        if os.path.exists('.env.example'):
            import shutil
            shutil.copy('.env.example', '.env')
            logger.info("   ✅ .env created. Modify as needed.")
        else:
            logger.warning("   ⚠️ .env.example not found")
    else:
        logger.info("   ✅ .env file exists")
    
    logger.info("\n" + "=" * 60)
    logger.info("✅ SETUP COMPLETE!")
    logger.info("=" * 60)
    logger.info("\n📝 Next steps:")
    logger.info("1. Modify .env if needed (optional)")
    logger.info("2. Test setup: python TEST_MODEL_improved.py")
    logger.info("3. Train model: python train_model_improved.py (if you have training data)")
    logger.info("4. Start app: python app_improved.py")
    logger.info("\n📖 Documentation: See README.md")
    logger.info("=" * 60)
    
    return True

if __name__ == "__main__":
    setup_environment()
