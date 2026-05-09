"""
Configuration file for Vehicle Plate Detection project
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Base directory
BASE_DIR = Path(__file__).parent.resolve()

# Flask Configuration
DEBUG = os.getenv('DEBUG', 'False').lower() == 'true'
UPLOAD_FOLDER = os.getenv('UPLOAD_FOLDER', os.path.join(BASE_DIR, 'static', 'uploads'))
MAX_UPLOAD_SIZE = int(os.getenv('MAX_UPLOAD_SIZE', 50 * 1024 * 1024))  # 50 MB
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# Model Configuration
MODEL_PATH = os.getenv('MODEL_PATH', os.path.join(BASE_DIR, 'runs', 'detect', 'license_plate_detector', 'weights', 'best.pt'))
FALLBACK_MODEL = 'yolov5s.pt'
CONFIDENCE_THRESHOLD = float(os.getenv('CONFIDENCE_THRESHOLD', 0.15))

# OCR Configuration
OCR_CONFIDENCE_THRESHOLD = float(os.getenv('OCR_CONFIDENCE_THRESHOLD', 0.20))
OCR_PRIORITY = ['paddle', 'tesseract', 'easyocr']  # Priority order for OCR engines

# Tesseract Configuration (Windows specific)
TESSERACT_PATH = os.getenv('TESSERACT_PATH', r'C:\Program Files\Tesseract-OCR\tesseract.exe')

# Logging Configuration
LOG_DIR = os.path.join(BASE_DIR, 'logs')
LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# YOLO Training Configuration
EPOCHS = int(os.getenv('EPOCHS', 50))
BATCH_SIZE = int(os.getenv('BATCH_SIZE', 8))
IMAGE_SIZE = int(os.getenv('IMAGE_SIZE', 640))
PATIENCE = int(os.getenv('PATIENCE', 20))

# Data paths
DATA_DIR = os.path.join(BASE_DIR, 'data')
ANNOTATIONS_DIR = os.path.join(DATA_DIR, 'annotations')
IMAGES_DIR = os.path.join(DATA_DIR, 'images')
YOLO_DIR = os.path.join(DATA_DIR, 'yolo_format')

# Create necessary directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
