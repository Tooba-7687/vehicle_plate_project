# 🚗 Vehicle Plate Detection System

Advanced automatic license plate detection and OCR recognition using YOLOv5 and multiple OCR engines (PaddleOCR, Tesseract, EasyOCR).

## Features

✅ **License Plate Detection** - YOLOv5-based custom model for accurate plate detection
✅ **Multi-Engine OCR** - Cascading OCR with PaddleOCR → Tesseract → EasyOCR
✅ **Web Interface** - Easy-to-use Flask web application with dark/light theme
✅ **Advanced Preprocessing** - CLAHE contrast enhancement, bilateral filtering, adaptive thresholding
✅ **Confidence Metrics** - Detection and OCR confidence scores
✅ **Error Handling** - Robust error handling and fallback mechanisms
✅ **Logging System** - Comprehensive logging for debugging

## Requirements

- Python 3.8+
- CUDA 11.8+ (optional, for GPU acceleration)
- Tesseract-OCR (optional, for Tesseract OCR engine)

## Installation

### 1. Clone and Setup

```bash
git clone <your-repo-url>
cd vehicle_plate_project
```

### 2. Create Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Tesseract (Optional)

For better OCR results, install Tesseract-OCR:

**Windows:**
- Download installer from https://github.com/UB-Mannheim/tesseract/wiki
- Install to: `C:\Program Files\Tesseract-OCR`

**Linux:**
```bash
sudo apt-get install tesseract-ocr
```

**Mac:**
```bash
brew install tesseract
```

### 5. Configure Environment

Create a `.env` file in the project root:

```env
# Flask
DEBUG=False
UPLOAD_FOLDER=static/uploads
MAX_UPLOAD_SIZE=52428800

# Model
CONFIDENCE_THRESHOLD=0.15
MODEL_PATH=runs/detect/license_plate_detector/weights/best.pt

# OCR
OCR_CONFIDENCE_THRESHOLD=0.20

# Tesseract (Windows only)
TESSERACT_PATH=C:\Program Files\Tesseract-OCR\tesseract.exe

# Logging
LOG_LEVEL=INFO

# Training
EPOCHS=50
BATCH_SIZE=8
```

## Usage

### 1. Web Application

Start the Flask server:

```bash
python app.py
```

Visit: `http://localhost:5000`

Upload an image containing a vehicle license plate and click "Detect Plate" to see results.

### 2. Training the Model

If you have training data (images + XML annotations):

```bash
python train_model.py
```

**Data structure expected:**
```
data/
├── images/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── annotations/
    ├── image1.xml
    ├── image2.xml
    └── ...
```

### 3. Testing the Model

Test on a single image:

```bash
python TEST_MODEL.py
```

### 4. Check Project Status

```bash
python CHECK_STATUS.py
```

## Project Structure

```
vehicle_plate_project/
├── app.py                          # Main Flask application
├── config.py                       # Configuration management
├── logger.py                       # Logging setup
├── train_model.py                  # Model training script
├── TEST_MODEL.py                   # Model testing script
├── CHECK_STATUS.py                 # Project status check
├── requirements.txt                # Python dependencies
├── .env                           # Environment variables (create locally)
├── .gitignore                      # Git ignore rules
├── data/
│   ├── images/                    # Raw training images
│   ├── annotations/               # XML annotations
│   └── yolo_format/              # YOLO format converted data
├── static/
│   ├── uploads/                  # Uploaded images storage
│   └── style.css                 # Web interface styling
├── templates/
│   └── index.html                # Web interface HTML
├── runs/                          # Training outputs and weights
├── logs/                          # Application logs
└── outputs/                       # Processing outputs
```

## Model Details

### Detection Model
- **Architecture:** YOLOv5s (Small)
- **Input Size:** 640×640
- **Training Epochs:** 50 (default)
- **Batch Size:** 8 (default)
- **Confidence Threshold:** 0.15

### OCR Priority Chain
1. **PaddleOCR** - Best for license plates, especially Asian characters
2. **Tesseract** - Good for English plates, lightweight
3. **EasyOCR** - Fallback, supports multiple languages

## Configuration

All settings can be configured via:

1. **`config.py`** - Code-level defaults
2. **`.env` file** - Environment variable overrides
3. **Runtime parameters** - For advanced users

### Key Configuration Options

| Variable | Default | Description |
|----------|---------|-------------|
| `CONFIDENCE_THRESHOLD` | 0.15 | Detection confidence threshold |
| `OCR_CONFIDENCE_THRESHOLD` | 0.20 | OCR confidence threshold |
| `MAX_UPLOAD_SIZE` | 50 MB | Maximum upload file size |
| `EPOCHS` | 50 | Training epochs |
| `BATCH_SIZE` | 8 | Training batch size |
| `LOG_LEVEL` | INFO | Logging verbosity |

## Troubleshooting

### Issue: "Model not found"
- Ensure you've trained the model first: `python train_model.py`
- Check `MODEL_PATH` in config.py

### Issue: "Tesseract not found"
- Install Tesseract-OCR (see Installation section)
- Update `TESSERACT_PATH` in `.env`

### Issue: No detections found
- Lower `CONFIDENCE_THRESHOLD` in `.env`
- Ensure image has clear license plate
- Check if training data was insufficient

### Issue: Poor OCR accuracy
- Check if image has adequate lighting
- Ensure license plate is in focus
- Try different OCR engines (configured in code)

## Performance Tips

1. **GPU Acceleration** - Install CUDA for 5-10x faster detection
2. **Batch Processing** - Process multiple images for better throughput
3. **Model Optimization** - Consider YOLOv5n for faster inference
4. **Caching** - Results are logged to `detected_license_plates.txt`

## API Endpoints

### POST /
Upload image and detect license plates

**Request:**
```
Content-Type: multipart/form-data
image: <file>
```

**Response:**
- Detected plate text
- Detection confidence (%)
- OCR confidence (%)
- Annotated image

## Logs

Logs are stored in the `logs/` directory:
- `app.log` - Application logs
- Console output shows real-time status

View logs:
```bash
# Linux/Mac
tail -f logs/app.log

# Windows
Get-Content logs/app.log -Tail 20 -Wait
```

## Future Improvements

- [ ] Batch processing API
- [ ] Database integration for results
- [ ] WebSocket support for real-time processing
- [ ] Model quantization for faster inference
- [ ] Multi-language plate support
- [ ] Confidence threshold auto-tuning
- [ ] Result export (CSV, JSON)
- [ ] Docker containerization

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add improvement'`)
4. Push to branch (`git push origin feature/improvement`)
5. Create Pull Request

## License

This project is licensed under the MIT License - see LICENSE file for details.

## Support

For issues, questions, or suggestions:
1. Check the [Troubleshooting](#troubleshooting) section
2. Review logs in `logs/app.log`
3. Open an issue on GitHub

## Acknowledgments

- [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5)
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- [EasyOCR](https://github.com/JaidedAI/EasyOCR)
- [Tesseract-OCR](https://github.com/UB-Mannheim/tesseract)
