import torch
import cv2
import os
import xml.etree.ElementTree as ET
from pathlib import Path
import shutil
from ultralytics import YOLO

# Paths (use relative paths from script directory)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ANNOTATIONS_DIR = os.path.join(DATA_DIR, "annotations")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
YOLO_DIR = os.path.join(DATA_DIR, "yolo_format")

# Create YOLO dataset structure
print("📁 Creating YOLO dataset structure...")
for split in ['train', 'val']:
    os.makedirs(os.path.join(YOLO_DIR, 'images', split), exist_ok=True)
    os.makedirs(os.path.join(YOLO_DIR, 'labels', split), exist_ok=True)

# Convert XML annotations to YOLO format
print("🔄 Converting XML to YOLO format...")
xml_files = sorted([f for f in os.listdir(ANNOTATIONS_DIR) if f.endswith('.xml')])

for idx, xml_file in enumerate(xml_files):
    xml_path = os.path.join(ANNOTATIONS_DIR, xml_file)
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    # Get image dimensions
    width = int(root.find('size/width').text)
    height = int(root.find('size/height').text)
    
    # Get image filename
    image_name = root.find('filename').text
    image_path = os.path.join(IMAGES_DIR, image_name)
    
    if not os.path.exists(image_path):
        print(f"⚠️ Image not found: {image_path}")
        continue
    
    # Split: 80% train, 20% val
    split = 'train' if idx % 5 != 0 else 'val'
    
    # Copy image
    dest_img = os.path.join(YOLO_DIR, 'images', split, image_name)
    shutil.copy(image_path, dest_img)
    
    # Convert annotations
    yolo_labels = []
    for obj in root.findall('object'):
        bbox = obj.find('bndbox')
        xmin = int(bbox.find('xmin').text)
        ymin = int(bbox.find('ymin').text)
        xmax = int(bbox.find('xmax').text)
        ymax = int(bbox.find('ymax').text)
        
        # Convert to YOLO format (normalized center coords)
        center_x = (xmin + xmax) / 2 / width
        center_y = (ymin + ymax) / 2 / height
        w = (xmax - xmin) / width
        h = (ymax - ymin) / height
        
        # Class 0 for licence/plate
        yolo_labels.append(f"0 {center_x:.6f} {center_y:.6f} {w:.6f} {h:.6f}")
    
    # Save YOLO format labels
    label_file = os.path.join(YOLO_DIR, 'labels', split, 
                             Path(image_name).stem + '.txt')
    with open(label_file, 'w') as f:
        f.write('\n'.join(yolo_labels))

print(f"✅ Converted {len(xml_files)} images to YOLO format")

# Create dataset.yaml
# Use forward slashes for YAML compatibility
yolo_path = YOLO_DIR.replace('\\', '/')
yaml_content = f"""path: {yolo_path}
train: images/train
val: images/val

nc: 1
names: ['licence']
"""

yaml_path = os.path.join(YOLO_DIR, 'dataset.yaml')
with open(yaml_path, 'w') as f:
    f.write(yaml_content)

# Train YOLOv5 model on license plate detection
print("\n🚀 Starting YOLOv5 training...")
model = YOLO('yolov5s.pt')  # or start fresh: YOLO('yolov5s.yaml')

results = model.train(
    data=yaml_path,
    epochs=50,
    imgsz=640,
    batch=8,
    patience=20,
    device=0 if torch.cuda.is_available() else 'cpu',
    save=True,
    name='license_plate_detector'
)

print("✅ Training completed!")
print(f"Model saved to: runs/detect/license_plate_detector")
