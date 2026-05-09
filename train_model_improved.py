"""
Training script for YOLOv5 license plate detection model
Uses configuration from config.py for all parameters
"""

import torch
import cv2
import os
import xml.etree.ElementTree as ET
from pathlib import Path
import shutil
from ultralytics import YOLO
from logger import logger
from config import (
    DATA_DIR, ANNOTATIONS_DIR, IMAGES_DIR, YOLO_DIR,
    EPOCHS, BATCH_SIZE, IMAGE_SIZE, PATIENCE
)

def convert_xml_to_yolo():
    """Convert XML annotations to YOLO format"""
    logger.info("🔄 Starting XML to YOLO format conversion...")
    
    # Create YOLO dataset structure
    logger.info("📁 Creating YOLO dataset structure...")
    for split in ['train', 'val']:
        os.makedirs(os.path.join(YOLO_DIR, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(YOLO_DIR, 'labels', split), exist_ok=True)
    
    # Get XML files
    xml_files = sorted([f for f in os.listdir(ANNOTATIONS_DIR) if f.endswith('.xml')])
    
    if not xml_files:
        logger.error("❌ No XML files found in annotations directory")
        return 0
    
    logger.info(f"📋 Found {len(xml_files)} XML annotation files")
    
    converted_count = 0
    skipped_count = 0
    
    for idx, xml_file in enumerate(xml_files):
        try:
            xml_path = os.path.join(ANNOTATIONS_DIR, xml_file)
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            # Get image dimensions
            width_elem = root.find('size/width')
            height_elem = root.find('size/height')
            
            if width_elem is None or height_elem is None:
                logger.warning(f"⚠️ Missing size in {xml_file}, skipping...")
                skipped_count += 1
                continue
            
            width = int(width_elem.text)
            height = int(height_elem.text)
            
            # Get image filename
            image_name = root.find('filename').text
            image_path = os.path.join(IMAGES_DIR, image_name)
            
            if not os.path.exists(image_path):
                logger.warning(f"⚠️ Image not found: {image_path}")
                skipped_count += 1
                continue
            
            # Determine split (80% train, 20% val)
            split = 'train' if idx % 5 != 0 else 'val'
            
            # Copy image
            dest_img = os.path.join(YOLO_DIR, 'images', split, image_name)
            shutil.copy(image_path, dest_img)
            
            # Convert annotations to YOLO format
            yolo_labels = []
            for obj in root.findall('object'):
                bbox = obj.find('bndbox')
                if bbox is None:
                    continue
                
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
            
            converted_count += 1
            
            if (idx + 1) % 50 == 0:
                logger.info(f"✓ Processed {idx + 1}/{len(xml_files)}")
        
        except Exception as e:
            logger.error(f"❌ Error processing {xml_file}: {e}")
            skipped_count += 1
            continue
    
    logger.info(f"✅ Conversion complete: {converted_count} converted, {skipped_count} skipped")
    return converted_count

def create_dataset_yaml():
    """Create dataset.yaml for YOLO training"""
    logger.info("📝 Creating dataset.yaml...")
    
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
    
    logger.info(f"✅ dataset.yaml created at {yaml_path}")
    return yaml_path

def train_model(yaml_path):
    """Train YOLOv5 model"""
    logger.info("=" * 60)
    logger.info("🚀 Starting YOLOv5 training...")
    logger.info("=" * 60)
    logger.info(f"📋 Training configuration:")
    logger.info(f"   - Epochs: {EPOCHS}")
    logger.info(f"   - Batch Size: {BATCH_SIZE}")
    logger.info(f"   - Image Size: {IMAGE_SIZE}")
    logger.info(f"   - Patience: {PATIENCE}")
    logger.info(f"   - GPU Available: {torch.cuda.is_available()}")
    logger.info("=" * 60)
    
    try:
        # Load pretrained model
        model = YOLO('yolov5s.pt')
        
        # Train
        results = model.train(
            data=yaml_path,
            epochs=EPOCHS,
            imgsz=IMAGE_SIZE,
            batch=BATCH_SIZE,
            patience=PATIENCE,
            device=0 if torch.cuda.is_available() else 'cpu',
            save=True,
            verbose=True,
            project='runs/detect',
            name='license_plate_detector',
            exist_ok=True
        )
        
        logger.info("✅ Training completed successfully!")
        logger.info(f"📊 Results saved to: runs/detect/license_plate_detector")
        
        return results
    
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

def validate_dataset():
    """Validate dataset before training"""
    logger.info("🔍 Validating dataset...")
    
    # Check if data directory exists
    if not os.path.exists(DATA_DIR):
        logger.error(f"❌ Data directory not found: {DATA_DIR}")
        return False
    
    # Check if annotations exist
    if not os.path.exists(ANNOTATIONS_DIR) or len(os.listdir(ANNOTATIONS_DIR)) == 0:
        logger.error(f"❌ No annotations found in {ANNOTATIONS_DIR}")
        return False
    
    # Check if images exist
    if not os.path.exists(IMAGES_DIR) or len(os.listdir(IMAGES_DIR)) == 0:
        logger.error(f"❌ No images found in {IMAGES_DIR}")
        return False
    
    logger.info(f"✅ Dataset validation passed:")
    logger.info(f"   - Annotations: {len(os.listdir(ANNOTATIONS_DIR))}")
    logger.info(f"   - Images: {len(os.listdir(IMAGES_DIR))}")
    
    return True

def main():
    """Main training pipeline"""
    logger.info("🎯 Starting license plate detection model training pipeline...")
    
    # Validate dataset
    if not validate_dataset():
        logger.error("❌ Dataset validation failed. Aborting training.")
        return
    
    # Convert XML to YOLO format
    converted = convert_xml_to_yolo()
    if converted == 0:
        logger.error("❌ No images were converted. Aborting training.")
        return
    
    # Create dataset.yaml
    yaml_path = create_dataset_yaml()
    
    # Train model
    results = train_model(yaml_path)
    
    if results is not None:
        logger.info("=" * 60)
        logger.info("✅ Training pipeline completed successfully!")
        logger.info("=" * 60)
        logger.info("\n📝 Next steps:")
        logger.info("1. Test the model: python TEST_MODEL.py")
        logger.info("2. Run the web app: python app_improved.py")
        logger.info("=" * 60)
    else:
        logger.error("❌ Training pipeline failed")

if __name__ == "__main__":
    main()
