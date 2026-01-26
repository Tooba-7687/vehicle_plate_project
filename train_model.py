import torch
import cv2
import os
import matplotlib.pyplot as plt

# Load YOLOv5 pretrained model
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
model.conf = 0.4

# Image folder
IMAGE_DIR = r"C:\Users\Administrator\Desktop\vehicle_plate_project\data\images"

# Get first image
image_files = [f for f in os.listdir(IMAGE_DIR) if f.endswith(('.jpg', '.png', '.jpeg'))]
image_path = os.path.join(IMAGE_DIR, image_files[0])

# Read image
img = cv2.imread(image_path)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Run detection
results = model(img_rgb)

# Show result
results.show()

# Save result
os.makedirs("outputs", exist_ok=True)
results.save(save_dir="outputs")

print("✅ Detection completed and saved")
