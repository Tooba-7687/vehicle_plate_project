"""
Utility functions for vehicle plate detection
"""

import os
import cv2
import numpy as np
from logger import logger

def is_valid_image_file(filepath):
    """
    Validate if file is a readable image
    
    Args:
        filepath (str): Path to file
    
    Returns:
        bool: True if valid image, False otherwise
    """
    try:
        img = cv2.imread(filepath)
        if img is None:
            return False
        if img.size == 0:
            return False
        return True
    except Exception as e:
        logger.error(f"Error validating image: {e}")
        return False

def get_image_size(filepath):
    """Get image dimensions"""
    try:
        img = cv2.imread(filepath)
        if img is None:
            return None
        return img.shape
    except Exception as e:
        logger.error(f"Error getting image size: {e}")
        return None

def resize_image(image, target_size=640):
    """
    Resize image while maintaining aspect ratio
    
    Args:
        image: CV2 image
        target_size: Maximum size for longest dimension
    
    Returns:
        Resized image
    """
    try:
        height, width = image.shape[:2]
        max_dim = max(height, width)
        
        if max_dim > target_size:
            scale = target_size / max_dim
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        
        return image
    except Exception as e:
        logger.error(f"Error resizing image: {e}")
        return image

def draw_detection_box(image, bbox, text, confidence, color=(0, 255, 0), thickness=2):
    """
    Draw detection box with text on image
    
    Args:
        image: CV2 image
        bbox: Bounding box [x1, y1, x2, y2]
        text: Text to display
        confidence: Confidence score (0-1)
        color: RGB color tuple
        thickness: Line thickness
    
    Returns:
        Modified image
    """
    try:
        x1, y1, x2, y2 = map(int, bbox)
        
        # Draw rectangle
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        
        # Draw text background
        text_label = f"{text} ({confidence:.1%})"
        font_scale = 0.7
        font_thickness = 2
        text_size = cv2.getTextSize(text_label, cv2.FONT_HERSHEY_SIMPLEX, 
                                    font_scale, font_thickness)[0]
        
        # Text background
        cv2.rectangle(image, (x1, y1 - 25), (x1 + text_size[0], y1), color, -1)
        cv2.putText(image, text_label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), font_thickness)
        
        return image
    except Exception as e:
        logger.error(f"Error drawing detection box: {e}")
        return image

def save_image(image, filepath):
    """Save image to file"""
    try:
        os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
        cv2.imwrite(filepath, image)
        logger.info(f"✅ Image saved: {filepath}")
        return True
    except Exception as e:
        logger.error(f"Error saving image: {e}")
        return False

def calculate_iou(box1, box2):
    """
    Calculate Intersection over Union (IoU) between two boxes
    
    Args:
        box1, box2: [x1, y1, x2, y2] format
    
    Returns:
        IoU score (0-1)
    """
    try:
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        # Calculate intersection area
        xi_min = max(x1_min, x2_min)
        yi_min = max(y1_min, y2_min)
        xi_max = min(x1_max, x2_max)
        yi_max = min(y1_max, y2_max)
        
        inter_area = max(0, xi_max - xi_min) * max(0, yi_max - yi_min)
        
        # Calculate union area
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area
        
        # Calculate IoU
        iou = inter_area / union_area if union_area > 0 else 0
        return iou
    except Exception as e:
        logger.error(f"Error calculating IoU: {e}")
        return 0

def nms_boxes(boxes, scores, iou_threshold=0.5):
    """
    Non-Maximum Suppression to remove overlapping boxes
    
    Args:
        boxes: List of [x1, y1, x2, y2]
        scores: List of confidence scores
        iou_threshold: IoU threshold for suppression
    
    Returns:
        Indices of boxes to keep
    """
    try:
        if len(boxes) == 0:
            return []
        
        # Sort by score
        sorted_indices = np.argsort(scores)[::-1]
        keep = []
        
        while len(sorted_indices) > 0:
            current = sorted_indices[0]
            keep.append(current)
            
            if len(sorted_indices) == 1:
                break
            
            # Calculate IoU with remaining boxes
            current_box = boxes[current]
            remaining_boxes = [boxes[i] for i in sorted_indices[1:]]
            
            ious = [calculate_iou(current_box, box) for box in remaining_boxes]
            
            # Keep boxes with IoU below threshold
            sorted_indices = sorted_indices[1:][np.array(ious) < iou_threshold]
        
        return keep
    except Exception as e:
        logger.error(f"Error in NMS: {e}")
        return list(range(len(boxes)))

def format_confidence(conf, percentage=True):
    """Format confidence score for display"""
    if percentage:
        return f"{conf * 100:.1f}%"
    return f"{conf:.4f}"

def get_color_by_confidence(confidence, low=(255, 0, 0), mid=(255, 255, 0), high=(0, 255, 0)):
    """Get color based on confidence score"""
    if confidence < 0.5:
        # Red to Yellow
        ratio = confidence * 2
        return (int(low[0]), int(low[1] + (mid[1] - low[1]) * ratio), 0)
    else:
        # Yellow to Green
        ratio = (confidence - 0.5) * 2
        return (0, int(255 - ratio * 255), int(high[2]))
