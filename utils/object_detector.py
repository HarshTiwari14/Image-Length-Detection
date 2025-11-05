"""
Object Detection Utilities
=========================

This module handles object detection using OpenCV-based methods as primary
and YOLOv8 as fallback. Provides reliable detection without deep learning
dependencies for maximum compatibility.

Functions:
    - detect_objects: Main object detection function
    - filter_detections_by_confidence: Filter results by confidence threshold
    - get_reference_objects: Find potential reference objects
    - is_valid_detection: Validate detection quality
"""

import cv2
import numpy as np
import os

# Try to import YOLOv8, fallback to OpenCV if not available
try:
    from ultralytics import YOLO
    MODEL_PATH = "yolov8n.pt"
    model = YOLO(MODEL_PATH)
    YOLO_AVAILABLE = True
    print(f"✅ YOLOv8 model loaded successfully: {MODEL_PATH}")
except Exception as e:
    print(f"⚠️ YOLOv8 not available, using OpenCV detector: {e}")
    YOLO_AVAILABLE = False
    model = None

# Import OpenCV fallback detector
try:
    from .opencv_detector import detect_objects as opencv_detect
    OPENCV_AVAILABLE = True
    print("✅ OpenCV detector available as fallback")
except Exception as e:
    print(f"❌ OpenCV detector import failed: {e}")
    OPENCV_AVAILABLE = False

# Default confidence threshold
DEFAULT_CONFIDENCE = 0.3

# Reference objects that can be used for measurement calibration
REFERENCE_OBJECT_CLASSES = [
    "book", "cell phone", "laptop", "keyboard", "mouse", 
    "scissors", "bottle", "cup", "bowl", "spoon", "fork",
    "knife", "banana", "apple", "orange", "remote", "clock"
]

# Object classes to prioritize for reference (more standardized sizes)
PRIORITY_REFERENCE_CLASSES = ["book", "cell phone", "laptop", "keyboard"]


def detect_objects(image, confidence_threshold=DEFAULT_CONFIDENCE, max_detections=50):
    """
    Detect objects in an image using YOLOv8 or OpenCV fallback.
    
    Args:
        image (numpy.ndarray): Input image in BGR format
        confidence_threshold (float): Minimum confidence for detections (0.0-1.0)
        max_detections (int): Maximum number of detections to return
        
    Returns:
        list: List of detection dictionaries with keys:
            - bbox: (x1, y1, x2, y2) bounding box coordinates
            - conf: confidence score (0.0-1.0)
            - class: object class name
            - class_id: object class ID
            - area: bounding box area in pixels
    """
    if image is None or image.size == 0:
        print("❌ Invalid input image!")
        return []
    
    # Try YOLOv8 first if available
    if YOLO_AVAILABLE and model is not None:
        try:
            # Run inference
            results = model(image, verbose=False)
            detections = []
            
            for r in results:
                if r.boxes is None:
                    continue
                    
                for box in r.boxes:
                    # Extract box coordinates and info
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    conf = float(box.conf[0].cpu().numpy())
                    cls_id = int(box.cls[0].cpu().numpy())
                    class_name = model.names[cls_id]
                    
                    # Apply confidence filtering
                    if conf < confidence_threshold:
                        continue
                        
                    # Validate bounding box
                    if not is_valid_bounding_box((x1, y1, x2, y2), image.shape):
                        continue
                    
                    # Calculate area
                    area = (x2 - x1) * (y2 - y1)
                    
                    detection = {
                        "bbox": (x1, y1, x2, y2),
                        "conf": conf,
                        "class": class_name,
                        "class_id": cls_id,
                        "area": area
                    }
                    
                    detections.append(detection)
                    
            # Sort by confidence (highest first) and limit results
            detections.sort(key=lambda x: x["conf"], reverse=True)
            detections = detections[:max_detections]
            
            print(f"✅ YOLOv8 detected {len(detections)} objects")
            return detections
            
        except Exception as e:
            print(f"⚠️ YOLOv8 detection failed, falling back to OpenCV: {e}")
    
    # Fallback to OpenCV detector
    if OPENCV_AVAILABLE:
        try:
            detections = opencv_detect(image, confidence_threshold, max_detections)
            print(f"✅ OpenCV detected {len(detections)} objects")
            return detections
        except Exception as e:
            print(f"❌ OpenCV detection failed: {e}")
    
    print("❌ No detection methods available!")
    return []


def filter_detections_by_confidence(detections, min_confidence=0.5):
    """
    Filter detections by minimum confidence threshold.
    
    Args:
        detections (list): List of detection dictionaries
        min_confidence (float): Minimum confidence threshold
        
    Returns:
        list: Filtered list of detections
    """
    return [det for det in detections if det["conf"] >= min_confidence]


def get_reference_objects(detections, prioritize=True):
    """
    Find potential reference objects from detections.
    
    Args:
        detections (list): List of detection dictionaries
        prioritize (bool): Whether to prioritize certain object types
        
    Returns:
        list: List of reference object candidates, sorted by priority/confidence
    """
    reference_candidates = []
    
    for det in detections:
        if det["class"].lower() in [obj.lower() for obj in REFERENCE_OBJECT_CLASSES]:
            reference_candidates.append(det)
    
    if prioritize:
        # Sort by priority class first, then by confidence
        def priority_score(det):
            class_name = det["class"].lower()
            if class_name in [obj.lower() for obj in PRIORITY_REFERENCE_CLASSES]:
                return (1, det["conf"])  # High priority
            else:
                return (0, det["conf"])  # Lower priority
                
        reference_candidates.sort(key=priority_score, reverse=True)
    else:
        # Sort by confidence only
        reference_candidates.sort(key=lambda x: x["conf"], reverse=True)
    
    return reference_candidates


def is_valid_bounding_box(bbox, image_shape):
    """
    Validate if a bounding box is within image boundaries and has reasonable size.
    
    Args:
        bbox (tuple): (x1, y1, x2, y2) bounding box coordinates
        image_shape (tuple): (height, width, channels) of the image
        
    Returns:
        bool: True if bounding box is valid
    """
    x1, y1, x2, y2 = bbox
    height, width = image_shape[:2]
    
    # Check if coordinates are within image bounds
    if x1 < 0 or y1 < 0 or x2 >= width or y2 >= height:
        return False
        
    # Check if box has positive dimensions
    if x2 <= x1 or y2 <= y1:
        return False
        
    # Check minimum size (at least 10x10 pixels)
    if (x2 - x1) < 10 or (y2 - y1) < 10:
        return False
        
    return True


def is_valid_detection(detection, min_area=100):
    """
    Check if a detection meets quality criteria.
    
    Args:
        detection (dict): Detection dictionary
        min_area (int): Minimum bounding box area in pixels
        
    Returns:
        bool: True if detection is valid
    """
    return detection.get("area", 0) >= min_area


def get_detection_summary(detections):
    """
    Get a summary of detections for display.
    
    Args:
        detections (list): List of detection dictionaries
        
    Returns:
        dict: Summary with counts, classes, and confidence stats
    """
    if not detections:
        return {
            "total_count": 0,
            "classes": [],
            "avg_confidence": 0.0,
            "reference_objects": []
        }
    
    classes = list(set(det["class"] for det in detections))
    avg_confidence = sum(det["conf"] for det in detections) / len(detections)
    reference_objects = get_reference_objects(detections)
    
    return {
        "total_count": len(detections),
        "classes": sorted(classes),
        "avg_confidence": round(avg_confidence, 3),
        "reference_objects": len(reference_objects)
    }


def draw_detections(image, detections, show_confidence=True, show_class=True):
    """
    Draw bounding boxes and labels on image.
    
    Args:
        image (numpy.ndarray): Input image
        detections (list): List of detection dictionaries
        show_confidence (bool): Whether to show confidence scores
        show_class (bool): Whether to show class names
        
    Returns:
        numpy.ndarray: Image with drawn detections
    """
    result_image = image.copy()
    
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        conf = det["conf"]
        class_name = det["class"]
        
        # Choose color based on object type
        if class_name.lower() in [obj.lower() for obj in PRIORITY_REFERENCE_CLASSES]:
            color = (0, 255, 0)  # Green for priority reference objects
        elif class_name.lower() in [obj.lower() for obj in REFERENCE_OBJECT_CLASSES]:
            color = (255, 255, 0)  # Yellow for other reference objects
        else:
            color = (255, 0, 0)  # Blue for regular objects
            
        # Draw bounding box
        cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 2)
        
        # Prepare label text
        label_parts = []
        if show_class:
            label_parts.append(class_name)
        if show_confidence:
            label_parts.append(f"{conf:.2f}")
            
        label = " ".join(label_parts)
        
        # Draw label background
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(result_image, (x1, y1 - label_size[1] - 10), 
                     (x1 + label_size[0], y1), color, -1)
        
        # Draw label text
        cv2.putText(result_image, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return result_image
