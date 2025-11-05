"""
Robust Object Detection using OpenCV
===================================

This module provides reliable object detection using OpenCV's computer vision
algorithms including contour detection, template matching, and feature detection.
Designed to work without deep learning dependencies for maximum compatibility.
"""

import cv2
import numpy as np
import os


class SmartObjectDetector:
    """
    Smart object detector using multiple OpenCV techniques
    """
    
    def __init__(self):
        self.class_names = self._get_object_classes()
        self.confidence_threshold = 0.5
        
    def _get_object_classes(self):
        """Common object classes for measurement"""
        return {
            "book": {"color_range": [(0, 30, 30), (25, 255, 255)], "aspect_ratio": (0.6, 1.4)},
            "phone": {"color_range": [(0, 0, 0), (180, 80, 80)], "aspect_ratio": (0.4, 0.8)},
            "laptop": {"color_range": [(0, 0, 20), (180, 50, 100)], "aspect_ratio": (1.2, 2.0)},
            "card": {"color_range": [(0, 0, 200), (180, 30, 255)], "aspect_ratio": (1.4, 1.8)},
            "paper": {"color_range": [(0, 0, 200), (180, 30, 255)], "aspect_ratio": (0.6, 0.8)},
            "bottle": {"color_range": [(0, 50, 50), (180, 255, 200)], "aspect_ratio": (0.2, 0.6)},
            "cup": {"color_range": [(0, 30, 30), (180, 255, 200)], "aspect_ratio": (0.7, 1.3)},
            "mouse": {"color_range": [(0, 0, 30), (180, 80, 120)], "aspect_ratio": (0.5, 1.0)},
            "keyboard": {"color_range": [(0, 0, 30), (180, 60, 120)], "aspect_ratio": (2.5, 4.0)}
        }
        
    def detect_objects(self, image, confidence_threshold=None, max_detections=20):
        """
        Detect objects using advanced OpenCV techniques
        """
        if confidence_threshold is None:
            confidence_threshold = self.confidence_threshold
            
        detections = []
        
        # Convert to different color spaces for better detection
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Edge detection for better contour finding
        edges = cv2.Canny(gray, 50, 150)
        
        # Morphological operations to clean up edges
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Sort contours by area (largest first)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        
        for i, contour in enumerate(contours):
            if len(detections) >= max_detections:
                break
                
            area = cv2.contourArea(contour)
            if area < 2000:  # Skip small contours
                continue
                
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Validate bounding box
            if w < 60 or h < 60:
                continue
                
            # Ensure within image bounds
            x = max(0, x)
            y = max(0, y)
            w = min(w, image.shape[1] - x)
            h = min(h, image.shape[0] - y)
            
            # Calculate features
            aspect_ratio = w / h if h > 0 else 1
            roi = image[y:y+h, x:x+w]
            
            # Classify object based on shape and color
            class_name, confidence = self._classify_object(roi, aspect_ratio, area)
            
            if confidence >= confidence_threshold:
                detection = {
                    "bbox": (x, y, x + w, y + h),
                    "conf": confidence,
                    "class": class_name,
                    "class_id": list(self.class_names.keys()).index(class_name),
                    "area": area
                }
                detections.append(detection)
                
        return detections
        
    def _classify_object(self, roi, aspect_ratio, area):
        """
        Classify object based on visual features
        """
        best_class = "object"
        best_confidence = 0.3
        
        # Convert ROI to HSV for color analysis
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        for class_name, properties in self.class_names.items():
            confidence = 0.0
            
            # Check aspect ratio match
            min_ratio, max_ratio = properties["aspect_ratio"]
            if min_ratio <= aspect_ratio <= max_ratio:
                confidence += 0.4
                
            # Check color distribution
            lower, upper = properties["color_range"]
            mask = cv2.inRange(hsv_roi, np.array(lower), np.array(upper))
            color_percentage = np.count_nonzero(mask) / (roi.shape[0] * roi.shape[1])
            
            if color_percentage > 0.1:  # At least 10% matching color
                confidence += 0.3
                
            # Check size appropriateness
            if class_name in ["book", "laptop", "paper"]:
                if area > 5000:  # Larger objects
                    confidence += 0.2
            elif class_name in ["phone", "card", "mouse"]:
                if 2000 <= area <= 15000:  # Medium objects
                    confidence += 0.2
            else:  # Small objects
                if area <= 10000:
                    confidence += 0.2
                    
            # Additional shape analysis for specific objects
            if class_name == "book" and 0.7 <= aspect_ratio <= 1.3:
                confidence += 0.1
            elif class_name == "phone" and 0.4 <= aspect_ratio <= 0.7:
                confidence += 0.1
            elif class_name == "laptop" and 1.2 <= aspect_ratio <= 2.2:
                confidence += 0.1
                
            if confidence > best_confidence:
                best_confidence = confidence
                best_class = class_name
                
        return best_class, min(best_confidence, 0.95)
        
    def detect_rectangular_objects(self, image):
        """
        Specialized detection for rectangular objects like books, cards, papers
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply adaptive threshold
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY, 11, 2)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        rectangular_objects = []
        
        for contour in contours:
            # Approximate contour to polygon
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Check if it's roughly rectangular (4 corners)
            if len(approx) >= 4:
                area = cv2.contourArea(contour)
                if area > 3000:  # Minimum size for reference objects
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # Check if it's a good rectangle
                    aspect_ratio = w / h
                    rect_area = w * h
                    fill_ratio = area / rect_area
                    
                    if fill_ratio > 0.7:  # At least 70% filled
                        # Classify as reference object
                        if 0.6 <= aspect_ratio <= 0.8:
                            class_name = "paper"  # A4-like
                        elif 1.4 <= aspect_ratio <= 1.8:
                            class_name = "card"   # Credit card-like
                        else:
                            class_name = "book"   # Book-like
                            
                        detection = {
                            "bbox": (x, y, x + w, y + h),
                            "conf": 0.85,
                            "class": class_name,
                            "class_id": 0,
                            "area": area
                        }
                        rectangular_objects.append(detection)
                        
        return rectangular_objects


# Global detector instance
smart_detector = SmartObjectDetector()


def detect_objects(image, confidence_threshold=0.5, max_detections=20):
    """
    Main detection function with fallback strategy
    """
    if image is None or image.size == 0:
        return []
        
    try:
        # Primary detection using smart detector
        detections = smart_detector.detect_objects(image, confidence_threshold, max_detections)
        
        # If few detections, try rectangular object detection
        if len(detections) < 2:
            rect_detections = smart_detector.detect_rectangular_objects(image)
            
            # Merge results, avoiding duplicates
            for rect_det in rect_detections:
                overlap = False
                for det in detections:
                    if _calculate_overlap(rect_det["bbox"], det["bbox"]) > 0.5:
                        overlap = True
                        break
                if not overlap:
                    detections.append(rect_det)
                    
        return detections[:max_detections]
        
    except Exception as e:
        print(f"Detection error: {e}")
        return []


def _calculate_overlap(bbox1, bbox2):
    """Calculate overlap ratio between two bounding boxes"""
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    # Calculate intersection area
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
        
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Calculate union area
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0