#!/usr/bin/env python3
"""
Test script to check if all required imports work correctly.
This helps identify any installation or compatibility issues.
"""

import sys
print(f"Python version: {sys.version}")
print("Testing imports...\n")

# Test basic imports
try:
    import numpy as np
    print("✅ NumPy imported successfully")
except ImportError as e:
    print(f"❌ NumPy import failed: {e}")

try:
    import cv2
    print(f"✅ OpenCV imported successfully (version: {cv2.__version__})")
except ImportError as e:
    print(f"❌ OpenCV import failed: {e}")

try:
    from PyQt5.QtWidgets import QApplication
    print("✅ PyQt5 imported successfully")
except ImportError as e:
    print(f"❌ PyQt5 import failed: {e}")

try:
    from PIL import Image
    print("✅ Pillow imported successfully")
except ImportError as e:
    print(f"❌ Pillow import failed: {e}")

# Test YOLOv8 import (this might fail due to torch issues)
try:
    from ultralytics import YOLO
    print("✅ Ultralytics imported successfully")
    
    # Try to create a YOLO model
    try:
        model = YOLO("yolov8n.pt")
        print("✅ YOLO model loaded successfully")
    except Exception as e:
        print(f"⚠️ YOLO model loading failed: {e}")
        
except ImportError as e:
    print(f"❌ Ultralytics import failed: {e}")

print("\n" + "="*50)
print("Import test completed!")