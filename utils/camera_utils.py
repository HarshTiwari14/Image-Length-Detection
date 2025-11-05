"""
Camera Utilities
===============

This module provides utilities for camera operations, video capture,
and frame processing for the object measurement application.

Functions:
    - get_available_cameras: List available camera devices
    - create_camera_capture: Create optimized camera capture object
    - resize_frame: Resize frame while maintaining aspect ratio
    - improve_frame_quality: Apply image enhancement filters
    - save_frame: Save frame to file with metadata
"""

import cv2
import numpy as np
import time
import os
from datetime import datetime


def get_available_cameras(max_cameras=5):
    """
    Detect available camera devices on the system.
    
    Args:
        max_cameras (int): Maximum number of cameras to check
        
    Returns:
        list: List of available camera indices
    """
    available_cameras = []
    
    for i in range(max_cameras):
        try:
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    available_cameras.append(i)
                cap.release()
        except:
            continue
            
    return available_cameras


def create_camera_capture(camera_index=0, width=640, height=480, fps=30):
    """
    Create an optimized camera capture object.
    
    Args:
        camera_index (int): Camera device index
        width (int): Frame width
        height (int): Frame height  
        fps (int): Frames per second
        
    Returns:
        cv2.VideoCapture: Configured camera capture object or None
    """
    try:
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            return None
            
        # Set camera properties for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        
        # Set buffer size to reduce latency
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        # Enable auto exposure and focus if available
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
        
        return cap
        
    except Exception as e:
        print(f"❌ Error creating camera capture: {e}")
        return None


def resize_frame(frame, max_width=800, max_height=600, maintain_aspect=True):
    """
    Resize frame while optionally maintaining aspect ratio.
    
    Args:
        frame (numpy.ndarray): Input frame
        max_width (int): Maximum width
        max_height (int): Maximum height
        maintain_aspect (bool): Whether to maintain aspect ratio
        
    Returns:
        numpy.ndarray: Resized frame
    """
    if frame is None:
        return None
        
    height, width = frame.shape[:2]
    
    if width <= max_width and height <= max_height:
        return frame
        
    if maintain_aspect:
        # Calculate scaling factor to fit within bounds
        scale_x = max_width / width
        scale_y = max_height / height
        scale = min(scale_x, scale_y)
        
        new_width = int(width * scale)
        new_height = int(height * scale)
    else:
        new_width = max_width
        new_height = max_height
    
    return cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)


def improve_frame_quality(frame, enhance_brightness=False, enhance_contrast=False, 
                         reduce_noise=False, sharpen=False):
    """
    Apply image enhancement filters to improve frame quality.
    
    Args:
        frame (numpy.ndarray): Input frame
        enhance_brightness (bool): Apply brightness/gamma correction
        enhance_contrast (bool): Apply contrast enhancement
        reduce_noise (bool): Apply noise reduction
        sharpen (bool): Apply sharpening filter
        
    Returns:
        numpy.ndarray: Enhanced frame
    """
    if frame is None:
        return None
        
    enhanced = frame.copy()
    
    # Brightness and gamma correction
    if enhance_brightness:
        # Convert to LAB color space for better brightness adjustment
        lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Merge channels and convert back to BGR
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    
    # Contrast enhancement
    if enhance_contrast:
        # Convert to float for precise calculations
        enhanced = enhanced.astype(np.float64)
        enhanced = enhanced * 1.2  # Increase contrast
        enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
    
    # Noise reduction
    if reduce_noise:
        enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)
    
    # Sharpening
    if sharpen:
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        enhanced = cv2.filter2D(enhanced, -1, kernel)
    
    return enhanced


def save_frame(frame, filename=None, output_dir="captured_frames", add_timestamp=True):
    """
    Save frame to file with optional metadata.
    
    Args:
        frame (numpy.ndarray): Frame to save
        filename (str): Custom filename (optional)
        output_dir (str): Output directory
        add_timestamp (bool): Add timestamp to filename
        
    Returns:
        str: Path to saved file or None if failed
    """
    if frame is None:
        return None
        
    try:
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate filename if not provided
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"captured_frame_{timestamp}.jpg"
        elif add_timestamp and not filename.endswith(('.jpg', '.jpeg', '.png')):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{filename}_{timestamp}.jpg"
        elif not filename.endswith(('.jpg', '.jpeg', '.png')):
            filename += ".jpg"
            
        filepath = os.path.join(output_dir, filename)
        
        # Save frame with high quality
        cv2.imwrite(filepath, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        return filepath
        
    except Exception as e:
        print(f"❌ Error saving frame: {e}")
        return None


def get_camera_info(camera_index=0):
    """
    Get information about a camera device.
    
    Args:
        camera_index (int): Camera device index
        
    Returns:
        dict: Camera information or None if not available
    """
    try:
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            return None
            
        info = {
            "index": camera_index,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "brightness": cap.get(cv2.CAP_PROP_BRIGHTNESS),
            "contrast": cap.get(cv2.CAP_PROP_CONTRAST),
            "saturation": cap.get(cv2.CAP_PROP_SATURATION),
            "auto_exposure": cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
        }
        
        cap.release()
        return info
        
    except Exception as e:
        print(f"❌ Error getting camera info: {e}")
        return None


def create_frame_grid(frames, grid_cols=2):
    """
    Create a grid layout from multiple frames for comparison.
    
    Args:
        frames (list): List of frames to arrange
        grid_cols (int): Number of columns in grid
        
    Returns:
        numpy.ndarray: Combined grid frame
    """
    if not frames:
        return None
        
    # Ensure all frames have the same size
    target_height, target_width = frames[0].shape[:2]
    
    normalized_frames = []
    for frame in frames:
        if frame.shape[:2] != (target_height, target_width):
            frame = cv2.resize(frame, (target_width, target_height))
        normalized_frames.append(frame)
    
    # Calculate grid dimensions
    grid_rows = (len(normalized_frames) + grid_cols - 1) // grid_cols
    
    # Create grid
    rows = []
    for i in range(grid_rows):
        row_frames = []
        for j in range(grid_cols):
            idx = i * grid_cols + j
            if idx < len(normalized_frames):
                row_frames.append(normalized_frames[idx])
            else:
                # Create blank frame for empty slots
                blank = np.zeros_like(normalized_frames[0])
                row_frames.append(blank)
        
        row = np.hstack(row_frames)
        rows.append(row)
    
    return np.vstack(rows)


class CameraManager:
    """
    Manager class for handling multiple cameras and capture settings.
    """
    
    def __init__(self):
        self.cameras = {}
        self.active_camera = None
        
    def add_camera(self, camera_index, name=None):
        """Add a camera to the manager."""
        if name is None:
            name = f"Camera_{camera_index}"
            
        cap = create_camera_capture(camera_index)
        if cap:
            self.cameras[name] = {
                "capture": cap,
                "index": camera_index,
                "active": False
            }
            return True
        return False
        
    def set_active_camera(self, name):
        """Set the active camera by name."""
        if name in self.cameras:
            self.active_camera = name
            self.cameras[name]["active"] = True
            
            # Deactivate other cameras
            for cam_name in self.cameras:
                if cam_name != name:
                    self.cameras[cam_name]["active"] = False
            return True
        return False
        
    def get_frame(self, camera_name=None):
        """Get frame from specified camera or active camera."""
        if camera_name is None:
            camera_name = self.active_camera
            
        if camera_name and camera_name in self.cameras:
            cap = self.cameras[camera_name]["capture"]
            ret, frame = cap.read()
            return frame if ret else None
        return None
        
    def release_all(self):
        """Release all camera resources."""
        for cam_data in self.cameras.values():
            if cam_data["capture"]:
                cam_data["capture"].release()
        self.cameras.clear()
        self.active_camera = None