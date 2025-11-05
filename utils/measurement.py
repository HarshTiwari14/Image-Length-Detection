"""
Object Measurement Utilities
===========================

This module provides functions for calculating real-world measurements
of objects detected in images using a reference object.

Functions:
    - calculate_pixels_per_cm: Calculate pixel-to-cm ratio using reference
    - measure_object: Calculate object dimensions in centimeters
    - get_reference_dimensions: Get standard dimensions for common objects

Reference Objects and their standard dimensions:
    - A4 Paper: 21.0 cm width x 29.7 cm height
    - Credit Card: 8.56 cm width x 5.4 cm height
    - US Letter: 21.59 cm width x 27.94 cm height
"""

import cv2
import math

# Default known width of reference object (A4 sheet = 21 cm width)
KNOWN_WIDTH_CM = 21.0

# Standard dimensions for common reference objects (width, height in cm)
REFERENCE_OBJECTS = {
    "a4_paper": (21.0, 29.7),
    "credit_card": (8.56, 5.4),
    "us_letter": (21.59, 27.94),
    "business_card": (8.9, 5.1),
    "coin_quarter": (2.426, 2.426),  # US quarter diameter
    "coin_penny": (1.905, 1.905),   # US penny diameter
}


def calculate_pixels_per_cm(ref_bbox, known_width_cm=KNOWN_WIDTH_CM):
    """
    Calculate the pixels per centimeter ratio using a reference object.
    
    Args:
        ref_bbox (tuple): Bounding box of reference object (x1, y1, x2, y2)
        known_width_cm (float): Known width of reference object in centimeters
        
    Returns:
        float: Pixels per centimeter ratio
    """
    x1, y1, x2, y2 = ref_bbox
    pixel_width = x2 - x1
    
    if pixel_width <= 0:
        return 1.0  # Avoid division by zero
        
    return pixel_width / known_width_cm


def measure_object(obj_bbox, pixels_per_cm):
    """
    Calculate the real-world dimensions of an object in centimeters.
    
    Args:
        obj_bbox (tuple): Bounding box of object to measure (x1, y1, x2, y2)
        pixels_per_cm (float): Pixels per centimeter ratio
        
    Returns:
        tuple: (width_cm, height_cm) rounded to 2 decimal places
    """
    x1, y1, x2, y2 = obj_bbox
    
    if pixels_per_cm <= 0:
        return 0.0, 0.0  # Avoid division by zero
        
    width_pixels = x2 - x1
    height_pixels = y2 - y1
    
    width_cm = width_pixels / pixels_per_cm
    height_cm = height_pixels / pixels_per_cm
    
    return round(width_cm, 2), round(height_cm, 2)


def get_reference_dimensions(object_name):
    """
    Get standard dimensions for common reference objects.
    
    Args:
        object_name (str): Name of the reference object
        
    Returns:
        tuple: (width_cm, height_cm) or None if object not found
    """
    return REFERENCE_OBJECTS.get(object_name.lower())


def calculate_area(width_cm, height_cm):
    """
    Calculate the area of an object in square centimeters.
    
    Args:
        width_cm (float): Width in centimeters
        height_cm (float): Height in centimeters
        
    Returns:
        float: Area in square centimeters, rounded to 2 decimal places
    """
    return round(width_cm * height_cm, 2)


def calculate_diagonal(width_cm, height_cm):
    """
    Calculate the diagonal length of a rectangular object.
    
    Args:
        width_cm (float): Width in centimeters
        height_cm (float): Height in centimeters
        
    Returns:
        float: Diagonal length in centimeters, rounded to 2 decimal places
    """
    return round(math.sqrt(width_cm**2 + height_cm**2), 2)


def convert_to_inches(cm_value):
    """
    Convert centimeters to inches.
    
    Args:
        cm_value (float): Value in centimeters
        
    Returns:
        float: Value in inches, rounded to 2 decimal places
    """
    return round(cm_value / 2.54, 2)


def format_measurement_text(width_cm, height_cm, include_area=False, include_inches=False):
    """
    Format measurement text for display.
    
    Args:
        width_cm (float): Width in centimeters
        height_cm (float): Height in centimeters
        include_area (bool): Whether to include area calculation
        include_inches (bool): Whether to include inch conversion
        
    Returns:
        str: Formatted measurement string
    """
    text = f"{width_cm}cm x {height_cm}cm"
    
    if include_area:
        area = calculate_area(width_cm, height_cm)
        text += f" (Area: {area}cm²)"
        
    if include_inches:
        width_in = convert_to_inches(width_cm)
        height_in = convert_to_inches(height_cm)
        text += f" [{width_in}\" x {height_in}\"]"
        
    return text
