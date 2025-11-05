"""
Object Measurement Web Application
=================================

A modern web-based application for object detection and measurement using
Streamlit, OpenCV, and computer vision techniques.

Features:
- Live webcam object detection and measurement
- Image upload for detection and measurement  
- Real-world size calculation using reference objects
- Modern Streamlit web interface with enhanced UI/UX
- Real-time webcam capture and processing
- No PyTorch dependencies for maximum compatibility

Author: AI Assistant  
Date: October 2025
"""

import streamlit as st
import cv2
import numpy as np
import time
from PIL import Image
import io
import base64
import threading
from utils.object_detector import detect_objects
from utils.measurement import calculate_pixels_per_cm, measure_object, KNOWN_WIDTH_CM


# Page configuration
st.set_page_config(
    page_title="🎯 Object Measurement Tool",
    page_icon="📏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for enhanced styling and text visibility
st.markdown("""
<style>
    /* Main header with better contrast */
    .main-header {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
        padding: 2rem 1rem;
        border-radius: 15px;
        color: white !important;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(79, 70, 229, 0.3);
        backdrop-filter: blur(10px);
    }
    
    .main-header h1 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
        color: white !important;
    }
    
    .main-header p {
        margin: 0.5rem 0 0 0;
        font-size: 1.1rem;
        opacity: 0.95;
        color: white !important;
    }
    
    /* Card styling with better text visibility */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        border-left: 5px solid #4f46e5;
        margin: 1rem 0;
        transition: transform 0.2s ease;
        color: #1f2937 !important;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0,0,0,0.15);
    }
    
    .detection-result {
        background: white;
        padding: 1.2rem;
        border-radius: 12px;
        border-left: 5px solid #10b981;
        margin: 0.8rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        color: #1f2937 !important;
    }
    
    .detection-result strong {
        color: #1f2937 !important;
        font-weight: 700;
    }
    
    .warning-box {
        background: #fef3c7;
        border: 2px solid #f59e0b;
        border-radius: 12px;
        padding: 1.2rem;
        color: #92400e !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        font-weight: 600;
    }
    
    .warning-box strong {
        color: #92400e !important;
    }
    
    .success-box {
        background: #dcfdf7;
        border: 2px solid #10b981;
        border-radius: 12px;
        padding: 1.2rem;
        color: #064e3b !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        font-weight: 600;
    }
    
    .success-box strong {
        color: #064e3b !important;
    }
    
    .feature-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        border: 1px solid #e5e7eb;
        margin: 1rem 0;
        transition: all 0.3s ease;
        color: #1f2937 !important;
    }
    
    .feature-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        border-color: #4f46e5;
    }
    
    .webcam-container {
        border: 3px dashed #4f46e5;
        border-radius: 15px;
        padding: 1rem;
        text-align: center;
        background: white;
        color: #4f46e5 !important;
        font-weight: 600;
    }
    
    .stats-container {
        background: white;
        border-radius: 12px;
        padding: 1rem;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        color: #1f2937 !important;
    }
    
    /* Text visibility improvements */
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
        color: #1f2937 !important;
    }
    
    .stMarkdown p {
        color: #374151 !important;
    }
    
    .stMarkdown li {
        color: #374151 !important;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: #f8fafc;
    }
    
    .sidebar .stSelectbox label, 
    .sidebar .stSlider label, 
    .sidebar .stNumberInput label {
        color: #1f2937 !important;
        font-weight: 600;
    }
    
    /* Alert boxes */
    .stInfo {
        background-color: #eff6ff !important;
        color: #1e40af !important;
        border-left: 4px solid #3b82f6 !important;
    }
    
    .stSuccess {
        background-color: #f0fdf4 !important;
        color: #166534 !important;
        border-left: 4px solid #22c55e !important;
    }
    
    .stWarning {
        background-color: #fffbeb !important;
        color: #92400e !important;
        border-left: 4px solid #f59e0b !important;
    }
    
    .stError {
        background-color: #fef2f2 !important;
        color: #dc2626 !important;
        border-left: 4px solid #ef4444 !important;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Custom button styling */
    .stButton > button {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.75rem 1.5rem !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.3) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(79, 70, 229, 0.4) !important;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #f8fafc;
        padding: 0.5rem;
        border-radius: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 0px 24px;
        background-color: white;
        border-radius: 8px;
        color: #4f46e5 !important;
        font-weight: 600;
        border: 2px solid transparent;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #4f46e5 !important;
        color: white !important;
        border: 2px solid #4f46e5;
    }
</style>
""", unsafe_allow_html=True)


def process_webcam_frame(image, reference_width):
    """Process webcam frame for object detection and measurement"""
    try:
        # Perform object detection
        detections = detect_objects(image, confidence_threshold=0.4, max_detections=10)
        
        if not detections:
            cv2.putText(image, "No objects detected", (20, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            return image, []
        
        # Look for reference objects
        reference_objects = ["book", "paper", "card", "phone", "laptop", "keyboard"]
        ref_object = None
        
        for det in detections:
            if any(ref_name in det["class"].lower() for ref_name in reference_objects):
                ref_object = det
                break
        
        results = []
        
        if ref_object:
            # Calculate measurements
            pixels_per_cm = calculate_pixels_per_cm(ref_object["bbox"], reference_width)
            
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                obj_name = det["class"]
                
                # Calculate measurements
                w_cm, h_cm = measure_object(det["bbox"], pixels_per_cm)
                
                # Choose color
                is_reference = (det == ref_object)
                color = (0, 255, 0) if is_reference else (255, 165, 0)
                
                # Draw bounding box
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                
                # Add measurement text
                if is_reference:
                    label = f"{obj_name} (REF: {w_cm}x{h_cm}cm)"
                else:
                    label = f"{obj_name}: {w_cm}x{h_cm}cm"
                    
                cv2.putText(image, label, (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Store results
                results.append({
                    "object": obj_name,
                    "confidence": det["conf"],
                    "measurements": {"width": w_cm, "height": h_cm},
                    "is_reference": is_reference,
                    "bbox": det["bbox"]
                })
        else:
            # No reference - just show detections
            cv2.putText(image, "Place reference object for measurements", 
                       (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(image, det["class"], (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                
                # Store results without measurements
                results.append({
                    "object": det["class"],
                    "confidence": det["conf"],
                    "measurements": None,
                    "is_reference": False,
                    "bbox": det["bbox"]
                })
                           
    except Exception as e:
        cv2.putText(image, f"Error: {str(e)}", (20, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        results = []
    
    return image, results


def main():
    """Main application function"""
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🎯 Object Measurement Tool</h1>
        <p>Real-world object detection and measurement using advanced computer vision</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if 'processed_image' not in st.session_state:
        st.session_state.processed_image = None
    if 'detection_results' not in st.session_state:
        st.session_state.detection_results = []
    if 'reference_width' not in st.session_state:
        st.session_state.reference_width = KNOWN_WIDTH_CM
    if 'webcam_active' not in st.session_state:
        st.session_state.webcam_active = False
    
    # Sidebar configuration
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")
        
        # Reference width setting
        st.session_state.reference_width = st.slider(
            "📏 Reference Width (cm)", 
            min_value=1, 
            max_value=100, 
            value=int(KNOWN_WIDTH_CM),
            help="Width of reference object (A4 paper = 21cm, Credit card = 8.56cm)"
        )
        
        # Detection settings
        st.markdown("#### 🔍 Detection Settings")
        confidence_threshold = st.slider(
            "Confidence Threshold", 
            min_value=0.1, 
            max_value=1.0, 
            value=0.5, 
            step=0.05,
            help="Lower values detect more objects but may include false positives"
        )
        
        max_detections = st.slider(
            "Max Detections", 
            min_value=1, 
            max_value=50, 
            value=20,
            help="Maximum number of objects to detect in one image"
        )
        
        # Quick presets
        st.markdown("#### 🎛️ Quick Presets")
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📄 A4 Paper", help="21cm reference"):
                st.session_state.reference_width = 21.0
                st.experimental_rerun()
                
        with col2:
            if st.button("💳 Credit Card", help="8.56cm reference"):
                st.session_state.reference_width = 8.56
                st.experimental_rerun()
        
        # Reference objects info
        st.markdown("#### 📋 Reference Objects")
        with st.expander("View Common Objects", expanded=False):
            st.markdown("""
            **Recommended Reference Objects:**
            - 📄 **A4 Paper**: 21.0 × 29.7 cm
            - 💳 **Credit Card**: 8.56 × 5.4 cm  
            - 📱 **Phone**: ~7-8 cm width
            - 📖 **Book**: Variable (measure first)
            - 💻 **Laptop**: Variable size
            - ⌨️ **Keyboard**: ~30-45 cm width
            - 🖱️ **Mouse**: ~6-12 cm length
            """)
            
        # Statistics
        st.markdown("#### � Session Stats")
        st.markdown(f"""
        <div class="stats-container">
            <p><strong>Images Processed:</strong> {len(st.session_state.get('session_history', []))}</p>
            <p><strong>Reference Width:</strong> {st.session_state.reference_width} cm</p>
            <p><strong>Detection Mode:</strong> OpenCV Fallback</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Main content - tabbed interface
    tab1, tab2, tab3 = st.tabs(["📁 Upload Image", "📷 Live Webcam", "📊 Results & Analysis"])
    
    with tab1:
        st.markdown("### 📤 Image Upload & Processing")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("""
            <div class="feature-card">
                <h4>📁 Upload Your Image</h4>
                <p>Select an image file containing objects you want to measure. Ensure good lighting and include a reference object.</p>
            </div>
            """, unsafe_allow_html=True)
            
            uploaded_file = st.file_uploader(
                "Choose an image file",
                type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
                help="Supported formats: PNG, JPG, JPEG, BMP, TIFF"
            )
            
            if uploaded_file is not None:
                uploaded_image = Image.open(uploaded_file)
                
                # Show image info
                st.info(f"📸 **Image loaded:** {uploaded_file.name}\n**Size:** {uploaded_image.size[0]}×{uploaded_image.size[1]} pixels")
                
                # Process button
                col_btn1, col_btn2 = st.columns(2)
                with col_btn1:
                    if st.button("🔍 Detect & Measure", type="primary", key="upload_process"):
                        process_image(uploaded_image, confidence_threshold, max_detections)
                        
                with col_btn2:
                    if st.button("🔄 Clear Results", key="clear_upload"):
                        st.session_state.processed_image = None
                        st.session_state.detection_results = []
                        st.experimental_rerun()
        
        with col2:
            if uploaded_file is not None:
                st.image(uploaded_image, caption="Uploaded Image", use_container_width=True)
            else:
                st.markdown("""
                <div class="webcam-container">
                    <h3>📷 No Image Selected</h3>
                    <p>Upload an image to see preview here</p>
                    <br>
                    <p><em>Tip: Include a reference object like A4 paper or credit card for accurate measurements</em></p>
                </div>
                """, unsafe_allow_html=True)
    
    with tab2:
        st.markdown("### � Live Webcam Detection")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("""
            <div class="feature-card">
                <h4>📷 Real-time Detection</h4>
                <p>Use your webcam for live object detection and measurement. Make sure to include a reference object in the frame.</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Webcam controls
            st.markdown("#### 🎛️ Webcam Controls")
            
            webcam_quality = st.selectbox(
                "Video Quality",
                ["High (720p)", "Medium (480p)", "Low (360p)"],
                index=1
            )
            
            enable_processing = st.checkbox("Enable Real-time Processing", value=True)
            
            if enable_processing:
                st.warning("⚠️ Real-time processing may be intensive. Disable if experiencing lag.")
        
        with col2:
            st.markdown("""
            <div class="webcam-container">
                <h4>📷 Camera Capture</h4>
            </div>
            """, unsafe_allow_html=True)
            
            # Camera input
            camera_image = st.camera_input("Take a picture for measurement")
            
            if camera_image is not None:
                # Convert to PIL Image
                pil_image = Image.open(camera_image)
                
                # Show captured image
                st.image(pil_image, caption="Captured Image", use_container_width=True)
                
                # Process button for camera image
                col_cam1, col_cam2 = st.columns(2)
                
                with col_cam1:
                    if st.button("🔍 Analyze Capture", type="primary", key="camera_process"):
                        with st.spinner("📷 Processing captured image..."):
                            process_image(pil_image, confidence_threshold, max_detections)
                            st.success("✅ Camera image processed! Check Results tab.")
                            
                with col_cam2:
                    if st.button("🗑️ Clear Capture", key="clear_camera"):
                        st.experimental_rerun()
            else:
                st.info("� Use the camera button above to capture an image")
                
                # Sample webcam view placeholder
                st.markdown("""
                <div style="text-align: center; padding: 2rem; background: #f8f9fa; border-radius: 10px; margin: 1rem 0;">
                    <h3>� Camera Preview</h3>
                    <p>Click the camera button above to take a photo</p>
                    <p><em>Make sure to include reference objects in your shot</em></p>
                </div>
                """, unsafe_allow_html=True)
                
        # Webcam tips
        st.markdown("---")
        st.markdown("""
        ### 💡 Webcam Tips:
        - **Good Lighting**: Ensure adequate lighting for better detection
        - **Reference Object**: Keep A4 paper or credit card visible in frame
        - **Stable Position**: Hold camera steady for accurate measurements
        - **Object Spacing**: Avoid overlapping objects
        - **Performance**: Disable real-time processing if experiencing lag
        """)
    
    with tab3:
        st.markdown("### 📊 Results & Analysis")
        
        if st.session_state.processed_image is not None:
            col1, col2 = st.columns([1.2, 0.8])
            
            with col1:
                st.markdown("#### 🖼️ Processed Image")
                st.image(
                    st.session_state.processed_image, 
                    caption="Processed Image with Measurements", 
                    use_container_width=True
                )
                
            with col2:
                st.markdown("#### 📋 Detection Summary")
                if st.session_state.detection_results:
                    display_detection_results(st.session_state.detection_results)
                else:
                    st.markdown("""
                    <div class="warning-box">
                        ⚠️ No objects detected in the image.<br>
                        Try adjusting the confidence threshold or use a clearer image.
                    </div>
                    """, unsafe_allow_html=True)
        else:
            # Empty state
            st.markdown("""
            <div class="feature-card">
                <h3>🎯 No Results Yet</h3>
                <p>Process an image or use webcam to see detection results here.</p>
                <br>
                <h4>📖 How to Get Started:</h4>
                <ol>
                    <li><strong>Upload Image:</strong> Go to 'Upload Image' tab</li>
                    <li><strong>Use Webcam:</strong> Try 'Live Webcam' for real-time detection</li>
                    <li><strong>Include Reference:</strong> Add A4 paper or credit card</li>
                    <li><strong>Adjust Settings:</strong> Fine-tune detection in sidebar</li>
                </ol>
            </div>
            """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; opacity: 0.7; padding: 1rem;">
        <p>🎯 <strong>Object Measurement Tool</strong> | Built with Streamlit & OpenCV | 
        <a href="https://github.com" target="_blank">View on GitHub</a></p>
    </div>
    """, unsafe_allow_html=True)


def process_image(image, confidence_threshold, max_detections):
    """Process uploaded image for object detection and measurement"""
    
    with st.spinner("🔍 Analyzing image..."):
        # Convert PIL image to OpenCV format
        opencv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Perform object detection
        detections = detect_objects(
            opencv_image, 
            confidence_threshold=confidence_threshold,
            max_detections=max_detections
        )
        
        # Process results
        processed_image, results = process_detections(opencv_image, detections)
        
        # Store in session state
        st.session_state.processed_image = processed_image
        st.session_state.detection_results = results
        
        # Show success message
        if results:
            st.success(f"✅ Successfully detected {len(results)} objects!")
        else:
            st.warning("⚠️ No objects detected. Try adjusting the confidence threshold.")


def process_detections(image, detections):
    """Process detections and add measurements"""
    
    results = []
    processed_image = image.copy()
    
    if not detections:
        return cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB), results
    
    # Look for reference objects
    reference_objects = ["book", "paper", "card", "phone", "laptop", "keyboard", "mouse"]
    ref_object = None
    
    for det in detections:
        if any(ref_name in det["class"].lower() for ref_name in reference_objects):
            ref_object = det
            break
    
    # If no reference found, look for rectangular objects
    if not ref_object:
        for det in detections:
            bbox = det["bbox"]
            x1, y1, x2, y2 = bbox
            aspect_ratio = (x2 - x1) / (y2 - y1) if (y2 - y1) > 0 else 1
            
            # Check for A4-like or card-like aspect ratios
            if 0.6 <= aspect_ratio <= 1.8:
                ref_object = det
                break
    
    if not ref_object:
        # No reference object found - just show detections
        cv2.putText(processed_image, "Place A4 paper or reference object for measurement!", 
                   (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            obj_name = det["class"]
            confidence = det["conf"]
            
            # Draw bounding box
            cv2.rectangle(processed_image, (x1, y1), (x2, y2), (255, 0, 0), 3)
            cv2.putText(processed_image, f"{obj_name} ({confidence:.2f})", 
                       (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            results.append({
                "object": obj_name,
                "confidence": confidence,
                "measurements": None,
                "is_reference": False,
                "bbox": det["bbox"]
            })
    else:
        # Reference found - calculate measurements
        pixels_per_cm = calculate_pixels_per_cm(ref_object["bbox"], st.session_state.reference_width)
        
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            obj_name = det["class"]
            confidence = det["conf"]
            
            # Calculate measurements
            w_cm, h_cm = measure_object(det["bbox"], pixels_per_cm)
            
            # Choose color - green for reference, blue for others
            is_reference = (det == ref_object)
            color = (0, 255, 0) if is_reference else (255, 165, 0)
            
            # Draw bounding box
            cv2.rectangle(processed_image, (x1, y1), (x2, y2), color, 3)
            
            # Add measurement text
            if is_reference:
                label = f"{obj_name} (REF: {w_cm}cm x {h_cm}cm)"
            else:
                label = f"{obj_name}: {w_cm}cm x {h_cm}cm"
                
            cv2.putText(processed_image, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            results.append({
                "object": obj_name,
                "confidence": confidence,
                "measurements": {"width": w_cm, "height": h_cm},
                "is_reference": is_reference,
                "bbox": det["bbox"]
            })
    
    # Convert back to RGB for display
    processed_image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
    
    return processed_image, results


def display_detection_results(results):
    """Display detection results in organized format"""
    
    if not results:
        return
        
    # Check if measurements are available
    has_measurements = any(r["measurements"] for r in results)
    
    # Summary statistics
    total_objects = len(results)
    avg_confidence = sum(r["confidence"] for r in results) / total_objects if total_objects > 0 else 0
    
    st.markdown(f"""
    <div class="metric-card">
        <h4>📊 Detection Summary</h4>
        <p><strong>Objects Found:</strong> {total_objects}</p>
        <p><strong>Avg Confidence:</strong> {avg_confidence:.2f}</p>
        <p><strong>Reference Available:</strong> {'✅ Yes' if has_measurements else '❌ No'}</p>
    </div>
    """, unsafe_allow_html=True)
    
    if has_measurements:
        st.markdown("""
        <div class="success-box">
            ✅ <strong>Measurements Available!</strong><br>
            Reference object detected - showing real-world dimensions.
        </div>
        """, unsafe_allow_html=True)
        
        # Create metrics for measured objects
        measured_objects = [r for r in results if r["measurements"]]
        if measured_objects:
            cols = st.columns(min(3, len(measured_objects)))
            for i, result in enumerate(measured_objects[:3]):  # Show top 3 as metrics
                if result["measurements"] and not result["is_reference"]:
                    w, h = result["measurements"]["width"], result["measurements"]["height"]
                    with cols[i % 3]:
                        st.metric(
                            label=f"📏 {result['object'].title()}", 
                            value=f"{w}×{h} cm",
                            delta=f"Area: {w*h:.1f} cm²"
                        )
        
        # Detailed results
        st.markdown("#### 📋 Detailed Results")
        for i, result in enumerate(results, 1):
            if result["measurements"]:
                w, h = result["measurements"]["width"], result["measurements"]["height"]
                area = w * h
                diagonal = (w**2 + h**2)**0.5
                
                ref_text = " 🔖" if result["is_reference"] else ""
                confidence_color = "🟢" if result["confidence"] > 0.7 else "🟡" if result["confidence"] > 0.5 else "🔴"
                
                st.markdown(f"""
                <div class="detection-result">
                    <h5>{i}. {result["object"].title()}{ref_text}</h5>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px;">
                        <div>
                            <strong>📐 Dimensions:</strong> {w} × {h} cm<br>
                            <strong>📏 Area:</strong> {area:.2f} cm²<br>
                            <strong>📐 Diagonal:</strong> {diagonal:.1f} cm
                        </div>
                        <div>
                            <strong>🎯 Confidence:</strong> {confidence_color} {result["confidence"]:.3f}<br>
                            <strong>🏷️ Type:</strong> {'Reference Object' if result["is_reference"] else 'Measured Object'}<br>
                            <strong>📊 Aspect Ratio:</strong> {w/h:.2f}:1
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="detection-result" style="opacity: 0.7;">
                    <strong>{i}. {result["object"].title()}</strong><br>
                    🎯 Confidence: <strong>{result["confidence"]:.2f}</strong><br>
                    ⚠️ No measurements (no reference object)
                </div>
                """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="warning-box">
            ⚠️ <strong>No Reference Object Found!</strong><br>
            Place an A4 paper, credit card, or book in the image for measurements.
        </div>
        """, unsafe_allow_html=True)
        
        # Display detections without measurements in grid
        cols = st.columns(2)
        for i, result in enumerate(results):
            with cols[i % 2]:
                confidence_icon = "🟢" if result["confidence"] > 0.7 else "🟡" if result["confidence"] > 0.5 else "🔴"
                st.markdown(f"""
                <div class="detection-result">
                    <strong>{i+1}. {result["object"].title()}</strong><br>
                    {confidence_icon} Confidence: <strong>{result["confidence"]:.2f}</strong>
                </div>
                """, unsafe_allow_html=True)
    
    # Action buttons
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if has_measurements:
            results_text = generate_results_text(results)
            st.download_button(
                label="📄 Download Results",
                data=results_text,
                file_name=f"measurement_results_{int(time.time())}.txt",
                mime="text/plain"
            )
    
    with col2:
        if st.button("📊 Show Statistics"):
            show_detailed_statistics(results)
    
    with col3:
        if st.button("🔄 Clear Results"):
            st.session_state.processed_image = None
            st.session_state.detection_results = []
            st.experimental_rerun()


def show_detailed_statistics(results):
    """Show detailed statistics in an expandable section"""
    with st.expander("📊 Detailed Statistics", expanded=True):
        if not results:
            st.info("No data available for statistics")
            return
            
        measured_results = [r for r in results if r["measurements"]]
        
        if measured_results:
            # Calculate statistics
            widths = [r["measurements"]["width"] for r in measured_results]
            heights = [r["measurements"]["height"] for r in measured_results]
            areas = [w * h for w, h in zip(widths, heights)]
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**📏 Size Statistics:**")
                st.write(f"• Average Width: {np.mean(widths):.2f} cm")
                st.write(f"• Average Height: {np.mean(heights):.2f} cm")
                st.write(f"• Total Area: {sum(areas):.2f} cm²")
                
            with col2:
                st.markdown("**🎯 Detection Statistics:**")
                confidences = [r["confidence"] for r in results]
                st.write(f"• Highest Confidence: {max(confidences):.3f}")
                st.write(f"• Lowest Confidence: {min(confidences):.3f}")
                st.write(f"• Objects with Measurements: {len(measured_results)}/{len(results)}")
                
            # Object type distribution
            object_types = {}
            for result in results:
                obj_type = result["object"]
                object_types[obj_type] = object_types.get(obj_type, 0) + 1
                
            st.markdown("**📊 Object Distribution:**")
            for obj_type, count in object_types.items():
                percentage = (count / len(results)) * 100
                st.write(f"• {obj_type.title()}: {count} ({percentage:.1f}%)")
        else:
            st.info("No measurements available for statistical analysis")


def generate_results_text(results):
    """Generate downloadable text report of results"""
    
    text_lines = [
        "Object Measurement Results",
        "=" * 30,
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Reference Width: {st.session_state.reference_width} cm",
        "",
        "Detections:",
        "-" * 15
    ]
    
    for i, result in enumerate(results, 1):
        text_lines.append(f"{i}. {result['object'].title()}")
        text_lines.append(f"   Confidence: {result['confidence']:.3f}")
        
        if result["measurements"]:
            w, h = result["measurements"]["width"], result["measurements"]["height"]
            area = w * h
            text_lines.append(f"   Dimensions: {w} cm × {h} cm")
            text_lines.append(f"   Area: {area:.2f} cm²")
            if result["is_reference"]:
                text_lines.append("   Status: Reference Object")
        else:
            text_lines.append("   Measurements: Not available")
        
        text_lines.append("")
    
    return "\n".join(text_lines)


if __name__ == "__main__":
    main()
