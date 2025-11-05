# 📏 Object Measurement GUI Application

A complete GUI-based Python application for real-world object detection and measurement using **YOLOv8**, **OpenCV**, and **PyQt5**.

## 🌟 Features

### 🎯 Core Functionality
- **Real-time Object Detection**: Uses YOLOv8n pretrained model for accurate object detection
- **Size Measurement**: Calculates real-world dimensions (width × height) in centimeters
- **Reference Object Calibration**: Uses A4 paper, credit cards, or other objects for scale
- **Dual Input Modes**: 
  - 📹 Live webcam detection and measurement
  - 📁 Static image upload and analysis

### 🖥️ Modern GUI Interface
- **Clean PyQt5 Design**: Professional, user-friendly interface
- **Real-time Display**: Live video feed with bounding boxes and measurements
- **Interactive Controls**: Easy-to-use buttons and settings
- **Results Panel**: Detailed detection results and measurements
- **Resizable Layout**: Adaptive interface for different screen sizes

### 📐 Measurement Capabilities
- **Multi-object Detection**: Detect and measure multiple objects simultaneously
- **Reference Object Auto-detection**: Automatically finds books, phones, laptops as references
- **Custom Reference Width**: Adjustable reference dimensions (1-100 cm)
- **Detailed Results**: Shows object names, confidence scores, and precise measurements
- **Area & Diagonal Calculations**: Additional geometric measurements

## 🏗️ Project Structure

```
object-measurement-gui/
├── app.py                  # Main GUI Application
├── requirements.txt        # Python dependencies
├── yolov8n.pt             # YOLOv8 model file
├── README.md              # Documentation
├── utils/                 # Utility modules
│   ├── object_detector.py # YOLOv8 detection logic
│   ├── measurement.py     # Measurement calculations
│   └── camera_utils.py    # Camera management
├── assets/                # Icons and sample images
└── test_images/          # Sample test images
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd object-measurement-gui

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Application

```bash
python app.py
```

### 3. Using the Application

#### 📹 Webcam Mode:
1. Click **"🎥 Start Webcam"** to begin live detection
2. Place an A4 paper or reference object in view
3. Click **"📸 Capture Frame"** to freeze and measure
4. Click **"📐 Measure Objects"** to calculate dimensions

#### 📁 Image Mode:
1. Click **"📁 Upload Image"** to select an image file
2. Ensure image contains a reference object
3. Click **"📐 Measure Objects"** to analyze

## 📋 Requirements

### System Requirements
- **Python**: 3.8 or higher
- **Operating System**: Windows, macOS, or Linux
- **RAM**: Minimum 4GB (8GB recommended)
- **Storage**: 500MB free space

### Python Dependencies
```
opencv-python      # Computer vision library
numpy             # Numerical computing
ultralytics       # YOLOv8 model framework  
PyQt5             # GUI framework
Pillow            # Image processing
```

## 🎮 User Interface Guide

### Main Controls
- **🎥 Start/Stop Webcam**: Toggle live camera feed
- **📸 Capture Frame**: Freeze current frame for analysis
- **📁 Upload Image**: Select image file for measurement
- **📐 Measure Objects**: Perform detection and measurement
- **🚪 Exit**: Close application safely

### Settings Panel
- **Reference Width**: Adjust reference object width (1-100 cm)
  - Default: 21 cm (A4 paper width)
  - Common values: 8.56 cm (credit card), 21.59 cm (US letter)

### Results Display
- **Object Detection**: Shows detected objects with confidence scores
- **Measurements**: Real-world dimensions in centimeters
- **Reference Objects**: Highlighted in green (priority objects)
- **Status Updates**: Real-time feedback on application state

## 📏 Measurement System

### Reference Objects
The application uses known-size objects for scale calibration:

| Object Type | Width (cm) | Height (cm) | Priority |
|-------------|------------|-------------|----------|
| A4 Paper | 21.0 | 29.7 | ⭐⭐⭐ |
| Credit Card | 8.56 | 5.4 | ⭐⭐⭐ |
| US Letter | 21.59 | 27.94 | ⭐⭐ |
| Business Card | 8.9 | 5.1 | ⭐⭐ |
| Laptop | Variable | Variable | ⭐⭐ |
| Book | Variable | Variable | ⭐⭐ |
| Cell Phone | Variable | Variable | ⭐ |

### Measurement Process
1. **Object Detection**: YOLOv8 identifies objects in the image
2. **Reference Detection**: Finds suitable reference object
3. **Scale Calculation**: Determines pixels-per-centimeter ratio
4. **Dimension Calculation**: Converts pixel measurements to real-world units
5. **Result Display**: Shows measurements with bounding boxes

## 🔧 Advanced Features

### Detection Settings
- **Confidence Threshold**: Filter detections by confidence (default: 0.3)
- **Maximum Detections**: Limit number of objects detected (default: 50)
- **Reference Priority**: Prioritize certain objects as references

### Image Enhancement
- **Brightness Adjustment**: Auto-enhance dark images
- **Contrast Enhancement**: Improve object visibility
- **Noise Reduction**: Reduce image noise for better detection
- **Sharpening**: Enhance edge definition

### Export Capabilities
- **Frame Capture**: Save analyzed frames with measurements
- **Results Export**: Export measurement data
- **Image Enhancement**: Save processed images

## 🛠️ Technical Details

### YOLOv8 Integration
- **Model**: YOLOv8n (nano) for fast inference
- **Classes**: 80 COCO dataset classes
- **Performance**: ~30-60 FPS on modern hardware
- **Accuracy**: High precision for common objects

### Measurement Accuracy
- **Pixel Precision**: Sub-pixel accuracy for measurements
- **Reference Calibration**: Automatic scale detection
- **Error Handling**: Validates measurements and detections
- **Real-world Testing**: Tested with various object types and sizes

### Performance Optimization
- **Threading**: Non-blocking GUI with webcam capture
- **Memory Management**: Efficient image processing
- **Resource Cleanup**: Proper camera and memory release
- **Error Recovery**: Robust error handling and user feedback

## 🐛 Troubleshooting

### Common Issues

#### Camera Not Working
```
❌ Problem: "Could not access webcam!"
✅ Solution: 
   - Check camera permissions
   - Ensure no other apps are using camera
   - Try different camera index (0, 1, 2...)
```

#### Model Loading Error
```
❌ Problem: "Error loading YOLOv8 model"
✅ Solution:
   - Ensure yolov8n.pt is in project directory  
   - Check internet connection (first download)
   - Verify ultralytics installation
```

#### No Reference Object Found
```
❌ Problem: "Place A4 paper or reference object"
✅ Solution:
   - Include A4 paper, book, or phone in image
   - Ensure object is clearly visible
   - Adjust lighting conditions
   - Try different reference objects
```

#### Inaccurate Measurements  
```
❌ Problem: Measurements seem incorrect
✅ Solution:
   - Verify reference object dimensions
   - Ensure reference object is flat and perpendicular
   - Check for camera distortion
   - Use multiple reference objects for validation
```

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. **Fork the Repository**
2. **Create Feature Branch**: `git checkout -b feature/amazing-feature`
3. **Commit Changes**: `git commit -m 'Add amazing feature'`
4. **Push to Branch**: `git push origin feature/amazing-feature`
5. **Open Pull Request**

### Development Guidelines
- Follow PEP 8 style guidelines
- Add docstrings to all functions
- Include error handling
- Test with various image types
- Update documentation

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Ultralytics**: For the excellent YOLOv8 implementation
- **OpenCV**: For comprehensive computer vision tools
- **PyQt5**: For the robust GUI framework
- **COCO Dataset**: For object detection training data

## 📞 Support

For support and questions:
- 🐛 **Issues**: Open an issue on GitHub
- 📧 **Email**: Contact the development team
- 📖 **Documentation**: Check the wiki for detailed guides

---

**Made with ❤️ and Python** | **Object Measurement Tool v1.0**