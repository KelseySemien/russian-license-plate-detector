# 🚗 Russian License Plate Detector

An automatic license plate detection and recognition system using OpenCV's Haar cascade classifiers and Tesseract OCR, specifically trained for Russian license plates.

## 📋 Project Overview

This project implements a complete pipeline for detecting and recognizing Russian license plates from images. The system uses:

- **Haar Cascade Classifier** for plate detection (trained specifically for Russian plates)
- **Image Preprocessing** (CLAHE, Gaussian blur, adaptive thresholding)
- **Skew Correction** using minimum area rectangle detection
- **Tesseract OCR** for character recognition with Russian language support

The system processes three test images, detects license plate regions with bounding boxes, and extracts alphanumeric characters after appropriate preprocessing.

## 🏗️ Project Structure

```
.
├── data/
│   └── haarcascade_russian_plate_number.xml   # Pre-trained Haar cascade
├── input_images/                              # Three test images
├── output_images/                            # Detections with bounding boxes
├── src/
│   └── license_plate_recognition.py          # Detection + OCR pipeline
└── requirements.txt
```

## 🚀 How to Run

### Prerequisites
- Python 3.7+
- OpenCV 4.x
- Tesseract OCR
- NumPy
- Matplotlib

### Installation

```bash
# Clone the repository
git clone https://github.com/KelseySemien/russian-license-plate-detector.git
cd russian-license-plate-detector

# Install dependencies
pip install opencv-python opencv-contrib-python numpy matplotlib

# Install Tesseract OCR (Windows)
# Download from: https://github.com/UB-Mannheim/tesseract/wiki

# Install Tesseract OCR (Linux/macOS)
sudo apt install tesseract-ocr tesseract-ocr-rus  # Linux
brew install tesseract tesseract-lang  # macOS

🧠 How It Works
1. Image Preprocessing
Grayscale Conversion: Reduces complexity

CLAHE (Contrast Limited Adaptive Histogram Equalization): Improves feature visibility in non-uniform lighting

Gaussian Blurring: Reduces high-frequency noise

2. License Plate Detection
Haar Cascade Classifier: Scans the image at multiple scales

Parameter Tuning:

scaleFactor: 1.05 to 1.2 (controls detection sensitivity)

minNeighbors: 3 to 5 (controls false positive reduction)

3. Skew Correction
Contour Detection: Finds all contours within the plate region

Convex Hull: Computes the minimum area rectangle

Rotation: Aligns the plate horizontally

4. Character Recognition
Adaptive Thresholding: Binarizes the plate image

Morphological Closing: Connects broken characters

Tesseract OCR: Recognizes characters with Russian language support

📊 Results
Example Output
| Input image | Plate detected | Output |
| --- | --- | --- |
| `image1.jpg` | Yes | [`detected_image1.jpg`](output_images/detected_image1.jpg) |
| `image2.jpg` | Yes | [`detected_image2.jpg`](output_images/detected_image2.jpg) |
| `image3.jpg` | Yes | [`detected_image3.jpg`](output_images/detected_image3.jpg) |

Detection succeeded on all three test images. OCR accuracy was not measured
against ground-truth plate numbers, so these results show detection only.


🛠️ Technologies Used
OpenCV 4.x - Image processing and cascade classification

Tesseract OCR - Character recognition

NumPy - Numerical computations

Matplotlib - Visualization

⚠️ Challenges and Solutions
Challenge	Solution
Non-uniform lighting	CLAHE preprocessing
Skewed plates	Minimum area rectangle detection and rotation
Broken characters	Morphological closing
False positives	Cascade parameter tuning (minNeighbors, scaleFactor)
Russian characters	Tesseract Russian language support (-l rus)
🔮 Future Improvements
Deep Learning Detector: Replace Haar cascade with YOLO or SSD for better generalization

Real-time Processing: Integrate with video streams

Multiple Plates: Detect all plates in a single image

Improved OCR: Use Tesseract's LSTM engine with custom training


## Limitations

- **Detection only was demonstrated, on three images.** There is no labeled data, so no precision, recall or false-positive rate. "Detected on all three" says nothing about how it would perform on other images.
- **The README describes more than the code does.** `src/license_plate_recognition.py` does not import or call Tesseract, and it does not do Gaussian blur or skew correction. It tries four preprocessing variants (original, CLAHE, histogram equalization, adaptive threshold) with three Haar cascade parameter sets and returns the first variant that finds anything. Plate text is never read; the OCR and skew-correction items in the overview and Technologies sections are not implemented here.
- **One box per image.** The script returns only the largest detection, so images with several plates, or a false detection larger than the real plate, are not handled.
- **Parameters were tuned by hand on the test images.** Size limits and the multi-strategy fallback were chosen to get a detection on these three pictures, which is why they succeed.
- **The Haar cascade is an old method** and is sensitive to angle, lighting and image scale; it is not a modern detector, and no comparison to one was made.
- **Paths are hardcoded.** The script reads images from the user's Desktop and writes to `~/Desktop/plate_detection`, so it does not run from the repository layout shown above without edits.
