# 🎯 AI-Powered Smart Attendance System

<p align="center">
  <strong>Automated Face Recognition Attendance Management System</strong>
  <br>
  <em>Production-Ready | Modular | Scalable | Industry-Grade</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-blue.svg">
  <img src="https://img.shields.io/badge/FastAPI-0.109-green.svg">
  <img src="https://img.shields.io/badge/Streamlit-1.31-red.svg">
  <img src="https://img.shields.io/badge/OpenCV-4.9-purple.svg">
  <img src="https://img.shields.io/badge/InsightFace-0.7-orange.svg">
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg">
</p>

---

## 📋 Overview

The **AI-Powered Smart Attendance System** is a complete, production-ready attendance management solution that leverages state-of-the-art computer vision and deep learning technologies. It automatically detects and recognizes faces from webcam feeds, uploaded images, and video files, marking attendance in real-time with high accuracy.

This system is designed with a clean architecture, modular components, and a professional UI, making it suitable for:
- **Corporate offices** — automated employee attendance
- **Educational institutions** — student attendance tracking
- **Events & conferences** — participant check-in
- **Healthcare facilities** — staff attendance management

---

## ✨ Features

### Core Features
| Feature | Description |
|---------|-------------|
| 👤 **User Registration** | Register users with multiple face samples |
| 📸 **Face Enrollment** | Automatic embedding generation from images |
| 🎥 **Live Webcam Attendance** | Real-time face recognition from camera feed |
| 🖼️ **Image Attendance** | Upload images for batch face recognition |
| 📹 **Video Attendance** | Process video files for attendance marking |
| 🔍 **Unknown Face Detection** | Detect and log unrecognized individuals |
| 📊 **Analytics Dashboard** | Comprehensive attendance analytics with visualizations |
| 📋 **Reports** | Export to CSV, Excel, and PDF formats |
| 🎯 **High Accuracy** | Deep learning-based face recognition |

### Technical Features
- **Multiple Face Detectors**: RetinaFace (default), YOLOv8 Face (optional)
- **Multiple Recognizers**: InsightFace (default), FaceNet, ArcFace
- **Image Preprocessing**: CLAHE, histogram equalization, blur reduction, brightness/contrast adjustment, gamma correction, face alignment
- **Configurable Thresholds**: Recognition confidence, detection confidence, image quality
- **Async API**: FastAPI with async endpoints
- **Modern UI**: Streamlit with dark mode, professional design
- **Comprehensive Logging**: Centralized logging with rotation and retention

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Streamlit Frontend                      │
│  Dashboard │ Register │ Live │ Image │ Video │ Analytics   │
└──────────────────────────┬──────────────────────────────────┘
                           │ HTTP/WebSocket
┌──────────────────────────▼──────────────────────────────────┐
│                      FastAPI Backend                        │
│  REST APIs │ Auth │ Validation │ Async Processing           │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────┬────────┬──────▼──────┬────────────┬─────────────┐
│ Face     │ Face   │ Preprocess  │ Analytics  │ Reports     │
│Detection │ Recog  │ (OpenCV)    │ (Plotly)   │ (PDF/Excel) │
└──────────┴────────┴─────────────┴────────────┴─────────────┘
                           │
               ┌───────────▼───────────┐
               │     SQLite Database    │
               │  Users │ Attendance    │
               │  UnknownFaces │ Config │
               └─────────────────────────┘
```

### Recognition Pipeline

```
Webcam/Image → Frame Capture → OpenCV Preprocessing → Face Detection
→ Face Alignment → Embedding Extraction → Face Matching
→ Attendance Database → Dashboard Update
```

---

## 🚀 Installation

### Prerequisites
- Python 3.12+
- Git
- Webcam (for live attendance)
- 4GB+ RAM (8GB recommended)

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/smart-attendance-system.git
cd smart-attendance-system
```

### Step 2: Create Virtual Environment
```bash
# Linux/Mac
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Configure Environment
```bash
cp .env.example .env
# Edit .env with your configuration (optional)
```

### Step 5: Download Face Models
InsightFace models are downloaded automatically on first use.
For YOLOv8 face model (optional):
```bash
# Download yolov8n-face.pt to app/face_detection/
```

---

## 🎮 Usage

### Start the Backend
```bash
python run.py backend
# OR
uvicorn app.backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### Start the Frontend
```bash
python run.py frontend
# OR
streamlit run app/frontend/app.py --server.port 8501
```

### Start Both Together
```bash
python run.py all
```

### Access the Application
- **Frontend Dashboard**: http://localhost:8501
- **Backend API**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

--

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [InsightFace](https://github.com/deepinsight/insightface) for face recognition models
- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLOv8
- [Streamlit](https://streamlit.io/) for the amazing dashboard framework
- [FastAPI](https://fastapi.tiangolo.com/) for the high-performance backend

---

<p align="center">
  Made with  using Python, Computer Vision & Deep Learning
  <br>
  © 2024 Smart Attendance System
</p>
