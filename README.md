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
| 🚫 **Duplicate Prevention** | Prevents multiple attendance entries per day |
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

### Advanced Features (Optional)
- Face Anti-Spoofing (Liveness Detection)
- Multi-Camera Support
- Department-wise Analytics
- QR Code Backup Attendance
- Face Mask Recognition
- Camera Health Monitoring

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

## 📁 Project Structure

```
smart-attendance-system/
├── app/
│   ├── backend/              # FastAPI backend server
│   │   ├── main.py           # FastAPI application & routes
│   │   ├── schemas/          # Pydantic models/validators
│   │   ├── models/           # Data models
│   │   └── services/         # Business logic services
│   ├── frontend/             # Streamlit dashboard
│   │   ├── app.py            # Main Streamlit application
│   │   ├── pages/            # Dashboard pages
│   │   │   ├── dashboard.py
│   │   │   ├── register.py
│   │   │   ├── image_attendance.py
│   │   │   ├── video_attendance.py
│   │   │   ├── live_attendance.py
│   │   │   ├── history.py
│   │   │   ├── analytics.py
│   │   │   ├── settings_page.py
│   │   │   └── about.py
│   │   └── utils/            # Frontend utilities
│   │       └── api_client.py # API client
│   ├── face_detection/       # Face detection models
│   │   └── detector.py       # RetinaFace/YOLOv8 wrapper
│   ├── face_recognition/     # Face recognition engine
│   │   └── recognizer.py     # InsightFace/FaceNet wrapper
│   ├── preprocessing/        # Image preprocessing
│   │   └── image_processor.py
│   ├── database/             # Database layer
│   │   ├── db_manager.py     # SQLite operations (Repository Pattern)
│   │   └── models.py         # Data classes
│   ├── analytics/            # Analytics engine
│   ├── reports/              # Report generation
│   │   └── report_generator.py # CSV/Excel/PDF export
│   ├── config/               # Configuration
│   │   ├── config.py         # Settings management
│   │   └── logging_config.py # Logging setup
│   └── utils/                # Shared utilities
│       └── helpers.py
├── tests/                    # Test suite
│   ├── test_database.py
│   ├── test_preprocessing.py
│   └── test_api.py
├── data/                     # Runtime data
│   ├── embeddings/           # Face embeddings
│   ├── unknown_faces/        # Unknown face captures
│   ├── reports/              # Generated reports
│   └── uploads/              # Uploaded files
├── logs/                     # Application logs
├── assets/                   # Static assets
├── .env.example              # Environment template
├── .gitignore
├── requirements.txt          # Dependencies
├── run.py                    # Entry point
└── README.md                 # This file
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

---

## 📡 API Documentation

### User Management
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/register` | Register new user with face images |
| `GET` | `/users` | List all registered users |
| `GET` | `/users/{employee_id}` | Get user details |
| `PUT` | `/users/{employee_id}` | Update user information |
| `DELETE` | `/users/{employee_id}` | Delete user |

### Attendance
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/attendance` | Mark attendance |
| `GET` | `/attendance` | Get attendance records |
| `GET` | `/attendance/today` | Get today's attendance |
| `DELETE` | `/attendance/{id}` | Delete attendance record |

### Recognition
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/recognize` | Recognize face from image |
| `POST` | `/upload/image` | Upload image for batch recognition |

### Analytics
| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/analytics` | Get summary analytics |
| `GET` | `/analytics/daily` | Get daily statistics |
| `GET` | `/analytics/department` | Get department-wise stats |
| `GET` | `/analytics/timeline` | Get attendance timeline |

### System
| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/system-info` | System information |
| `GET` | `/health/camera` | Camera health check |

---

## ⚙️ Configuration

Edit the `.env` file to configure:

```ini
# Application
APP_NAME="Smart Attendance System"
APP_VERSION="1.0.0"
DEBUG=True

# Camera
CAMERA_INDEX=0           # Default camera
CAMERA_WIDTH=1280
CAMERA_HEIGHT=720

# Face Recognition
RECOGNITION_THRESHOLD=0.6   # Lower = more matches, higher = stricter
CONFIDENCE_THRESHOLD=0.7    # Face detection confidence
FACE_DETECTOR="retinaface"  # retinaface or yolov8
FACE_RECOGNIZER="insightface"  # insightface or facenet

# Image Processing
IMAGE_SIZE=640
ENABLE_CLAHE=True
ENABLE_FACE_ALIGNMENT=True

# Attendance Rules
DUPLICATE_PREVENTION=True
MARK_ONCE_PER_DAY=True

# Logging
LOG_LEVEL="INFO"
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=app/ --cov-report=term-missing

# Run specific test file
pytest tests/test_database.py -v
```

---

## 🖥️ Screenshots

> *Screenshots coming soon*

| Page | Preview |
|------|---------|
| Dashboard | 📊 |
| Register User | 👤 |
| Live Attendance | 📹 |
| Analytics | 📈 |

---

## 🛣️ Roadmap

### Phase 1 (Current)
- ✅ Core face detection & recognition
- ✅ User registration & management
- ✅ Live webcam attendance
- ✅ Image & video processing
- ✅ Analytics dashboard
- ✅ Report generation (CSV/Excel/PDF)

### Phase 2 (Planned)
- 🔄 Face anti-spoofing (liveness detection)
- 🔄 Multi-camera support
- 🔄 Email/SMS notifications
- 🔄 QR code backup attendance
- 🔄 Cloud sync (AWS/Azure)

### Phase 3 (Future)
- 🔄 Mobile app (Flutter)
- 🔄 Real-time dashboard with WebSockets
- 🔄 Advanced analytics with ML predictions
- 🔄 Integration with HRMS/ERP systems

---

## 🛠️ Technology Stack

| Technology | Purpose |
|------------|---------|
| **Python 3.12** | Core programming language |
| **OpenCV 4.9** | Computer vision & image processing |
| **InsightFace** | Face detection & recognition |
| **PyTorch 2.2** | Deep learning framework |
| **FastAPI 0.109** | High-performance REST API |
| **Streamlit 1.31** | Interactive web dashboard |
| **SQLite** | Lightweight embedded database |
| **Plotly 5.19** | Interactive data visualization |
| **ReportLab** | PDF report generation |
| **OpenPyXL** | Excel file generation |

---

## 🔧 Troubleshooting

### Common Issues

**Q: Camera not working**
- Check `CAMERA_INDEX` in `.env`
- Ensure no other application is using the camera
- Test with `python -c "import cv2; cap=cv2.VideoCapture(0); print(cap.isOpened())"`

**Q: Face not detected**
- Ensure good lighting conditions
- Face should be clearly visible, not occluded
- Try lowering `CONFIDENCE_THRESHOLD` in `.env`

**Q: Low recognition accuracy**
- Register with multiple face samples (3-5 images)
- Ensure diverse angles and lighting in enrollment images
- Lower `RECOGNITION_THRESHOLD` for more matches

**Q: Backend connection refused**
- Ensure FastAPI is running: `python run.py backend`
- Check port 8000 is available
- Verify `API_URL` in Streamlit settings

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Code Style
- Follow PEP 8 guidelines
- Use type hints
- Write docstrings for all functions
- Maintain test coverage

---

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
  Made with ❤️ using Python, Computer Vision & Deep Learning
  <br>
  © 2024 Smart Attendance System
</p>
