# Blood Cell Analysis

A comprehensive deep learning project for blood cell detection and classification using state-of-the-art computer vision models.

## 🩸 Overview

This project implements multiple deep learning architectures for automated blood cell analysis, including:
- **Classification Models**: ResNet, EfficientNet, ConvNeXt
- **Detection Models**: YOLO, Faster R-CNN
- **Explainability**: GradCAM visualizations
- **Interactive Web Interface**: React + FastAPI

## 🏗️ Project Structure

```
├── backend/          # FastAPI backend server
├── frontend/         # React frontend application
├── models/           # Model architectures (classification & detection)
├── training/         # Training scripts and utilities
├── inference/        # ONNX export and prediction
├── evaluation/       # Model evaluation and metrics
├── explainability/   # GradCAM and visualization tools
├── datasets/         # Dataset loaders and transforms
├── experiments/      # Training runs and checkpoints
├── scripts/          # Utility scripts for training/evaluation
└── data/             # Data directory (raw, processed, augmented)
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Node.js 16+
- CUDA-capable GPU (recommended)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/blood-cell-analysis.git
   cd blood-cell-analysis
   ```

2. **Backend Setup**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Frontend Setup**
   ```bash
   cd frontend
   npm install
   ```

### Running the Application

#### Using Docker (Recommended)

```bash
docker-compose up --build
```

#### Manual Setup

**Backend:**
```bash
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

**Frontend:**
```bash
cd frontend
npm run dev
```

Access the application at `http://localhost:5173`

## 📊 Features

- **Multi-Model Support**: Train and compare multiple architectures
- **Real-time Detection**: Upload images for instant blood cell detection
- **AI-Powered Reports**: Gemini-based hematology reports
- **Interactive Chat**: Ask questions about blood cell analysis
- **Model Explainability**: Visualize what the model is looking at
- **Comprehensive Evaluation**: Confusion matrices, error analysis, metrics

## 🧪 Training Models

### Classification Models

```bash
python scripts/train_efficientnetv2s.py
python scripts/train_convnext.py
```

### Detection Models

```bash
python scripts/train_yolo.py
```

## 📈 Evaluation

```bash
python scripts/evaluate_models.py
python scripts/analyze_errors.py
python scripts/run_gradcam.py
```

## 🔧 Configuration

Configuration files are located in the `configs/` directory. Modify training parameters, model architectures, and hyperparameters as needed.

## 📝 API Documentation

Once the backend is running, access the API docs at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## 🐳 Docker Support

Build and run with Docker:

```bash
docker-compose -f docker-compose.yml up --build
```

See [DOCKER_README.md](DOCKER_README.md) for detailed Docker instructions.

## 📄 License

This project is licensed under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**Note**: This is an academic/research project for blood cell analysis using deep learning.
