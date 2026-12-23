# Cervical Cancer Screening Extensible AI System

This project is a complete, production-ready, end-to-end explainable AI system for cervical cancer screening. It uses a Convolutional Neural Network (CNN) based on EfficientNetB0 for high-accuracy classification, Grad-CAM for visual explainability, and an LLM + RAG (Retrieval-Augmented Generation) pipeline for clinical text explanations.

## Features

- **High-Accuracy Classification Phase**: Transfer learning via EfficientNetB0/ResNet50.
- **Deep Visual Explanations (Grad-CAM)**: Highlights abnormal regions that led to the model's prediction, avoiding black-box diagnostics.
- **Clinical AI Context (RAG + LLM)**: RAG combined with a vector database (FAISS) fetches exact medical guidelines and passages before generating an inference interpretation through OpenAI/Mistral.
- **Modern Medical UI**: A clean, responsive frontend tailored for medical professionals.
- **Report Generation**: Users can download a diagnostic PDF combining images and AI context.

## Project Structure
```bash
.
├── backend/
│   ├── main.py       # FastAPI Entrypoint (GET /, POST /predict)
│   ├── model.py      # EfficientNetB0 Architecture & Training logic
│   ├── gradcam.py    # Custom Grad-CAM Implementation
│   ├── rag.py        # Knowledge Base creation & FAISS search
│   ├── llm.py        # LLM Interpretation Engine (Mock fallback available)
│   └── utils.py      # Data Preprocessing & Strong Augmentations Pipeline
├── frontend/
│   ├── index.html    # Web Interface
│   ├── style.css     # UI Styling (White & Blue Medical Theme)
│   └── script.js     # Functionality & PDF Generation
├── data/             # Your local dataset (images/ + labels.csv)
├── models/           # Output directory for `.h5` model files
├── requirements.txt  # Python Dep Dependencies
└── README.md
```

## Setup & Running Locally

### 1. Prerequisites
- Python 3.9+
- Pip
- Virtual Environment (recommended)

### 2. Installation
Create a virtual environment and activate it:
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate
```

Install the required dependencies:
```bash
pip install -r requirements.txt
```

### 3. Model Training (Optional, using Herlev or similar datasets)
Place your dataset in the `data/` folder, ensuring you have an `images` folder and a `labels.csv` file mapping image names to categories.
```python
# To train the model, import and run the pipeline defined in `backend/model.py`
from backend.utils import prepare_dataset
from backend.model import train_model

train_ds, val_ds, test_ds, classes = prepare_dataset('data/labels.csv', 'data/images/')
model = train_model(train_ds, val_ds, test_ds, 'models/cervical_model.h5', num_classes=len(classes), class_names=classes)
```
*Note: If a model isn't detected at runtime by the API, the system safely falls back to a demonstration mode by initializing an untrained architecture layer to prevent runtime disruption.*

### 4. Running the Backend API
Start the FastAPI server:
```bash
cd backend
uvicorn main:app --reload --host 0.0.0.1 --port 8000
```
This starts the backend on `http://127.0.0.1:8000`. Wait for the vector database to build locally on the first boot. API Swagger docs will be available at `/docs`.

**Note on LLM Integration:**
To utilize real OpenAI explanations via LangChain, export your API key:
- `export OPENAI_API_KEY="sk-..."` (Linux/Mac)
- `set OPENAI_API_KEY="sk-..."` (Windows)
If no API key is provided, the backend falls back to a realistic mock output generation ensuring perfect, offline demo capability.

### 5. Running the Frontend UI
Simply open `frontend/index.html` in your web browser. Due to CORS enabling on the backend, you can serve it via a simple Python server or click it from the file explorer:
```bash
# In another terminal window:
cd frontend
python -m http.server 8080
```
Navigate to `http://localhost:8080` in your browser.

## Deployment Options

### Docker Deployment (Optional)
To containerize this stack:
1. Create a `Dockerfile`:
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ./backend /app/backend
WORKDIR /app/backend
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```
2. Build and run:
`docker build -t cervical-ai .` 
`docker run -p 8000:8000 cervical-ai`

### Cloud Setup
- **Render / Heroku**: Connect your Github repo, specify `requirements.txt`, and use the `uvicorn backend.main:app --host 0.0.0.0 --port $PORT` command.
- **HuggingFace Spaces**: Ideal for Gradio/Streamlit versions, but FastAPI can be converted using a Docker Space.

## Academic Quality
This implementation maintains strict modularity, high code clarity containing explanations, and robust error handling. Designed actively for scientific research, reviews, and hackathon demonstrations prioritizing **Explainable AI (XAI)**.

# final_year_project_mine
