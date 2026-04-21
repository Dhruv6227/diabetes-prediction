# Diabetes Prediction System

An AI-powered web application that predicts the risk of diabetes based on medical metrics. The project features a robust Scikit-Learn machine learning pipeline deployed via a FastAPI backend, and a modern, responsive React frontend.

## 🚀 Features

- **Machine Learning**: RandomForest classification trained on the PIMA Indians dataset.
- **FastAPI Backend**: High-performance REST API with strict Pydantic validation.
- **React Frontend**: Modern UI built with React, Vite, Tailwind CSS, and Framer Motion.
- **Risk Analysis**: Not only predicts risk (Healthy vs. At Risk) but also highlights specific clinical risk factors (e.g., High glucose, Elevated BMI).
- **Confidence Score**: Provides a probability percentage for the prediction.

## 📁 Project Structure

- `backend/`: FastAPI application and machine learning model.
  - `main.py`: The FastAPI application serving the `/predict` endpoint.
  - `train_model.py`: Script to train the RandomForest model and save it as `model.pkl`.
  - `requirements.txt`: Python dependencies.
- `frontend/`: React application built with Vite.
  - Modern, responsive UI designed for medical data entry and results display.

## 🛠️ Setup Instructions

### Backend Setup

1. Navigate to the backend directory:
   ```bash
   cd backend
   ```
2. (Optional but recommended) Create and activate a virtual environment.
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Train the model (this will generate the `model.pkl` file):
   ```bash
   python train_model.py
   ```
5. Start the FastAPI server:
   ```bash
   uvicorn main:app --reload
   ```
   The backend will run on `http://localhost:8000`. You can view the API documentation at `http://localhost:8000/docs`.

### Frontend Setup

1. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```
2. Install the dependencies:
   ```bash
   npm install
   ```
3. Start the development server:
   ```bash
   npm run dev
   ```
   The frontend will run on the port specified by Vite (usually `http://localhost:5173`).

## 📊 API Reference

### `POST /predict`
Evaluates patient data and returns a prediction.

**Request Body (JSON):**
```json
{
  "pregnancies": 2,
  "glucose": 120.0,
  "blood_pressure": 70.0,
  "skin_thickness": 30.0,
  "insulin": 80.0,
  "bmi": 25.5,
  "diabetes_pedigree": 0.5,
  "age": 33
}
```

**Response (JSON):**
```json
{
  "prediction": 0,
  "label": "Healthy",
  "confidence": 85.5,
  "risk_factors": []
}
```

## 📝 License
This project is open-source and available under the MIT License.
