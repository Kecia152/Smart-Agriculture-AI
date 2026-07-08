# Smart Agriculture AI System

An AI-powered smart agriculture decision-support platform designed to help farmers make data-driven decisions using Machine Learning, Deep Learning, and Generative AI technologies.

The system provides intelligent solutions for crop recommendation, irrigation guidance, crop disease detection, yield prediction, market price forecasting, subsidy information, and an AI-based agricultural assistant through a unified web application.

## Features

### Agricultural Decision Support
- Crop Recommendation based on soil and environmental parameters
- Smart Irrigation Advisory
- Crop Yield Prediction
- Agricultural Market Price Forecasting
- Government Subsidy Information Module

### Crop Disease Detection
- Deep learning-based crop disease identification using leaf images
- Image upload-based disease prediction
- Disease classification with confidence scores

### AI Farming Assistant
- Generative AI-powered agricultural chatbot
- Powered by Groq API
- Natural language interaction for farming-related queries
- Multilingual conversation support
- Voice input and speech response support
- Chat history management

### User Management
- User registration and authentication
- User dashboard
- Activity history tracking
- Admin management functionality

## Machine Learning and AI Models

### Crop Recommendation
- Model: Random Forest Classifier
- Input Parameters:
  - Nitrogen (N)
  - Phosphorus (P)
  - Potassium (K)
  - Temperature
  - Humidity
  - Soil pH
  - Rainfall

- Output:
  - Recommended crops

### Crop Disease Detection
- Model: EfficientNet-based Deep Learning Model
- Input:
  - Crop leaf images

- Output:
  - Disease classification with confidence score

### Market Price Forecasting
- Models:
  - LSTM Time Series Model
  - ARIMA Forecasting

- Output:
  - Future commodity price trends

### Yield Prediction
- Machine Learning-based yield prediction model
- Estimates crop production based on agricultural parameters

## Technology Stack

### Backend
- Python
- Flask
- SQLAlchemy

### Frontend
- HTML
- CSS
- JavaScript

### Machine Learning and Data Processing
- Scikit-learn
- TensorFlow
- Keras
- Pandas
- NumPy

### Database
- SQLite

### Generative AI
- Groq API

## System Architecture

The system follows a modular architecture:

### User Interface Layer
Provides a farmer-friendly interface for:
- Entering agricultural details
- Uploading crop images
- Viewing AI predictions
- Interacting with the AI assistant

### Application Layer
Developed using Flask and responsible for:
- Handling user requests
- Managing application logic
- Connecting frontend with AI/ML modules

### AI/ML Layer
Contains trained models for:
- Crop recommendation
- Disease detection
- Irrigation guidance
- Yield prediction
- Market forecasting

### Data Layer
Manages:
- User information
- Prediction history
- Chat history
- Agricultural datasets

## Project Structure

```
Smart-Agriculture-AI/
│
├── ai/                         # AI modules
├── model/                      # Trained model files
├── static/                     # CSS, JavaScript and images
├── templates/                  # Flask HTML templates
├── utils/                      # Utility functions
│
├── app.py                      # Main Flask application
├── requirements.txt            # Project dependencies
├── train_yield_model.py        # Yield model training
├── lstm_train.py               # LSTM model training
├── subsidies.json              # Subsidy information
└── README.md
```

## Installation and Setup

### Clone Repository

```bash
git clone https://github.com/Kecia152/Smart-Agriculture-AI.git
```

### Navigate to Project Directory

```bash
cd Smart-Agriculture-AI
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

Create a `.env` file:

```
GROQ_API_KEY=your_api_key_here
```

### Run Application

```bash
python app.py
```

Open:

```
http://127.0.0.1:5000
```

## Results

The implemented models achieved:

- Crop Recommendation:
  - Accuracy: 99.31%

- Crop Disease Detection:
  - Test Accuracy: approximately 95%

- Market Price Forecasting:
  - LSTM-based forecasting evaluated using MAE, RMSE, and MAPE metrics

The system demonstrates the application of Artificial Intelligence for improving agricultural decision-making and providing accessible farming support.

## Future Enhancements

- IoT sensor integration for real-time field monitoring
- Weather API integration
- Automated irrigation control
- Mobile application development
- Larger real-world agricultural datasets
- Improved personalized recommendations

## Author

Kecia Tamhane
