# Smart Agriculture AI System

An AI-powered smart agriculture web application that assists farmers with agricultural decision-making using Machine Learning, Deep Learning, and Generative AI.
The platform combines multiple agriculture-focused modules into a single Flask application, including crop recommendation, irrigation guidance, crop disease detection, yield prediction, market price forecasting, subsidy information, and an AI assistant. The main focus is to combine multiple features into a single platform to support better farming decisions for an entire community.

---

## Features

### Crop Recommendation
- Suggests suitable crops based on soil and environmental parameters.
- Uses a trained machine learning model
- like Random Forest Classifier for prediction.

### Irrigation Guidance
- Provides irrigation recommendations based on agricultural input parameters.

### Crop Disease Detection
- Detects crop diseases from uploaded leaf images.
- Displays the predicted disease along with the model's confidence.
- Uses CNN-based disease classification model (EfficientNet)

### Yield Prediction
- Estimates crop yield using trained prediction models.
- Inputs: crop name, location, past mandi prices, arrivals
- expected price trends for better selling decisions

### Market Price Forecasting
- Forecasts agricultural commodity prices using historical market data.

### Government Subsidy Information
- Provides information about available agricultural subsidy schemes and redirects to the actual sites.

### AI Farming Assistant
- AI-powered chatbot built using the Groq API.
- Answers general agriculture-related questions.
- Supports multilingual conversations.

### User and Admin Management
- User registration and login.
- Admin login and dashboard.
- User activity tracking.
- Admin view

---

## Technology Stack

### Backend
- Python
- Flask


### Frontend
- HTML
- CSS
- JavaScript

### Machine Learning & AI
- Scikit-learn
- TensorFlow
- Keras
- Pandas
- NumPy

### Database
- SQLite

### Generative AI
- Groq API

---

## Project Structure

```
Smart-Agriculture-AI/
│
├── ai/
├── model/
├── static/
├── templates/
├── utils/
│
├── app.py
├── requirements.txt
├── train_yield_model.py
├── lstm_train.py
├── create_admin.py
├── subsidies.json
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Kecia152/Smart-Agriculture-AI.git
```

Move into the project directory:

```bash
cd Smart-Agriculture-AI
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file and add your API key:

```
GROQ_API_KEY=your_api_key
```

Run the application:

```bash
python app.py
```

Open your browser and visit:

```
http://127.0.0.1:5000
```

---

## Modules Included

- Crop Recommendation
- Irrigation Recommendation
- Crop Disease Detection
- Yield Prediction
- Market Price Forecasting
- AI Chat Assistant
- Government Subsidy Information
- User Authentication
- Admin Dashboard

---

## Future Improvements

- Integration with IoT-based sensors
- Improved forecasting models
- Mobile application support
- Enhanced multilingual capabilities
- Expanded agricultural datasets

---

## Author

Kecia Tamhane

B.Tech Computer Science Engineering
