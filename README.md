# 🩺 AI-Driven Health Risk Screener

An educational demonstration of an AI-powered health risk assessment tool using machine learning and explainable AI (SHAP). This application predicts health risk levels based on common health metrics and provides personalized lifestyle recommendations.

**⚠️ IMPORTANT DISCLAIMER:** This is for educational purposes only and not intended as medical advice. Always consult healthcare professionals for actual health assessments.

## 🚀 Features

- **Interactive Web Interface**: Built with Streamlit for easy use
- **Risk Prediction**: Uses RandomForest classifier to predict Low/Moderate/High risk levels
- **Explainable AI**: SHAP-based explanations show which factors influence predictions
- **Lifestyle Recommendations**: Personalized tips based on input metrics
- **Synthetic Data Generation**: Creates realistic health data for model training
- **Probability Visualization**: Bar chart showing risk probabilities

## 📊 Input Parameters

- Age (18-90)
- BMI (15.0-45.0)
- Systolic Blood Pressure (90-200)
- Diastolic Blood Pressure (50-120)
- Cholesterol (120-350)
- Fasting Glucose (60-300)
- Heart Rate (40-130)
- Physical Activity (days/week: 0-7)
- Smoking status

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.7+
- pip package manager

### 1. Clone or Download
```bash
cd /path/to/your/projects
git clone <repository-url> health_risk_screener
cd health_risk_screener
```

### 2. Install Dependencies
```bash
pip install streamlit pandas numpy scikit-learn joblib shap matplotlib
```

### 3. Generate Training Data
```bash
python data_generator.py
```

### 4. Train the Model
```bash
python train_model.py
```

### 5. Run the Application
```bash
streamlit run health_app.py
```

The app will open in your default web browser at `http://localhost:8501`

## 📁 Project Structure

```
health_risk_screener/
├── health_app.py          # Main Streamlit application
├── data_generator.py      # Synthetic health data generation
├── train_model.py         # Model training script
├── synthetic_health.csv   # Generated training data
├── models/
│   └── health_model.pkl   # Trained RandomForest model
└── README.md             # This file
```

## 🔬 How It Works

1. **Data Generation**: Creates synthetic health data with realistic correlations and risk patterns
2. **Model Training**: Trains a RandomForest classifier on the synthetic dataset
3. **Risk Assessment**: Uses the trained model to predict health risk levels
4. **Explainability**: SHAP values explain which input factors contributed to the prediction
5. **Recommendations**: Provides targeted lifestyle advice based on input values

## 📈 Model Performance

The RandomForest model achieves good performance on synthetic data with proper feature engineering and hyperparameter tuning.

## 🤝 Contributing

This is an educational project. Feel free to:
- Report issues
- Suggest improvements
- Add new features
- Enhance the model or interface

## 📜 License

This project is for educational purposes. Please review and comply with applicable data privacy and healthcare regulations if adapting for real-world use.

## ⚠️ Medical Disclaimer

This application is NOT a substitute for professional medical advice, diagnosis, or treatment. The predictions are based on synthetic data and statistical models only. Always seek the advice of qualified healthcare providers with questions about your health or medical conditions.

---

**Built with ❤️ for educational purposes**
