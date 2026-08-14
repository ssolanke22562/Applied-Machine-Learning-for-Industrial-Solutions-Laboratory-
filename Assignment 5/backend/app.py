import io
import base64
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import xgboost as xgb

# Matplotlib headless backend
plt.switch_backend('Agg')

app = Flask(__name__)
CORS(app)

# Global variables for models and visualizations
trained_models = {}
model_metrics = {}
visualizations = {}

def initialize_models():
    """Generates synthetic dataset and pre-trains Logistic Regression and XGBoost."""
    global trained_models, model_metrics, visualizations
    
    np.random.seed(42)
    n_samples = 1200
    
    age = np.random.randint(20, 80, n_samples)
    bmi = np.random.normal(26, 5, n_samples)
    blood_pressure = np.random.normal(125, 15, n_samples)
    cholesterol = np.random.normal(210, 35, n_samples)
    glucose = np.random.normal(105, 25, n_samples)
    
    # Risk calculation rule for synthetic ground truth
    risk_score = (age / 75) * 0.2 + (bmi / 35) * 0.25 + (blood_pressure / 140) * 0.2 + (cholesterol / 240) * 0.15 + (glucose / 140) * 0.2
    disease_present = (risk_score > (np.median(risk_score) + 0.05)).astype(int)
    
    df = pd.DataFrame({
        'age': age,
        'bmi': bmi,
        'blood_pressure': blood_pressure,
        'cholesterol': cholesterol,
        'glucose': glucose,
        'disease': disease_present
    })
    
    # 1. Heatmap
    plt.figure(figsize=(7, 5))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap='Blues', cbar=True)
    plt.title('Feature Correlation Matrix')
    visualizations['heatmap'] = plot_to_base64()
    
    X = df[['age', 'bmi', 'blood_pressure', 'cholesterol', 'glucose']]
    y = df['disease']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 2. Train Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_acc = accuracy_score(y_test, lr_pred)
    lr_cm = confusion_matrix(y_test, lr_pred)
    
    plt.figure(figsize=(5, 4))
    sns.heatmap(lr_cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix: Logistic Regression')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    lr_cm_img = plot_to_base64()
    
    trained_models['logistic'] = lr
    model_metrics['logistic'] = {
        'accuracy': round(lr_acc * 100, 1),
        'cm_img': lr_cm_img
    }
    
    # 3. Train XGBoost
    xgb_model = xgb.XGBClassifier(eval_metric='logloss', random_state=42)
    xgb_model.fit(X_train, y_train)
    xgb_pred = xgb_model.predict(X_test)
    xgb_acc = accuracy_score(y_test, xgb_pred)
    xgb_cm = confusion_matrix(y_test, xgb_pred)
    
    plt.figure(figsize=(5, 4))
    sns.heatmap(xgb_cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix: XGBoost')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    xgb_cm_img = plot_to_base64()
    
    trained_models['xgboost'] = xgb_model
    model_metrics['xgboost'] = {
        'accuracy': round(xgb_acc * 100, 1),
        'cm_img': xgb_cm_img
    }

def plot_to_base64():
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight', dpi=100)
    img.seek(0)
    base64_img = base64.b64encode(img.getvalue()).decode('utf-8')
    plt.close('all')
    return f"data:image/png;base64,{base64_img}"

# Initialize models on startup
initialize_models()

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'Invalid request body'}), 400
            
        model_choice = data.get('model', 'logistic')
        if model_choice not in trained_models:
            return jsonify({'error': 'Selected model not available'}), 400
            
        model = trained_models[model_choice]
        metrics = model_metrics[model_choice]
        
        # Extract features
        features = np.array([[
            float(data.get('age', 0)),
            float(data.get('bmi', 0)),
            float(data.get('blood_pressure', 0)),
            float(data.get('cholesterol', 0)),
            float(data.get('glucose', 0))
        ]])
        
        # Predict probability
        proba = model.predict_proba(features)[0]
        disease_chance = round(float(proba[1]) * 100, 1)
        prediction = int(model.predict(features)[0])
        
        risk_level = "High Risk" if disease_chance >= 50 else "Low Risk"
        disease_type = "Metabolic / Cardiovascular Risk Detected" if prediction == 1 else "No Significant Disease Detected"
        
        return jsonify({
            'success': True,
            'model_name': 'Logistic Regression' if model_choice == 'logistic' else 'XGBoost Classifier',
            'disease_chance': disease_chance,
            'risk_level': risk_level,
            'disease_type': disease_type,
            'accuracy': metrics['accuracy'],
            'heatmap_img': visualizations['heatmap'],
            'confusion_matrix_img': metrics['cm_img']
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
