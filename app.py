"""
ASSIGNMENT 1: Logistic Regression - Flask Application
Serves predictions for both CSV and MNIST data
"""

import os
import sys
import numpy as np
import joblib
import io
from PIL import Image
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from sklearn.preprocessing import StandardScaler
import traceback

import utils.transport
import utils.session
app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB max file size

# ============ LOAD MODELS ============
print("Loading models...")

try:
    csv_model = joblib.load('models/logistic_regression_csv.pkl')
    mnist_model = joblib.load('models/logistic_regression_mnist.pkl')
    csv_scaler = joblib.load('models/csv_scaler.pkl')
    mnist_scaler = joblib.load('models/mnist_scaler.pkl')
    stats = joblib.load('models/model_stats.pkl')
    print("✓ All models loaded successfully!")
except FileNotFoundError as e:
    print(f"✗ Error loading models: {e}")
    print("Please run: python train_model.py")
    sys.exit(1)

# ============ ROUTES ============

@app.route('/')
def home():
    """Home page"""
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    """Dashboard with metrics"""
    return render_template('dashboard.html', stats=stats)

@app.route('/api/stats')
def get_stats():
    """Get model statistics"""
    return jsonify(stats)

@app.route('/predict/csv', methods=['POST'])
def predict_csv():
    """
    Predict on CSV data
    Expected JSON: {"Pclass": 1, "Age": 25, "SibSp": 0, "Parch": 0, "Fare": 100}
    """
    try:
        data = request.get_json()
        
        # Extract features in correct order
        features = ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare']
        values = np.array([data[f] for f in features]).reshape(1, -1)
        
        # Scale
        values_scaled = csv_scaler.transform(values)
        
        # Predict
        prediction = csv_model.predict(values_scaled)[0]
        probability = csv_model.predict_proba(values_scaled)[0]
        
        result = {
            "success": True,
            "prediction": int(prediction),
            "prediction_label": "Survived" if prediction == 1 else "Did Not Survive",
            "probability": {
                "not_survived": round(float(probability[0]), 4),
                "survived": round(float(probability[1]), 4)
            },
            "confidence": round(float(max(probability)), 4)
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 400

@app.route('/predict/mnist', methods=['POST'])
def predict_mnist():
    """
    Predict on MNIST image
    Expected: image file upload
    """
    try:
        if 'image' not in request.files:
            return jsonify({"success": False, "error": "No image provided"}), 400
        
        file = request.files['image']
        
        # Load image
        img = Image.open(file.stream).convert('L')  # Grayscale
        img_array = np.array(img).flatten()  # Flatten to 1D
        img_array = img_array.reshape(1, -1)
        
        # Scale
        img_scaled = mnist_scaler.transform(img_array)
        
        # Predict
        prediction = mnist_model.predict(img_scaled)[0]
        probability = mnist_model.predict_proba(img_scaled)[0]
        
        result = {
            "success": True,
            "prediction": int(prediction),
            "probabilities": {
                str(i): round(float(prob), 4) 
                for i, prob in enumerate(probability)
            },
            "confidence": round(float(max(probability)), 4)
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 400

@app.route('/predict/mnist/raw', methods=['POST'])
def predict_mnist_raw():
    """
    Predict on raw pixel array
    Expected JSON: {"pixels": [array of 784 values]}
    """
    try:
        data = request.get_json()
        
        if 'pixels' not in data:
            return jsonify({"success": False, "error": "No pixels provided"}), 400
        
        pixels = np.array(data['pixels']).reshape(1, -1)
        
        # Scale
        pixels_scaled = mnist_scaler.transform(pixels)
        
        # Predict
        prediction = mnist_model.predict(pixels_scaled)[0]
        probability = mnist_model.predict_proba(pixels_scaled)[0]
        
        result = {
            "success": True,
            "prediction": int(prediction),
            "probabilities": {
                str(i): round(float(prob), 4) 
                for i, prob in enumerate(probability)
            },
            "confidence": round(float(max(probability)), 4)
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 400

@app.route('/test')
def test():
    """Test endpoint - verify models are loaded"""
    return jsonify({
        "status": "ok",
        "csv_model_loaded": csv_model is not None,
        "mnist_model_loaded": mnist_model is not None,
        "stats_available": stats is not None
    })

if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("ASSIGNMENT 1: Logistic Regression - Flask Server")
    print("=" * 70)
    print(f"Starting server on http://localhost:5001")
    print(f"Dashboard: http://localhost:5001/dashboard")
    print(f"API Test: http://localhost:5001/test")
    print("=" * 70 + "\n")
    
    app.run(debug=True, port=5001)
