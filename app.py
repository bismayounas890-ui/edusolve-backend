import os
import pickle
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Explicitly allow Frontend requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Safely load the dataset models
try:
    with open(os.path.join(BASE_DIR, 'best_complaint_model.pickle'), 'rb') as f:
        model = pickle.load(f)
    with open(os.path.join(BASE_DIR, 'tfidf_vectorizer.pickle'), 'rb') as f:
        tfidf = pickle.load(f)
    with open(os.path.join(BASE_DIR, 'label_encoder.pickle'), 'rb') as f:
        le_dept = pickle.load(f)
    print("🤖 All ML Models Loaded Successfully!")
except Exception as e:
    print("❌ Model Loading Error:", str(e))
    @app.route('/', methods=['GET'])
def home():
    return jsonify({
        'status': 'success',
        'message': 'EduSolve Backend is running!',
        'endpoint': '/predict'
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        complaint_text = data.get('complaint', '')

        if not complaint_text:
            return jsonify({'error': 'No text provided'}), 400

        # Feature Vectorization
        text_features = tfidf.transform([complaint_text]).toarray()
        numeric_features = np.array([[24]]) 
        final_features = np.hstack((text_features, numeric_features))

        # 1. Prediction via ML Model
        prediction_numeric = model.predict(final_features)
        predicted_department = le_dept.inverse_transform(prediction_numeric)[0]

        # 2. Exhibition Smart Rules (Override triggers)
        complaint_lower = complaint_text.lower()
        
        transport_keywords = ['bus', 'buses', 'transport', 'route', 'driver', 'van', 'timing', 'timings']
        hostel_keywords = ['hostel', 'room', 'warden', 'mess', 'fan', 'bed', 'lock']
        academic_keywords = ['wifi', 'internet', 'lab', 'portal', 'slow', 'library', 'computer', 'exam', 'class']

        if any(keyword in complaint_lower for keyword in transport_keywords):
            predicted_department = 'Transport'
        elif any(keyword in complaint_lower for keyword in hostel_keywords):
            predicted_department = 'Hostel'
        elif any(keyword in complaint_lower for keyword in academic_keywords):
            predicted_department = 'Academic'

        return jsonify({
            'status': 'success',
            'department': predicted_department
        })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

if __name__ == '__main__':
    print("🚀 AI Backend Server is active on http://127.0.0.1:5000")
    app.run(port=5000, debug=False) # Turned debug off to prevent terminal freeze
