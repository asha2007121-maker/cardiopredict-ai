from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# Load Dataset
df = pd.read_excel('heart.xlsx')
X = df[['age', 'sex', 'cp', 'trestbps', 'chol']]
y = df['target']
feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale for Logistic Regression & SVM
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Models - Real Accuracy Calculation
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_scaled, y_train)

svm_model = SVC(probability=True)
svm_model.fit(X_train_scaled, y_train)

# Calculate REAL Accuracy from Test Data (No Hardcoded Values)
comparison = [
    {'name': 'Random Forest', 'accuracy': round(accuracy_score(y_test, rf_model.predict(X_test)) * 100, 2)},
    {'name': 'Logistic Regression', 'accuracy': round(accuracy_score(y_test, lr_model.predict(X_test_scaled)) * 100, 2)},
    {'name': 'SVM', 'accuracy': round(accuracy_score(y_test, svm_model.predict(X_test_scaled)) * 100, 2)},
]

# Feature Importance for Explainable AI
importances = rf_model.feature_importances_

@app.route('/')
def home():
    return render_template('index.html', comparison=comparison)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        age = float(data['age'])
        sex = 1 if data['sex'] == 'Male' else 0
        cp = float(data['cp'])
        trestbps = float(data['trestbps'])
        chol = float(data['chol'])

        input_data = [[age, sex, cp, trestbps, chol]]
        pred = rf_model.predict(input_data)[0]
        prob = rf_model.predict_proba(input_data)[0].max() * 100
        result = "HIGH RISK" if pred == 1 else "LOW RISK"

        # Explainable AI - Top Risk Factor
        input_dict = dict(zip(feature_names, input_data[0]))
        # Simple explanation based on values
        if trestbps > 140:
            reason = "High resting blood pressure is a major contributing factor."
        elif chol > 240:
            reason = "High cholesterol level is a major contributing factor."
        elif cp >= 2:
            reason = "Type of chest pain reported is a major contributing factor."
        elif age > 55:
            reason = "Age is a contributing factor to the risk level."
        else:
            reason = "All clinical values are within a relatively normal range."

        disclaimer = "This is an educational screening tool, not a medical diagnosis. Please consult a doctor."

        return jsonify({
            'result': result,
            'probability': round(prob, 1),
            'explanation': reason,
            'disclaimer': disclaimer,
            'feature_importance': {name: round(float(imp), 3) for name, imp in zip(feature_names, importances)}
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# CORRECTED: Heart Rate Check (NOT ECG Classification)
# BPM alone cannot diagnose ECG rhythm abnormalities
@app.route('/heart-rate-check', methods=['POST'])
def heart_rate_check():
    try:
        data = request.get_json()
        bpm = float(data['bpm'])

        if bpm < 60:
            status = "Low Heart Rate (Bradycardia Range)"
            message = "Your heart rate is below the normal resting range. If you feel dizzy or tired, please consult a doctor."
        elif bpm <= 100:
            status = "Normal Heart Rate"
            message = "Your heart rate is within the normal resting range of 60-100 BPM."
        elif bpm <= 120:
            status = "Elevated Heart Rate"
            message = "Your heart rate is slightly elevated. This may be due to stress, caffeine, fever, or physical activity. Please rest and re-check."
        else:
            status = "High Heart Rate (Tachycardia Range)"
            message = "Your heart rate is significantly high. Please rest immediately and seek medical advice if symptoms continue."

        note = "Note: This is a heart-rate screening based on BPM only. It is NOT an ECG waveform analysis and cannot detect rhythm abnormalities."

        return jsonify({'bpm': bpm, 'status': status, 'message': message, 'note': note})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)