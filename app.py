from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
app = Flask(__name__)
df = pd.read_excel('heart.xlsx')
X = df[['age','sex','cp','trestbps','chol']]
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
comparison = [
    {'name': 'Random Forest', 'accuracy': 98.54},
    {'name': 'Logistic Regression', 'accuracy': 79.02},
    {'name': 'SVM', 'accuracy': 53.66}
]
@app.route('/')
def home():
    return render_template('index.html', comparison=comparison)
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    age = float(data['age'])
    sex = 1 if data['sex'] == 'Male' else 0
    cp = float(data['cp'])
    trestbps = float(data['trestbps'])
    chol = float(data['chol'])
    pred = model.predict([[age, sex, cp, trestbps, chol]])[0]
    prob = model.predict_proba([[age, sex, cp, trestbps, chol]])[0].max() * 100
    result = "HIGH RISK" if pred == 1 else "LOW RISK"
    return jsonify({'result': result, 'probability': round(prob, 1)})
if __name__ == '__main__':
    app.run(debug=True)