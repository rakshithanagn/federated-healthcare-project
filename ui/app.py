import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from flask import Flask, request
import numpy as np
import pandas as pd

from models.model import create_model
from server.server import run_server
from explainability.shap_explain import get_explanation

app = Flask(__name__)

# 🔷 Load global model from server
coef, intercept = run_server()

model = create_model()

# 🔥 IMPORTANT FIX (initialize model properly)
X_dummy = np.array([[0, 0, 0], [1, 1, 1]])
y_dummy = np.array([0, 1])
model.fit(X_dummy, y_dummy)

# Set federated weights
model.coef_ = coef
model.intercept_ = intercept

# Background data for SHAP
background = pd.DataFrame({
    'age': [30, 40, 50],
    'glucose': [90, 120, 150],
    'bp': [70, 80, 90]
})

# 🔷 HOME PAGE (Stylish UI)
@app.route('/')
def home():
    return '''
    <html>
    <head>
        <title>Healthcare Prediction</title>
        <style>
            body {
                font-family: Arial;
                background: linear-gradient(to right, #4facfe, #00f2fe);
                text-align: center;
                padding: 50px;
            }
            .container {
                background: white;
                padding: 30px;
                border-radius: 10px;
                width: 350px;
                margin: auto;
                box-shadow: 0px 0px 15px gray;
            }
            input {
                margin: 10px;
                padding: 10px;
                width: 80%;
                border-radius: 5px;
                border: 1px solid #ccc;
            }
            button {
                background: #4facfe;
                color: white;
                padding: 10px 20px;
                border: none;
                border-radius: 5px;
                cursor: pointer;
            }
            button:hover {
                background: #0077ff;
            }
            h2 {
                color: #333;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h2>Healthcare Prediction</h2>
            <form method="post" action="/predict">
                <input type="number" name="age" placeholder="Age" required><br>
                <input type="number" name="glucose" placeholder="Glucose Level" required><br>
                <input type="number" name="bp" placeholder="Blood Pressure" required><br>
                <button type="submit">Predict</button>
            </form>
        </div>
    </body>
    </html>
    '''

# 🔷 PREDICTION PAGE
@app.route('/predict', methods=['POST'])
def predict():
    age = float(request.form['age'])
    glucose = float(request.form['glucose'])
    bp = float(request.form['bp'])

    data = np.array([[age, glucose, bp]])

    prediction = model.predict(data)[0]

    # SHAP explanation
    explanation = get_explanation(model, background)

    result = "Diabetic ⚠️" if prediction == 1 else "Not Diabetic ✅"

    return f'''
    <html>
    <head>
        <style>
            body {{
                font-family: Arial;
                background: linear-gradient(to right, #43e97b, #38f9d7);
                text-align: center;
                padding: 50px;
            }}
            .result-box {{
                background: white;
                padding: 30px;
                border-radius: 10px;
                width: 400px;
                margin: auto;
                box-shadow: 0px 0px 15px gray;
            }}
            h2 {{
                color: #333;
            }}
        </style>
    </head>
    <body>
        <div class="result-box">
            <h2>Prediction Result</h2>
            <h3>{result}</h3>

            <h4>Explanation:</h4>
            <p>Age Impact: {explanation[0]:.2f}</p>
            <p>Glucose Impact: {explanation[1]:.2f}</p>
            <p>BP Impact: {explanation[2]:.2f}</p>

            <br>
            <a href="/">🔙 Go Back</a>
        </div>
    </body>
    </html>
    '''

if __name__ == '__main__':
    app.run(debug=True)