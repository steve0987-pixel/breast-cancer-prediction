import pickle 
from flask import Flask, jsonify, render_template, request
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

model_data = pickle.load(open('data/models/breast_cancer_model_v3.pkl','rb'))
model = model_data['model']
scaler = model_data['scaler']

application = Flask(__name__)
app = application

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [float(x) for x in request.form.values()]
        final_features = np.array([features])

        scaled_features = scaler.transform(final_features)

        prediction = model.predict(scaled_features)[0]

        output = 'Malignant' if prediction == 1 else 'Benign'

        return render_template('index.html', prediction_text=f'Tumor is {output}')

    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')
    
if __name__ == '__main__':
    app.run(debug=True)

