from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

# Load model
with open("risk_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

@app.route("/")
def home():
    return "API running"

@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.json

        input_data = np.array([[

            data["annual_revenue"],
            data["collateral_value"],
            data["credit_score"],
            data["debt_ratio"],
            data["document_completeness"],
            data["requested_loan_amount"],
            data["years_in_business"]

        ]])

        # Risk prediction
        prediction = model.predict(input_data)

        # Probability prediction
        probabilities = model.predict_proba(input_data)

        predicted_label = label_encoder.inverse_transform(prediction)[0]

        probability_score = float(np.max(probabilities))

        return jsonify({

            "prediction": predicted_label,
            "probability": probability_score

        })

    except Exception as e:
        return jsonify({"error": str(e)})
    

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)