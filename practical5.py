# Practical - 05
# Deploy ML Model using Flask / Django

# =========================================================
# TRAIN AND SAVE MODEL
# =========================================================

from sklearn.linear_model import LinearRegression
import numpy as np
import pickle

# Training Data
X = np.array([[1], [2], [3], [4], [5]])

Y = np.array([30000, 40000, 50000, 60000, 70000])

# Create Model
model = LinearRegression()

# Train Model
model.fit(X, Y)

# Save Model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved")



# =========================================================
# CREATE FLASK APP
# =========================================================

from flask import Flask, request, jsonify
import pickle
import numpy as np

# Create App
app = Flask(__name__)

# Load Saved Model
model = pickle.load(open("model.pkl", "rb"))

# Home Route
@app.route("/")
def home():

    return "ML Model is running!"

# Prediction Route
@app.route("/predict", methods=["POST"])
def predict():

    # Get JSON Data
    data = request.get_json()

    experience = data["Experience"]

    # Prediction
    prediction = model.predict(np.array([[experience]]))

    # Return Result
    return jsonify({
        "Predicted Salary": int(prediction[0])
    })

# Run App
if __name__ == "__main__":

    app.run(debug=True)