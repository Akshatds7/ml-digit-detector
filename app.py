from flask import Flask, request, jsonify, render_template_string
from tensorflow.keras.models import load_model
import numpy as np
import cv2
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

model = load_model("digit_cnn.h5")

# Simple HTML upload form
@app.route("/", methods=["GET"])
def home():
    return render_template_string("""
        <!doctype html>
        <title>Digit Recognition</title>
        <h1>Upload a digit image (28x28)</h1>
        <form action="/predict" method="post" enctype="multipart/form-data">
          <input type="file" name="file">
          <input type="submit" value="Upload">
        </form>
    """)

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    img = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(img, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (28, 28)) / 255.0
    img = img.reshape(1, 28, 28, 1)

    pred = np.argmax(model.predict(img))
    return jsonify({"prediction": int(pred)})

if __name__ == "__main__":
    app.run(debug=True)
