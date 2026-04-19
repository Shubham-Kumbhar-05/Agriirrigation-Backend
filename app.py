from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import google.generativeai as genai

import os

API_KEY = os.getenv("API_KEY")

genai.configure(api_key=API_KEY)
model_chat = genai.GenerativeModel("gemini-2.5-flash")

app = Flask(__name__)
CORS(app)

# Load model
model = load_model("keras_model.h5")

# ✅ Updated Labels (IMPORTANT)
labels = {
    0: "Rice Leaf Blast (Magnaporthe grisea)",
    1: "Tomato Late Blight (Phytophthora infestans)",
    2: "Banana Bunchy Top Virus (BBTV)",
    3: "Wheat Brown Rust",
    4: "Wheat Yellow Rust",
    5: "Potato Early Blight (Alternaria solani)",
    6: "Tomato Yellow Leaf Curl Virus (ToLCNDV)",
    7: "Citrus Canker (Xanthomonas axonopodis)",
    8: "Corn/Maize Common Rust (Puccinia sorghi)",
    9: "Sugarcane Red Rot (Colletotrichum falcatum)",
    10: "Cucumber/Muskmelon Downy Mildew"
}

# ✅ SAME preprocessing as working logic
def preprocess_image(img):
    img = img.resize((224, 224))
    img = np.asarray(img)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.route("/predict", methods=["POST"])
def predict():
    try:
        file = request.files["image"]
        img = Image.open(file).convert("RGB")

        processed = preprocess_image(img)

        prediction = model.predict(processed)
        class_index = int(np.argmax(prediction))
        confidence = float(np.max(prediction))

        return jsonify({
            "disease": labels[class_index],
            "confidence": round(confidence * 100, 2)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        })
    
@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json()
        user_msg = data.get("message")

        prompt = f"""
        You are an expert agriculture assistant.
        Give practical advice to farmers.

        Question: {user_msg}
        Answer in simple Hinglish.
        """

        response = model_chat.generate_content(prompt)

        return jsonify({
            "reply": response.text
        })

    except Exception as e:
        return jsonify({
            "reply": "Error in chatbot",
            "error": str(e)
        })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)