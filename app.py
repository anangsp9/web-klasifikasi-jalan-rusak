import os
import io
import base64
import numpy as np
from PIL import Image
import requests
from flask import Flask, render_template, request, jsonify
import tensorflow as tf

# =======================
# KONFIGURASI APLIKASI
# =======================
app = Flask(__name__)

CLASS_NAMES = ["good", "poor", "satisfactory", "very_poor"]
IMG_SIZE = (224, 224)
MODEL_PATH = "MobileNetV2-v2-eks2-jalan-rusak-96.13.keras"   # ⬅️ file model keras

# =======================
# LOAD MODEL (.keras)
# =======================
print("Memuat model dari:", MODEL_PATH)
model = tf.keras.models.load_model(MODEL_PATH)
print("Model berhasil dimuat.")

# =======================
# FUNGSI BANTU
# =======================
def preprocess_image(pil_img):
    img = pil_img.convert("RGB")
    img = img.resize(IMG_SIZE)
    img_array = np.array(img).astype("float32")
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def load_image_from_url(url: str) -> Image.Image:
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    img_bytes = io.BytesIO(resp.content)
    img = Image.open(img_bytes)
    return img


def load_image_from_base64(data_url: str) -> Image.Image:
    header, encoded = data_url.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    img = Image.open(io.BytesIO(img_bytes))
    return img


# =======================
# ROUTES
# =======================
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        pil_img = None
        source = None

        if "image" in request.files and request.files["image"].filename != "":
            pil_img = Image.open(request.files["image"].stream)
            source = "upload"

        if pil_img is None:
            image_url = request.form.get("image_url", "").strip()
            if image_url:
                pil_img = load_image_from_url(image_url)
                source = "url"

        if pil_img is None:
            image_data = request.form.get("image_data", "").strip()
            if image_data:
                pil_img = load_image_from_base64(image_data)
                source = "camera"

        if pil_img is None:
            return jsonify({"success": False, "error": "Tidak ada gambar yang diterima."}), 400

        input_tensor = preprocess_image(pil_img)
        preds = model.predict(input_tensor)[0]

        class_index = int(np.argmax(preds))
        class_name = CLASS_NAMES[class_index]
        probs = {CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))}

        return jsonify({
            "success": True,
            "predicted_class": class_name,
            "class_index": class_index,
            "probabilities": probs,
            "source": source
        })

    except Exception as e:
        print("Error di /predict:", e)
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
