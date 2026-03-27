from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import io

model = load_model("deepfake_detection_xception_180k_14epochs.h5")

def preprocess_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).resize((299, 299))
    image = np.array(image) / 255.0
    return np.expand_dims(image, axis=0)

def detect_ai(image_bytes):
    input_tensor = preprocess_image(image_bytes)
    prediction = model.predict(input_tensor)[0]
    return {
        "ai_generated": bool(np.argmax(prediction)),
        "confidence": float(np.max(prediction))
    }