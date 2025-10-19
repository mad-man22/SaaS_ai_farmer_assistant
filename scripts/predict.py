import os
import sys
import json
import base64
import logging
import contextlib
import io
import numpy as np
import tensorflow as tf
from PIL import Image
from datetime import datetime

# Suppress TensorFlow logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
tf.get_logger().setLevel(logging.ERROR)

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'final_model.h5')
LABELS_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'labels.json')

def load_labels():
    """
    Load labels from models/labels.json if present.
    Expected format: a JSON array of class names, e.g. ["Apple___healthy", "..."]
    Falls back to a default short list if file missing or invalid.
    """
    try:
        with open(LABELS_PATH, 'r', encoding='utf-8') as f:
            labels = json.load(f)
            if isinstance(labels, list) and labels:
                return labels
    except Exception:
        pass

    # Fallback labels (match Kaggle training notebook)
    return [
        'Pepper__bell___Bacterial_spot',
        'Pepper__bell___healthy',
        'Potato___Early_blight',
        'Potato___Late_blight',
        'Potato___healthy',
        'Tomato_Bacterial_spot',
        'Tomato_Early_blight',
        'Tomato_Late_blight',
        'Tomato_Leaf_Mold',
        'Tomato_Septoria_leaf_spot',
        'Tomato_Spider_mites_Two_spotted_spider_mite',
        'Tomato__Target_Spot',
        'Tomato__Tomato_YellowLeaf__Curl_Virus',
        'Tomato__Tomato_mosaic_virus',
        'Tomato_healthy'
    ]

# Load labels once at import time
CLASS_LABELS = load_labels()

def preprocess_image(image_bytes, target_size=(64, 64), use_mobilenet=False):
    try:
        image = Image.open(io.BytesIO(image_bytes))
        # Ensure classic antialiasing for downscaling
        image = image.resize((int(target_size[0]), int(target_size[1])), Image.LANCZOS)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        img_array = np.array(image).astype(np.float32)

        if use_mobilenet:
            # MobileNetV2-style preprocessing ([-1,1])
            img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
        else:
            # Standard 0-1 scaling used by many small CNNs (including 64x64 models)
            img_array = img_array / 255.0

        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    except Exception as e:
        print(json.dumps({'error': f'Failed to preprocess image: {str(e)}'}), file=sys.stderr)
        sys.exit(1)

def load_model_with_custom_objects():
    try:
        # Load the model without compiling to avoid optimizer deserialization issues
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        return model
    except Exception as e:
        print(json.dumps({'error': f'Failed to load model: {str(e)}'}), file=sys.stderr)
        sys.exit(1)

def process_prediction_result(prediction):
    try:
        # prediction[0] expected shape: (num_classes,)
        probs = np.asarray(prediction[0], dtype=np.float32)

        # If outputs are logits or don't sum to ~1, apply softmax
        s = float(np.sum(probs))
        if not (0.999 <= s <= 1.001):
            probs = tf.nn.softmax(probs).numpy()

        predicted_class = int(np.argmax(probs))
        confidence = float(probs[predicted_class])

        # Use loaded labels (safe-guard index)
        disease_classes = CLASS_LABELS
        disease_name = disease_classes[predicted_class] if predicted_class < len(disease_classes) else 'Unknown'

        return {
            'disease': disease_name,
            'confidence': confidence,
            'class_index': predicted_class,
            'date': datetime.now().isoformat()
        }
    except Exception as e:
        print(json.dumps({'error': f'Failed to process prediction: {str(e)}'}), file=sys.stderr)
        sys.exit(1)

def predict(image_base64):
    try:
        model = load_model_with_custom_objects()

        # Determine model input size (robustly handle different input_shape formats)
        target_h = 64
        target_w = 64
        try:
            inp_shape = model.input_shape  # could be tuple or list
            # If list (multi-input), pick first
            if isinstance(inp_shape, list):
                inp_shape = inp_shape[0]
            # inp_shape is like (None, H, W, C) or (None, C, H, W)
            ints = [s for s in inp_shape if isinstance(s, int) and s > 1]
            if len(ints) >= 2:
                # prefer (H, W)
                target_h, target_w = ints[0], ints[1]
        except Exception:
            # fallback defaults kept
            target_h, target_w = 64, 64

        # Choose MobileNet preprocessing only if model expects 224x224 (common convention)
        use_mobilenet = (target_h == 224 and target_w == 224)

        image_bytes = base64.b64decode(image_base64)
        processed_image = preprocess_image(image_bytes, target_size=(target_h, target_w), use_mobilenet=use_mobilenet)

        with tf.device('/CPU:0'):  # Force CPU usage
            prediction = model.predict(processed_image, verbose=0)

        result = process_prediction_result(prediction)
        print(json.dumps(result))

    except Exception as e:
        print(json.dumps({'error': str(e)}), file=sys.stderr)
        sys.exit(1)

if __name__ == '__main__':
    try:
        image_base64 = sys.stdin.read().strip()
        if not image_base64:
            print(json.dumps({'error': 'No image data received'}), file=sys.stderr)
            sys.exit(1)

        # remove data URI prefix if present: "data:image/png;base64,..."
        if image_base64.startswith('data:'):
            try:
                image_base64 = image_base64.split(',', 1)[1]
            except Exception:
                pass

        predict(image_base64)
    except Exception as e:
        print(json.dumps({'error': str(e)}), file=sys.stderr)
        sys.exit(1) 