import tensorflow as tf
import numpy as np
import cv2
import os

MODEL_DIR = 'models'

MODELS = {
    'attention_unet': {
        'name': 'Attention U-Net',
        'path': os.path.join(MODEL_DIR, 'attention_unet_model.keras'),
        'type': 'segmentation',
    },
    'unet_best': {
        'name': 'U-Net Best',
        'path': os.path.join(MODEL_DIR, 'unet_best_model.keras'),
        'type': 'segmentation',
    },
    'cnn_classifier': {
        'name': 'CNN Classifier',
        'path': os.path.join(MODEL_DIR, 'cnn_classifier_model.keras'),
        'type': 'classifier',
    },
    'classifier_best': {
        'name': 'Best Classifier',
        'path': os.path.join(MODEL_DIR, 'classifier_best_model.keras'),
        'type': 'classifier',
    },
    'hybrid_cnn_transformer': {
        'name': 'Hybrid CNN-Transformer',
        'path': os.path.join(MODEL_DIR, 'hybrid_cnn_transformer_model.keras'),
        'type': 'classifier',
    },
}

_loaded_models = {}

def get_model(key):
    if key not in MODELS:
        raise ValueError(f"Unknown model key: {key}")
    if key not in _loaded_models:
        _loaded_models[key] = tf.keras.models.load_model(MODELS[key]['path'])
    return _loaded_models[key]

def get_segmentation_models():
    return {k: v for k, v in MODELS.items() if v['type'] == 'segmentation'}

def get_classifier_models():
    return {k: v for k, v in MODELS.items() if v['type'] == 'classifier'}

def preprocess_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (256, 256))
    img = img / 255.0
    img = np.expand_dims(img, axis=-1)
    img = np.expand_dims(img, axis=0)
    return img