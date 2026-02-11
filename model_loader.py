import tensorflow as tf
import numpy as np
import cv2
import os

MODEL_DIR = 'models'
UNET_MODEL_PATH = os.path.join(MODEL_DIR, 'attention_unet_model.keras')
CNN_MODEL_PATH = os.path.join(MODEL_DIR, 'cnn_classifier_model.keras')

unet_model = None
cnn_model = None

def load_models():
    global unet_model, cnn_model
    
    if unet_model is None:
        unet_model = tf.keras.models.load_model(UNET_MODEL_PATH)
    
    if cnn_model is None:
        cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
    
    return unet_model, cnn_model

def preprocess_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    img = cv2.resize(img, (256, 256))
    
    img = img / 255.0
    
    img = np.expand_dims(img, axis=-1)
    img = np.expand_dims(img, axis=0)
    
    return img

def get_models():
    return load_models()