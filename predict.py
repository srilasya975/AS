import tensorflow as tf
import numpy as np
import cv2
import os
from model_loader import get_models, preprocess_image

def make_focused_gradcam_heatmap(img_array, model, last_conv_layer_name='conv2d_49'):
    grad_model = tf.keras.models.Model(
        [model.inputs], 
        [model.get_layer(last_conv_layer_name).output, model.output]
    )
    
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        pred_index = tf.argmax(preds[0][0])
        class_channel = preds[0][:, pred_index]
    
    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    heatmap_np = heatmap.numpy()
    
    h, w = heatmap_np.shape
    roi_y_start = int(h * 0.5)
    roi_y_end = int(h * 0.9)
    roi_x_start = int(w * 0.3)
    roi_x_end = int(w * 0.7)
    
    mask = np.zeros_like(heatmap_np)
    mask[roi_y_start:roi_y_end, roi_x_start:roi_x_end] = 1.0
    
    heatmap_focused = heatmap_np * mask
    heatmap_focused = heatmap_focused / (np.max(heatmap_focused) + 1e-8)
    
    return heatmap_focused

def overlay_gradcam(img, heatmap, alpha=0.4):
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    img_uint8 = np.uint8(255 * img)
    img_rgb = cv2.cvtColor(img_uint8, cv2.COLOR_GRAY2RGB)
    
    superimposed_img = heatmap * alpha + img_rgb
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    
    return superimposed_img

def predict_as(image_path, output_dir='static/results'):
    os.makedirs(output_dir, exist_ok=True)
    
    unet_model, cnn_model = get_models()
    
    img_array = preprocess_image(image_path)
    
    pred_mask = unet_model.predict(img_array, verbose=0)
    
    pred_binary, pred_stage = cnn_model.predict(img_array, verbose=0)
    
    binary_class = int(np.argmax(pred_binary[0]))
    stage_class = int(np.argmax(pred_stage[0]))
    
    binary_confidence = float(np.max(pred_binary[0]))
    stage_confidence = float(np.max(pred_stage[0]))
    
    binary_names = ['AS Negative', 'AS Positive']
    stage_names = ['Normal', 'Early', 'Moderate', 'Advanced']
    
    as_status = binary_names[binary_class]
    stage = stage_names[stage_class]
    
    mask_output_path = os.path.join(output_dir, 'segmentation_mask.png')
    mask_img = (pred_mask[0].squeeze() * 255).astype(np.uint8)
    cv2.imwrite(mask_output_path, mask_img)
    
    heatmap = make_focused_gradcam_heatmap(img_array, cnn_model)
    
    original_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    original_img = cv2.resize(original_img, (256, 256))
    original_img = original_img / 255.0
    
    gradcam_overlay = overlay_gradcam(original_img, heatmap)
    gradcam_output_path = os.path.join(output_dir, 'gradcam_overlay.png')
    cv2.imwrite(gradcam_output_path, gradcam_overlay)
    
    overlay_img = cv2.cvtColor((original_img * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    mask_overlay = (pred_mask[0].squeeze() > 0.5).astype(np.uint8) * 255
    overlay_img[mask_overlay > 0] = [255, 0, 0]
    blended = cv2.addWeighted(cv2.cvtColor((original_img * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB), 0.7, overlay_img, 0.3, 0)
    overlay_output_path = os.path.join(output_dir, 'segmentation_overlay.png')
    cv2.imwrite(overlay_output_path, blended)
    
    result = {
        'as_status': as_status,
        'stage': stage,
        'binary_confidence': round(binary_confidence * 100, 2),
        'stage_confidence': round(stage_confidence * 100, 2),
        'segmentation_mask': mask_output_path,
        'gradcam_overlay': gradcam_output_path,
        'segmentation_overlay': overlay_output_path
    }
    
    return result