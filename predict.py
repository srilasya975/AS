import tensorflow as tf
import numpy as np
import cv2
import os
import uuid
from model_loader import get_model, MODELS, preprocess_image

def make_focused_gradcam_heatmap(img_array, model, last_conv_layer_name=None):
    if last_conv_layer_name is None:
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer_name = layer.name
                break

    if last_conv_layer_name is None:
        return None

    try:
        grad_model = tf.keras.models.Model(
            [model.inputs],
            [model.get_layer(last_conv_layer_name).output, model.output]
        )

        with tf.GradientTape() as tape:
            last_conv_layer_output, preds = grad_model(img_array)
            if isinstance(preds, list):
                pred_index = tf.argmax(preds[0][0])
                class_channel = preds[0][:, pred_index]
            else:
                pred_index = tf.argmax(preds[0])
                class_channel = preds[:, pred_index]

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
    except Exception:
        return None

def overlay_gradcam(img, heatmap, alpha=0.4):
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    img_uint8 = np.uint8(255 * img)
    img_rgb = cv2.cvtColor(img_uint8, cv2.COLOR_GRAY2RGB)

    superimposed_img = heatmap * alpha + img_rgb
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)

    return superimposed_img

def run_classifier(model, img_array):
    preds = model.predict(img_array, verbose=0)

    binary_names = ['AS Negative', 'AS Positive']
    stage_names = ['Normal', 'Early', 'Moderate', 'Advanced']

    if isinstance(preds, list) and len(preds) == 2:
        pred_binary, pred_stage = preds
        binary_class = int(np.argmax(pred_binary[0]))
        stage_class = int(np.argmax(pred_stage[0]))
        return {
            'as_status': binary_names[binary_class],
            'stage': stage_names[stage_class],
            'binary_confidence': round(float(np.max(pred_binary[0])) * 100, 2),
            'stage_confidence': round(float(np.max(pred_stage[0])) * 100, 2),
        }
    else:
        pred = preds if not isinstance(preds, list) else preds[0]
        if pred.shape[-1] == 2:
            binary_class = int(np.argmax(pred[0]))
            return {
                'as_status': binary_names[binary_class],
                'stage': 'N/A',
                'binary_confidence': round(float(np.max(pred[0])) * 100, 2),
                'stage_confidence': 0,
            }
        elif pred.shape[-1] == 4:
            stage_class = int(np.argmax(pred[0]))
            return {
                'as_status': 'AS Positive' if stage_class > 0 else 'AS Negative',
                'stage': stage_names[stage_class],
                'binary_confidence': round(float(np.max(pred[0])) * 100, 2),
                'stage_confidence': round(float(np.max(pred[0])) * 100, 2),
            }
        else:
            binary_class = int(np.argmax(pred[0]))
            return {
                'as_status': binary_names[min(binary_class, 1)],
                'stage': 'N/A',
                'binary_confidence': round(float(np.max(pred[0])) * 100, 2),
                'stage_confidence': 0,
            }

def predict_as(image_path, run_id, seg_models=None, clf_models=None, output_dir='static/results'):
    # Create a subfolder for this run
    run_dir = os.path.join(output_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)

    if seg_models is None:
        seg_models = ['attention_unet']
    if clf_models is None:
        clf_models = ['cnn_classifier']

    img_array = preprocess_image(image_path)

    original_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    original_img = cv2.resize(original_img, (256, 256))
    original_img_norm = original_img / 255.0

    segmentation_results = {}
    for seg_key in seg_models:
        try:
            model = get_model(seg_key)
            pred_mask = model.predict(img_array, verbose=0)

            # Save simplified filenames within the run folder
            mask_filename = f'mask_{seg_key}.png'
            mask_path_full = os.path.join(run_dir, mask_filename)
            mask_img = (pred_mask[0].squeeze() * 255).astype(np.uint8)
            cv2.imwrite(mask_path_full, mask_img)

            overlay_img = cv2.cvtColor((original_img_norm * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
            mask_binary = (pred_mask[0].squeeze() > 0.5).astype(np.uint8) * 255
            overlay_img[mask_binary > 0] = [255, 0, 0]
            blended = cv2.addWeighted(
                cv2.cvtColor((original_img_norm * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB),
                0.7, overlay_img, 0.3, 0
            )
            
            overlay_filename = f'overlay_{seg_key}.png'
            overlay_path_full = os.path.join(run_dir, overlay_filename)
            cv2.imwrite(overlay_path_full, blended)

            # Return relative paths for DB/Frontend
            segmentation_results[seg_key] = {
                'name': MODELS[seg_key]['name'],
                'mask': os.path.join('static/results', run_id, mask_filename),
                'overlay': os.path.join('static/results', run_id, overlay_filename),
            }
        except Exception as e:
            segmentation_results[seg_key] = {
                'name': MODELS[seg_key]['name'],
                'error': str(e),
            }

    classifier_results = {}
    for clf_key in clf_models:
        try:
            model = get_model(clf_key)
            result = run_classifier(model, img_array)

            heatmap = make_focused_gradcam_heatmap(img_array, model)
            if heatmap is not None:
                gradcam_img = overlay_gradcam(original_img_norm, heatmap)
                
                gradcam_filename = f'gradcam_{clf_key}.png'
                gradcam_path_full = os.path.join(run_dir, gradcam_filename)
                
                cv2.imwrite(gradcam_path_full, gradcam_img)
                result['gradcam'] = os.path.join('static/results', run_id, gradcam_filename)
            else:
                result['gradcam'] = None

            result['name'] = MODELS[clf_key]['name']
            classifier_results[clf_key] = result
        except Exception as e:
            classifier_results[clf_key] = {
                'name': MODELS[clf_key]['name'],
                'error': str(e),
            }

    primary_clf = clf_models[0]
    primary = classifier_results.get(primary_clf, {})

    return {
        'as_status': primary.get('as_status', 'Unknown'),
        'stage': primary.get('stage', 'Unknown'),
        'binary_confidence': primary.get('binary_confidence', 0),
        'stage_confidence': primary.get('stage_confidence', 0),
        'segmentation_results': segmentation_results,
        'classifier_results': classifier_results,
    }