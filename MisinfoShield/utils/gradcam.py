import numpy as np
import tensorflow as tf
import cv2
from PIL import Image

LAST_CONV_LAYER = "top_activation"

def generate_gradcam(model, img_array, layer_name=LAST_CONV_LAYER):
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.math.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    return heatmap.numpy()

def overlay_heatmap(heatmap, original_img, alpha=0.4):
    h, w = original_img.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    superimposed = cv2.addWeighted(original_img, 1 - alpha, colored, alpha, 0)
    return superimposed

def preprocess_image(image_input, target_size=(224, 224)):
    if isinstance(image_input, str):
        img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    else:
        img = Image.fromarray(image_input).convert("RGB")
    img_resized = img.resize(target_size)
    original_rgb = np.array(img_resized)
    img_array = np.expand_dims(original_rgb, axis=0).astype(np.float32)
    return img_array, original_rgb

def run_gradcam_pipeline(model, image_input, layer_name=LAST_CONV_LAYER, alpha=0.4):
    img_array, original_rgb = preprocess_image(image_input)
    raw_score = float(model.predict(img_array, verbose=0)[0][0])
    # Fake=0, Real=1 — score < 0.5 means FAKE
    verdict = "FAKE" if raw_score < 0.5 else "REAL"
    confidence = (1 - raw_score) if verdict == "FAKE" else raw_score
    heatmap = generate_gradcam(model, img_array, layer_name=layer_name)
    overlay = overlay_heatmap(heatmap, original_rgb, alpha=alpha)
    overlay_pil = Image.fromarray(overlay)
    return verdict, confidence, overlay_pil, raw_score
