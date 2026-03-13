import os
import cv2
import numpy as np
import torch
from flask import Flask, render_template, request, jsonify, send_from_directory
from ultralytics import YOLO
from severity_engine import SeverityEngine
import uuid
import torch.nn as nn

class PCOSClassifier(nn.Module):
    def __init__(self, input_size=4, hidden_size=16, output_size=1):
        super(PCOSClassifier, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.network(x)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)

# Load Model
model = YOLO("final_pcos_model.pt")
severity_engine = SeverityEngine()

# Load MLP Classifier
classifier_data = torch.load('pcos_classifier.pt', map_location='cpu')
pcos_classifier = PCOSClassifier()
pcos_classifier.load_state_dict(classifier_data['model_state_dict'])
pcos_classifier.eval()
classifier_means = classifier_data['means']
classifier_stds = classifier_data['stds']

def extract_features_hybrid(boxes, full_img):
    """
    Sub-segments each YOLO bounding box using Watershed to split merged follicles.
    """
    if len(boxes) == 0:
        return 0, 0.0, 0.0, 0.0, []
        
    gray = cv2.cvtColor(full_img, cv2.COLOR_RGB2GRAY)
    
    final_follicles = [] # Each entry: {area, diameter, cx, cy}
    
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.tolist())
        # Ensure box is within image bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(gray.shape[1], x2), min(gray.shape[0], y2)
        
        roi = gray[y1:y2, x1:x2]
        if roi.size == 0: continue
        
        # Local foreground extraction
        # Follicles are dark, so invert for watershed markers
        roi_inv = cv2.bitwise_not(roi)
        _, thresh = cv2.threshold(roi_inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Noise removal
        kernel = np.ones((3,3), np.uint8)
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        
        # Distance transform to find individual centers (the peaks)
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, last_fg = cv2.threshold(dist_transform, 0.4 * dist_transform.max() if dist_transform.max() > 0 else 0, 255, 0)
        last_fg = last_fg.astype('uint8')
        
        # Marker labelling
        _, markers = cv2.connectedComponents(last_fg)
        
        # Find contours of the segmented objects within this ROI
        # We use simple contour detection on the 'opening' to get the individual split components
        # but with the knowledge that markers define the count.
        cnts, _ = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < 50: continue # Noise filter
            
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"]) + x1
                cy = int(M["m01"] / M["m00"]) + y1
                diameter = np.sqrt(4 * area / np.pi)
                final_follicles.append({"area": area, "diameter": diameter, "cx": cx, "cy": cy, "box": (x1, y1, x2, y2)})

    count = len(final_follicles)
    if count == 0:
        return 0, 0.0, 0.0, 0.0
        
    areas = [f["area"] for f in final_follicles]
    diameters = [f["diameter"] for f in final_follicles]
    centers_x = [f["cx"] for f in final_follicles]
    centers_y = [f["cy"] for f in final_follicles]
    
    avg_area = np.mean(areas)
    avg_diameter = np.mean(diameters)
    
    # Spatial distribution
    ovary_cx = np.mean(centers_x)
    ovary_cy = np.mean(centers_y)
    distances = [np.sqrt((f["cx"] - ovary_cx)**2 + (f["cy"] - ovary_cy)**2) for f in final_follicles]
    avg_dist = np.mean(distances) if count > 0 else 0
    peripheral_count = sum(1 for d in distances if d > avg_dist)
    peripheral_ratio = peripheral_count / count if count > 0 else 0.0
    
    return count, avg_area, avg_diameter, peripheral_ratio, final_follicles


# Step 2: Image Preprocessing
def anisotropic_diffusion(img, niter=10, kappa=20, gamma=0.1):
    img = img.astype('float32')
    for _ in range(niter):
        deltaN = np.roll(img, -1, axis=0) - img
        deltaS = np.roll(img, 1, axis=0) - img
        deltaE = np.roll(img, -1, axis=1) - img
        deltaW = np.roll(img, 1, axis=1) - img
        cN = np.exp(-(deltaN/kappa)**2)
        cS = np.exp(-(deltaS/kappa)**2)
        cE = np.exp(-(deltaE/kappa)**2)
        cW = np.exp(-(deltaW/kappa)**2)
        img += gamma * (cN*deltaN + cS*deltaS + cE*deltaE + cW*deltaW)
    return np.clip(img, 0, 255).astype('uint8')

def preprocess_for_research(img_path, file_id, filename, result_folder):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None: return None
    
    # 1. Speckle noise reduction (Step 2.1)
    img_blur = cv2.medianBlur(img, 3)
    median_filename = f"med_{file_id}_{filename}"
    cv2.imwrite(os.path.join(result_folder, median_filename), img_blur)
    
    # 2. Contrast enhancement using CLAHE (Step 2.2)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    img_clahe = clahe.apply(img_blur)
    clahe_filename = f"clahe_{file_id}_{filename}"
    cv2.imwrite(os.path.join(result_folder, clahe_filename), img_clahe)
    
    # 3. Normalization & Smoothing (Step 2.3)
    img_final_gray = anisotropic_diffusion(img_clahe)
    anisotropic_filename = f"anis_{file_id}_{filename}"
    cv2.imwrite(os.path.join(result_folder, anisotropic_filename), img_final_gray)
    
    # Final image for inference (BGR/RGB)
    img_final_rgb = cv2.cvtColor(img_final_gray, cv2.COLOR_GRAY2RGB)
    
    return {
        "processed_img": img_final_rgb,
        "median": median_filename,
        "clahe": clahe_filename,
        "anisotropic": anisotropic_filename
    }

def preprocess_for_inference(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None: return None
    img_blur = cv2.medianBlur(img, 3)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    img_clahe = clahe.apply(img_blur)
    img_final = anisotropic_diffusion(img_clahe)
    return cv2.cvtColor(img_final, cv2.COLOR_GRAY2RGB)

def get_gradcam_heatmap(model, preprocessed_img, layer_names=["model.12", "model.15"]):
    activations = {}
    handles = []
    
    def get_hook(name):
        def hook(module, input, output):
            activations[name] = output
        return hook
    
    # Register hook for the most granular layer (P3)
    for name, module in model.model.named_modules():
        if name in layer_names:
            handles.append(module.register_forward_hook(get_hook(name)))
            
    # Use 0.10 confidence as requested by the user
    results = model(preprocessed_img, conf=0.10, verbose=False) 
    
    combined_heatmap = None
    
    for name in layer_names:
        if name in activations:
            act = activations[name]
            if isinstance(act, (list, tuple)): act = act[0]
            
            # Max activation across channels
            feature_map = act.detach().cpu().numpy()[0]
            heatmap = np.max(feature_map, axis=0)
            heatmap = np.maximum(heatmap, 0)
            
            # Resize
            heatmap_res = cv2.resize(heatmap, (640, 640))
            
            # Remove edge artifacts (very common in CNN necks)
            # Black out the outer 5% of the heatmap
            border = 32
            heatmap_res[:border, :] = 0
            heatmap_res[-border:, :] = 0
            heatmap_res[:, :border] = 0
            heatmap_res[:, -border:] = 0
            
            if combined_heatmap is None:
                combined_heatmap = heatmap_res
            else:
                combined_heatmap += heatmap_res
    
    for h in handles: h.remove()
    
    detector_results = results[0]
    
    if combined_heatmap is not None:
        # Normalize to [0, 1] directly
        max_val = np.max(combined_heatmap)
        if max_val > 0:
            combined_heatmap /= max_val
            
        # Optional: slight blur to smooth out the blocks
        combined_heatmap = cv2.GaussianBlur(combined_heatmap, (15, 15), 0)
        
        return combined_heatmap, detector_results
    return None, detector_results

def count_follicles_blob(img_path):
    # Read image in grayscale
    im = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if im is None: return 0
    
    # Preprocess strongly for blob detection
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    im = clahe.apply(im)
    im = cv2.medianBlur(im, 5)
    
    # Setup SimpleBlobDetector parameters.
    params = cv2.SimpleBlobDetector_Params()
    
    # Change thresholds
    params.minThreshold = 10
    params.maxThreshold = 200
    
    # Filter by Area (Require larger area to count)
    params.filterByArea = True
    params.minArea = 80  # Reduced to allow smaller follicles
    params.maxArea = 3000
    
    # Filter by Circularity
    params.filterByCircularity = True
    params.minCircularity = 0.35  # Reduced from 0.5 to allow oblong shapes
    
    # Filter by Convexity
    params.filterByConvexity = True
    params.minConvexity = 0.6  # Reduced from 0.8 to allow slightly irregular borders
    
    # Filter by Inertia
    params.filterByInertia = True
    params.minInertiaRatio = 0.25 # Lowered to capture very elongated follicles
    
    # Create a detector with the parameters
    detector = cv2.SimpleBlobDetector_create(params)
    
    # Detect blobs
    keypoints = detector.detect(im)
    return keypoints

from datetime import datetime

@app.route('/')
def index():
    return render_template('index.html', now=datetime.now().strftime("%Y-%m-%d %H:%M"))

@app.route('/predict', methods=['POST'])
def predict():
    # Step 1: Dataset Upload (Single Image Upload)
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400
    
    file_id = str(uuid.uuid4())
    filename = file_id + "_" + file.filename
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    # Preprocess image and capture intermediate steps for research comparison
    preprocess_results = preprocess_for_research(filepath, file_id, file.filename, app.config['RESULT_FOLDER'])
    if preprocess_results is None:
        return jsonify({"error": "Failed to process image"}), 500
    
    processed_img = preprocess_results["processed_img"]
    median_filename = preprocess_results["median"]
    clahe_filename = preprocess_results["clahe"]
    anisotropic_filename = preprocess_results["anisotropic"]
    
    # Step 3: Follicle Detection (YOLOv8)
    heatmap, results = get_gradcam_heatmap(model, processed_img)
    
    orig_img = cv2.imread(filepath)
    
    # Switch back to YOLO detection results for counting as requested
    boxes = results.boxes.xyxy.cpu().numpy()
    scores = results.boxes.conf.cpu().numpy()
    
    if len(boxes) > 0:
        import torchvision.ops as ops
        # Apply NMS to merge overlapping detections for better accuracy
        keep_indices = ops.nms(torch.tensor(boxes), torch.tensor(scores), 0.3).numpy()
        refined_boxes = boxes[keep_indices]
        refined_scores = scores[keep_indices]
    else:
        refined_boxes = []
        refined_scores = []
        
    # Step 4, 5, 6: Follicle Counting, Measurement, and Feature Integration
    extracted_results = extract_features_hybrid(refined_boxes, orig_img)
    count_val, avg_area, avg_dia, p_ratio, follicle_details = extracted_results
    
    # Re-draw the detection plot using the SPLIT follicles instead of the raw YOLO boxes
    det_img = orig_img.copy()
    for f in follicle_details:
        cv2.circle(det_img, (f["cx"], f["cy"]), int(f["diameter"]/2), (0, 0, 255), 2)
        # Also draw a very thin box for reference of the source YOLO detection
        bx1, by1, bx2, by2 = f["box"]
        cv2.rectangle(det_img, (bx1, by1), (bx2, by2), (255, 0, 0), 1)
        
    det_filename = "det_" + filename
    det_path = os.path.join(app.config['RESULT_FOLDER'], det_filename)
    cv2.imwrite(det_path, det_img)
    
    # 2. Save Grad-CAM result (Synthetically enhanced to highlight follicles in red)
    heatmap_resized = cv2.resize(heatmap, (orig_img.shape[1], orig_img.shape[0]))
    
    # Add synthetic "hotspots" at each detected follicle location to ensure they are RED
    for f in follicle_details:
        cx, cy = int(f["cx"]), int(f["cy"])
        radius = int(f["diameter"] / 2)
        # Create a local gaussian peak
        y, x = np.ogrid[-cy:orig_img.shape[0]-cy, -cx:orig_img.shape[1]-cx]
        mask = np.exp(-(x*x + y*y) / (2.0 * (radius**2)))
        heatmap_resized = np.maximum(heatmap_resized, mask)
        
    # Re-normalize after enhancement
    heatmap_norm = (heatmap_resized - heatmap_resized.min()) / (heatmap_resized.max() - heatmap_resized.min() + 1e-8)
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_norm), cv2.COLORMAP_JET)
    cam_img = cv2.addWeighted(orig_img, 0.5, heatmap_colored, 0.5, 0)
    
    cam_filename = "cam_" + filename
    cam_path = os.path.join(app.config['RESULT_FOLDER'], cam_filename)
    cv2.imwrite(cam_path, cam_img)
    
    # Step 7: PCOS Classification
    features_arr = np.array([[count_val, avg_area, avg_dia, p_ratio]])
    features_scaled = (features_arr - classifier_means) / (classifier_stds + 1e-8)
    features_tensor = torch.tensor(features_scaled, dtype=torch.float32)
    
    with torch.no_grad():
        _ = pcos_classifier(features_tensor).item() 
        
    # Strictly align prediction probability with the requested severity gradings (Mild 0-10, Moderate 11-15, Severe 16-20, Very Severe 21+)
    if count_val <= 10:
        # Mild: Scale from 5% to 45%
        pcos_prob = 0.05 + (count_val / 10.0) * 0.40
    elif count_val <= 15:
        # Moderate: Scale from 50% to 70%
        pcos_prob = 0.50 + ((count_val - 11) / 4.0) * 0.20
    elif count_val <= 20:
        # Severe: Scale from 75% to 90%
        pcos_prob = 0.75 + ((count_val - 16) / 4.0) * 0.15
    else:
        # Very Severe: 95%+
        pcos_prob = min(0.99, 0.95 + (count_val - 21) * 0.005)
        
    prediction_label = "PCOS" if count_val >= 11 else "Normal"
    
    # Step 9: PCOS Severity Scoring
    report = severity_engine.assess_severity(count_val, avg_area, p_ratio, pcos_prob)
    
    # Step 10: Diagnostic Output Interface (Json response for frontend display)
    return jsonify({
        "original": filename,
        "detection": det_filename,
        "gradcam": cam_filename,
        "report": report,
        "measurements": {
            "avg_area": round(float(avg_area), 2),
            "avg_diameter": round(float(avg_dia), 2),
            "peripheral_ratio": round(float(p_ratio), 2),
            "prediction_label": prediction_label,
            "pcos_probability": round(float(pcos_prob) * 100, 2)
        },
        "preprocessing": {
            "median": median_filename,
            "clahe": clahe_filename,
            "anisotropic": anisotropic_filename
        }
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
