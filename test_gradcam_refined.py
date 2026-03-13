from ultralytics import YOLO
import torch
import cv2
import numpy as np
import os

# Preprocessing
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

def preprocess_for_inference(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None: return None
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    img_clahe = clahe.apply(img)
    img_final = anisotropic_diffusion(img_clahe)
    return cv2.cvtColor(img_final, cv2.COLOR_GRAY2RGB)

model = YOLO("final_pcos_model.pt")

def get_eigen_cam(model, preprocessed_img, layer_names=["model.15"]):
    activations = {}
    handles = []
    
    def get_hook(name):
        def hook(module, input, output):
            activations[name] = output
        return hook
    
    for name, module in model.model.named_modules():
        if name in layer_names:
            handles.append(module.register_forward_hook(get_hook(name)))
            
    # Run interference
    _ = model(preprocessed_img, conf=0.15, verbose=False)
    
    heatmaps = []
    for name in layer_names:
        if name in activations:
            act = activations[name]
            if isinstance(act, (list, tuple)): act = act[0]
            
            # Simple Eigen-CAM like approach: First PC (or just mean)
            # But let's try a better weighted mean based on max channel activation
            feature_map = act.detach().cpu().numpy()[0] # [C, H, W]
            
            # Use max activation across channels for sharpest peaks
            heatmap = np.max(feature_map, axis=0) 
            heatmap = np.maximum(heatmap, 0)
            
            # Resize
            heatmap = cv2.resize(heatmap, (640, 640))
            heatmaps.append(heatmap)
            
    for h in handles: h.remove()
    
    if not heatmaps: return None
    
    # Combined and Normalize
    combined = np.sum(heatmaps, axis=0)
    
    # Sharpness enhancement
    combined = np.power(combined, 2)
    combined /= (np.max(combined) + 1e-8)
    return combined

# Test on a known high-count image from diagnostics
test_img_path = r"dataset\test\images\image10072_jpg.rf.40d133aa50fd43b15cb907a0fa4b78ea.jpg"
if os.path.exists(test_img_path):
    proc = preprocess_for_inference(test_img_path)
    cam = get_eigen_cam(model, proc, layer_names=["model.15", "model.12"])
    if cam is not None:
        # Save for manual verification (I can't see it but I can check stats)
        print(f"Heatmap Max: {np.max(cam)}")
        print(f"Heatmap Mean: {np.mean(cam)}")
        print(f"Heatmap Non-zero ratio: {np.sum(cam > 0.1) / cam.size}")
        
        # Save to disk
        orig = cv2.imread(test_img_path)
        cam_resized = cv2.resize(cam, (orig.shape[1], orig.shape[0]))
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        result = cv2.addWeighted(orig, 0.5, heatmap_colored, 0.5, 0)
        cv2.imwrite("test_gradcam_refined.jpg", result)
        print("Test image saved to test_gradcam_refined.jpg")
else:
    print(f"Test image not found at: {test_img_path}")
    # List one file to be very sure
    if os.path.exists(r"dataset\test\images"):
        print("Found dir, first file:", os.listdir(r"dataset\test\images")[0])
