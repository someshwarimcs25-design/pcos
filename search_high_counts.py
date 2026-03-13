import os
import cv2
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm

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
output_file = "count_diagnostics.txt"
dataset_base = "dataset"
splits = ["test", "valid", "train"] # Test/Valid first for diversity

print("Starting Targeted Search (500 images per split)...")

with open(output_file, "a") as f:
    f.write("\n\n--- Extensive Diagnostic Scan (Limit 500/split) ---\n")
    
    for split in splits:
        img_dir = os.path.join(dataset_base, split, "images")
        if not os.path.exists(img_dir): continue
        
        images = os.listdir(img_dir)[:500]
        print(f"Scanning {split}...")
        
        for img_name in tqdm(images):
            path = os.path.join(img_dir, img_name)
            processed = preprocess_for_inference(path)
            if processed is None: continue
            
            results = model(processed, conf=0.10, verbose=False)
            count = len(results[0].boxes)
            
            if count >= 11:
                f.write(f"FOUND HIGH: Split: {split:<8} | Image: {img_name:<50} | Count: {count}\n")
                f.flush()

print("Search complete.")
