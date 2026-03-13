import os
import cv2
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm
import shutil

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
dataset_base = "dataset"
output_dir = "count_diagnostics_folder"
os.makedirs(output_dir, exist_ok=True)

found_counts = {} # Store one example filename per count

splits = ["test", "valid", "train"]

print("Collecting images for unique counts...")

for split in splits:
    img_dir = os.path.join(dataset_base, split, "images")
    if not os.path.exists(img_dir): continue
    
    images = os.listdir(img_dir)[:400] # Scanning a representative sample
    print(f"Scanning {split}...")
    
    for img_name in tqdm(images):
        path = os.path.join(img_dir, img_name)
        processed = preprocess_for_inference(path)
        if processed is None: continue
        
        results = model(processed, conf=0.10, verbose=False)
        count = len(results[0].boxes)
        
        # If we haven't found an example for this count yet, save it
        if count not in found_counts:
            # Save the "fresh" preprocessed image (no boxes)
            new_filename = f"Count_{count}_{img_name}"
            save_path = os.path.join(output_dir, new_filename)
            
            # Save the processed image which is what the model actually sees
            cv2.imwrite(save_path, processed)
            
            found_counts[count] = img_name
            print(f" New unique count found: {count} (Saved: {new_filename})")

print(f"\nCompleted! Unique counts found: {sorted(list(found_counts.keys()))}")
print(f"Gallery available in: {output_dir}")
