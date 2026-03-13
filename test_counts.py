from ultralytics import YOLO
import os
import cv2
import numpy as np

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
test_images_dir = r"dataset\test\images"
images = sorted(os.listdir(test_images_dir))[:20]

with open("count_diagnostics.txt", "w") as f:
    f.write("--- Follicle Count Diagnostics ---\n")
    for img_name in images:
        path = os.path.join(test_images_dir, img_name)
        processed = preprocess_for_inference(path)
        if processed is None: continue
        results = model(processed, conf=0.1, verbose=False) # Even lower conf for test
        count = len(results[0].boxes)
        f.write(f"Image: {img_name} | Count: {count}\n")
print("Diagnostics written to count_diagnostics.txt")
