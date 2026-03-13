import os
import cv2
import numpy as np
import random
import shutil
from tqdm import tqdm

def anisotropic_diffusion(img, niter=10, kappa=20, gamma=0.1):
    """
    Anisotropic diffusion for edge-preserving denoising.
    Optimized version for medical images.
    """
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

def preprocess_image(img_path, output_path):
    # Load in grayscale
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return False
    
    # 1. CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    img_clahe = clahe.apply(img)
    
    # 2. Anisotropic Diffusion
    img_final = anisotropic_diffusion(img_clahe)
    
    # Save processed image
    cv2.imwrite(output_path, img_final)
    return True

def main():
    base_dir = r"c:\Users\Arikrishnan\Documents\PCOS"
    input_images_dir = os.path.join(base_dir, "pcos_Dataset", "train", "images")
    input_labels_dir = os.path.join(base_dir, "pcos_Dataset", "train", "labels")
    
    output_base = os.path.join(base_dir, "dataset")
    splits = ['train', 'valid', 'test']
    
    # Create directories
    for split in splits:
        os.makedirs(os.path.join(output_base, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(output_base, split, "labels"), exist_ok=True)
    
    # Get all image files
    all_images = [f for f in os.listdir(input_images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    random.seed(42)
    random.shuffle(all_images)
    
    # Define splits (80/10/10)
    train_count = int(0.8 * len(all_images))
    valid_count = int(0.1 * len(all_images))
    
    train_imgs = all_images[:train_count]
    valid_imgs = all_images[train_count:train_count+valid_count]
    test_imgs = all_images[train_count+valid_count:]
    
    split_map = {
        'train': train_imgs,
        'valid': valid_imgs,
        'test': test_imgs
    }
    
    print(f"Total images found: {len(all_images)}")
    print(f"Splits: Train={len(train_imgs)}, Valid={len(valid_imgs)}, Test={len(test_imgs)}")
    
    for split, images in split_map.items():
        print(f"Processing {split} set...")
        for img_name in tqdm(images):
            # Preprocess and save image
            src_img_path = os.path.join(input_images_dir, img_name)
            dst_img_path = os.path.join(output_base, split, "images", img_name)
            
            if not preprocess_image(src_img_path, dst_img_path):
                print(f"Warning: Failed to process {img_name}")
                continue
            
            # Copy corresponding label
            label_name = os.path.splitext(img_name)[0] + ".txt"
            src_label_path = os.path.join(input_labels_dir, label_name)
            dst_label_path = os.path.join(output_base, split, "labels", label_name)
            
            if os.path.exists(src_label_path):
                shutil.copy(src_label_path, dst_label_path)
            else:
                # Create empty label file if none exists (negative samples)
                open(dst_label_path, 'a').close()

    print("Data preprocessing and splitting complete!")
    print(f"New dataset available at: {output_base}")

if __name__ == "__main__":
    main()
