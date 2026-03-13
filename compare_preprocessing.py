import cv2
import numpy as np

def anisotropic_diffusion(img, niter=50, kappa=50, gamma=0.1, option=1):
    """
    Anisotropic diffusion for edge-preserving denoising.
    """
    img = img.astype('float32')
    for i in range(niter):
        # Calculate gradients
        deltaN = np.roll(img, -1, axis=0) - img
        deltaS = np.roll(img, 1, axis=0) - img
        deltaE = np.roll(img, -1, axis=1) - img
        deltaW = np.roll(img, 1, axis=1) - img

        # Diffusion coefficients
        if option == 1:
            cN = np.exp(-(deltaN/kappa)**2)
            cS = np.exp(-(deltaS/kappa)**2)
            cE = np.exp(-(deltaE/kappa)**2)
            cW = np.exp(-(deltaW/kappa)**2)
        else:
            cN = 1.0 / (1.0 + (deltaN/kappa)**2)
            cS = 1.0 / (1.0 + (deltaS/kappa)**2)
            cE = 1.0 / (1.0 + (deltaE/kappa)**2)
            cW = 1.0 / (1.0 + (deltaW/kappa)**2)

        img = img + gamma * (cN*deltaN + cS*deltaS + cE*deltaE + cW*deltaW)
    return img.astype('uint8')

# Choose a sample image
img_path = r'c:\Users\Arikrishnan\Documents\PCOS\pcos_Dataset\train\images\Image_001_jpg.rf.663de991d34fe6a066ffefded5014224.jpg'
img = cv2.imread(img_path, 0)

if img is None:
    print(f"Error: Could not load image at {img_path}")
    exit()

# 1. CLAHE
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
img_clahe = clahe.apply(img)

# 2. Anisotropic Diffusion on CLAHE result
img_preprocessed = anisotropic_diffusion(img_clahe, niter=20, kappa=20)

# Save results for comparison
cv2.imwrite('raw_sample.jpg', img)
cv2.imwrite('clahe_sample.jpg', img_clahe)
cv2.imwrite('preprocessed_sample.jpg', img_preprocessed)

print("Preprocessing comparison saved: raw_sample.jpg, clahe_sample.jpg, preprocessed_sample.jpg")
