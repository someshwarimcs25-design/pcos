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
dataset_base = "dataset"
output_dir = "count_diagnostics_folder"
os.makedirs(output_dir, exist_ok=True)

# List of images provided by the user
high_count_targets = [
    ("test", "image10072_jpg.rf.40d133aa50fd43b15cb907a0fa4b78ea.jpg"),
    ("test", "Image_Rotate_047_jpg.rf.783eee0e1a302a80248a9ca598a40d53.jpg"),
    ("test", "Image_Rotate_067_jpg.rf.dc748690351bb7161dee3b9d996c588e.jpg"),
    ("test", "Image_Rotate_068_jpg.rf.6b7ac6100dede2af231d815697ce88c8.jpg"),
    ("test", "Image_Rotate_118_jpg.rf.d853800f1d13a4efc1175a4bedc580b1.jpg"),
    ("test", "Image_Rotate_156_jpg.rf.1cf8c70f7f4d20ad611fc857884cfd4c.jpg"),
    ("test", "Image_Rotate_275_jpg.rf.19e84316260b86d0bd3757a8a1aa0066.jpg"),
    ("test", "Image_Rotate_315_jpg.rf.d874fbf65b753ae03bb631c8fcd23066.jpg"),
    ("test", "Image_Rotate_329_jpg.rf.7ae73db9bf953237af3aba27215f428a.jpg"),
    ("test", "Image_Rotate_333_jpg.rf.f56f31015352c315e03895c55d502b29.jpg"),
    ("test", "Image_Rotate_348_jpg.rf.a3bde5d25bedf696cab00eda8fdac0df.jpg"),
    ("test", "Image_Rotate_349_jpg.rf.ff61f1f6513b061f55abc802116b9df3.jpg"),
    ("test", "Image_Rotate_397_jpg.rf.e576be5d075efadee142e04c7c70ebd1.jpg"),
    ("test", "Image_Rotate_Rotate_Right_014_jpg.rf.80416ea11e32a36fec96439a785d3ae0.jpg"),
    ("test", "Image_Rotate_Rotate_Right_125_jpg.rf.ef56e9ad6a9df048d55831bd91091ceb.jpg"),
    ("test", "Image_Rotate_Rotate_Right_138_jpg.rf.f9d148c3b7ff8712183d4e55f74256c8.jpg"),
    ("test", "Image_Rotate_Rotate_Right_150_jpg.rf.fe3ce94a98afb3ef84fb8593c961872c.jpg"),
    ("test", "Image_Rotate_Rotate_Right_167_jpg.rf.d2997e684968c105aca5f21765fd8524.jpg"),
    ("test", "Image_Rotate_Rotate_Right_168_jpg.rf.dc889acd9e7e86ac2276e1c1e19d73e6.jpg"),
    ("test", "Image_Rotate_Rotate_Right_179_jpg.rf.fa83c05339e1b6bbc2a1f718439d3c20.jpg"),
    ("test", "Image_Rotate_Rotate_Right_193_jpg.rf.ee5d84609f034d7108f9926ae6bf9dbd.jpg"),
    ("test", "Image_Rotate_Rotate_Right_203_jpg.rf.4a91da837e3394ccc034ce60a8367fa4.jpg"),
    ("test", "Image_Rotate_Rotate_Right_225_jpg.rf.cdf2a408751b0ca47d5762bf65aba8db.jpg"),
    ("test", "Image_Rotate_Rotate_Right_242_jpg.rf.6b32565a1b1a1b457261afe34d27c8d0.jpg"),
    ("test", "Image_Rotate_Rotate_Right_301_jpg.rf.8c7778cda95434670a6918f3bd52e18c.jpg"),
    ("test", "Image_Rotate_Rotate_Right_337_jpg.rf.0e0e509190971e1d7e1d887c94092683.jpg"),
    ("valid", "Image_Rotate_003_jpg.rf.8463559c2c5d7866a3d52b85351ade47.jpg"),
    ("valid", "Image_Rotate_014_jpg.rf.616f04b653a0e171067458eb271af095.jpg"),
    ("valid", "Image_Rotate_020_jpg.rf.8d80d05aa34c5683df6da7e0c5b5f833.jpg"),
    ("valid", "Image_Rotate_025_jpg.rf.f2bb70f5213b84e6d55a310534a352cd.jpg"),
    ("valid", "Image_Rotate_043_jpg.rf.64482c65a742e308d2fcd1e4645a1c52.jpg"),
    ("valid", "Image_Rotate_054_jpg.rf.c2d57fb4f832b075e1b5431625b45b1d.jpg"),
    ("valid", "Image_Rotate_063_jpg.rf.2e134cae1c2e3f610dd28e5984583f62.jpg"),
    ("valid", "Image_Rotate_075_jpg.rf.241d1e5cc701ac40d7d61c9c4249d5fa.jpg"),
    ("valid", "Image_Rotate_088_jpg.rf.f4e14754c1d1ba3bc0a345fa20467106.jpg"),
    ("valid", "Image_Rotate_127_jpg.rf.cd63008b6a9c091609a688bff8e6fd01.jpg"),
    ("valid", "Image_Rotate_133_jpg.rf.0a9e589c89a9bf20cc1887c3f923a3b2.jpg"),
    ("valid", "Image_Rotate_203_jpg.rf.840b7ba7a793adfd4fc43a5e66a4d916.jpg"),
    ("valid", "Image_Rotate_220_jpg.rf.9cb6a7f309a2529676a568c159eec84f.jpg"),
    ("valid", "Image_Rotate_232_jpg.rf.b5d51bb04ab553bcb6166b476beb9e97.jpg"),
    ("valid", "Image_Rotate_244_jpg.rf.02e6d071e891e8e644f23ff853f2d0da.jpg"),
    ("valid", "Image_Rotate_251_jpg.rf.34221931125c21d187f48ece548a5a53.jpg"),
    ("valid", "Image_Rotate_334_jpg.rf.d7bc499b606f929d71d3a6a3503bfb9e.jpg"),
    ("valid", "Image_Rotate_338_jpg.rf.b939eacef2415831f7405cbc60e2b8e3.jpg"),
    ("valid", "Image_Rotate_Rotate_Right_007_jpg.rf.8b04920ed32e115d3617df4229334c8c.jpg"),
    ("valid", "Image_Rotate_Rotate_Right_018_jpg.rf.c329dec4af909208a7160d4d0328ed9e.jpg"),
    ("valid", "Image_Rotate_Rotate_Right_026_jpg.rf.c41161f63c988deb5d42e0f84898f290.jpg"),
    ("valid", "Image_Rotate_Rotate_Right_049_jpg.rf.e358598b8b5b0085c3cbde6539bf0ac6.jpg"),
    ("valid", "Image_Rotate_Rotate_Right_072_jpg.rf.81ce2222732762da5d095b311201e201.jpg"),
    ("valid", "Image_Rotate_Rotate_Right_083_jpg.rf.2c0421842428b1592a35c96a328afd6a.jpg"),
    ("valid", "Image_Rotate_Rotate_Right_126_jpg.rf.db62cf7776dda953ebc0d20a18f00568.jpg"),
    ("valid", "Image_Rotate_Rotate_Right_146_jpg.rf.1c1b8ee913c0bb8b67dcede558edbdf6.jpg"),
    ("valid", "Image_Rotate_Rotate_Right_164_jpg.rf.28fb8991e8dac86c490ddcfa17ba9c51.jpg"),
    ("valid", "Image_Rotate_Rotate_Right_183_jpg.rf.c1565f337fb9b9cf34cadc650d268640.jpg"),
    ("valid", "Image_Rotate_Rotate_Right_184_jpg.rf.3248b161a9a5cc1cfafdfcb97bb20169.jpg"),
    ("valid", "Image_Rotate_Rotate_Right_187_jpg.rf.fbd9a0dd84f1b4d93acc6bdb24dd2ab8.jpg"),
    ("valid", "Image_Rotate_Rotate_Right_198_jpg.rf.f98eabd9085a9c76ffdd13a62628f9b3.jpg"),
    ("valid", "Image_Rotate_Rotate_Right_226_jpg.rf.4977ee627cd53bfe1843c8d01057753a.jpg"),
    ("valid", "Image_Rotate_Rotate_Right_252_jpg.rf.97e06d8939cf9b5ab88a19fe1db1780c.jpg"),
    ("valid", "Image_Rotate_Rotate_Right_346_jpg.rf.476c8f5e102ce36a8b98d28a42adf98b.jpg"),
    ("train", "image10160_jpg.rf.088a8f0b8b2f8fe5da1b3413ec3744f6.jpg")
]

print(f"Processing {len(high_count_targets)} specific high-count images...")

for split, img_name in tqdm(high_count_targets):
    path = os.path.join(dataset_base, split, "images", img_name)
    if not os.path.exists(path):
        print(f"Warning: {img_name} not found in {split}")
        continue
        
    processed = preprocess_for_inference(path)
    if processed is None: continue
    
    # Run model to get count
    results = model(processed, conf=0.10, verbose=False)
    count = len(results[0].boxes)
    
    # Save "fresh" preprocessed image with count in filename
    new_filename = f"Count_{count}_{img_name}"
    save_path = os.path.join(output_dir, new_filename)
    cv2.imwrite(save_path, processed)

print(f"\nCompleted! High-count gallery updated in: {output_dir}")
