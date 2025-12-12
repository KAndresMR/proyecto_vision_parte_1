import torch
import cv2
import numpy as np
from model import DnCNN
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import os
import sys

input_path = sys.argv[1] 

# Directorio raíz del proyecto
PROJECT_ROOT = "/Users/andresmorocho/Downloads/Vision_por_Computador/PROYECTO"

# Directorio del script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

device = torch.device("cpu")

model = DnCNN(channels=1, num_of_layers=17)

# Ruta absoluta del modelo
model_path = os.path.join(BASE_DIR, "DnCNN-PyTorch/logs/DnCNN-S-15/net.pth")
state_dict = torch.load(model_path, map_location=device)

# Reparar claves "module."
new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

model.load_state_dict(new_state_dict, strict=True)
model.eval()

# === CARGAR IMAGEN ===
img = cv2.imread(input_path, 0)

if img is None:
    print("[ERROR] No se pudo cargar la imagen:", input_path)
    exit(1)

img = img.astype(np.float32) / 255.0
input_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)

# === DENOISE ===
with torch.no_grad():
    output = model(input_tensor)

noise = output.squeeze().cpu().numpy()
clean = input_tensor.squeeze().cpu().numpy() - noise

denoised = np.clip(clean * 255, 0, 255).astype(np.uint8)

# === GUARDAR SALIDA ===
output_path = os.path.join(PROJECT_ROOT, "outputs/final/denoised.png")
cv2.imwrite(output_path, denoised)
print("Imagen denoised generada correctamente:", output_path)

# === MÉTRICAS ===
orig_img = cv2.imread(input_path, 0)
den_img = cv2.imread(output_path, 0)

psnr = peak_signal_noise_ratio(orig_img, den_img)
ssim = structural_similarity(orig_img, den_img, data_range=255)

print("PSNR:", psnr)
print("SSIM:", ssim)