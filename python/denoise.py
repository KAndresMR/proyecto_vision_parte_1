import torch
import cv2
import numpy as np
from model import DnCNN
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

device = torch.device("cpu")

model = DnCNN(channels=1, num_of_layers=17)

model_path = os.path.join(BASE_DIR, "DnCNN-PyTorch/logs/DnCNN-S-15/net.pth")
state_dict = torch.load(model_path, map_location=device)

new_state_dict = {}
for k, v in state_dict.items():
    new_key = k.replace("module.", "")
    new_state_dict[new_key] = v

model.load_state_dict(new_state_dict, strict=True)
model.eval()

img_path = os.path.join(BASE_DIR, "../outputs/step_by_step/Normalizada.png")
img = cv2.imread(img_path, 0)
img = img.astype(np.float32) / 255.0

input_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)

with torch.no_grad():
    output = model(input_tensor)

# Ruido estimado
noise = output.squeeze().cpu().numpy()

# Imagen limpia real
clean = input_tensor.squeeze().cpu().numpy() - noise

# Escalar a 0–255
denoised = np.clip(clean * 255, 0, 255).astype(np.uint8)

cv2.imwrite("../outputs/final/denoised.png", denoised)
print("Imagen denoised generada correctamente")

# Rutas correctas
orig_path = os.path.join(BASE_DIR, "../outputs/step_by_step/Normalizada.png")
den_path  = os.path.join(BASE_DIR, "../outputs/final/denoised.png")

# Cargar imágenes
orig_img = cv2.imread(orig_path, 0)
den_img  = cv2.imread(den_path, 0)

# Calcular métricas
psnr = peak_signal_noise_ratio(orig_img, den_img)
ssim = structural_similarity(orig_img, den_img, data_range=255)

print("PSNR:", psnr)
print("SSIM:", ssim)