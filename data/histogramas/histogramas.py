import numpy as np
import matplotlib.pyplot as plt

muscle = np.loadtxt("muscle_hist.csv")
bone   = np.loadtxt("bone_hist.csv")

plt.figure(figsize=(6,4))
plt.hist(muscle, bins=30, color='gray')
plt.title("Histograma de Intensidades – Músculo")
plt.xlabel("Intensidad (0–255)")
plt.ylabel("Frecuencia")
plt.tight_layout()
plt.savefig("hist_muscle.png", dpi=300)

plt.figure(figsize=(6,4))
plt.hist(bone, bins=30, color='gray')
plt.title("Histograma de Intensidades – Hueso")
plt.xlabel("Intensidad (0–255)")
plt.ylabel("Frecuencia")
plt.tight_layout()
plt.savefig("hist_bone.png", dpi=300)