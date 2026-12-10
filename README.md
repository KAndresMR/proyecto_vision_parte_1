# VisionCT: Procesamiento de Imágenes Médicas CT

Proyecto de Visión por Computador (UPS) para carga y procesamiento de cortes tomográficos DICOM (`.ima`), incluyendo normalización, suavizado, detección de bordes, segmentación de tejidos (grasa, músculo y hueso), cálculo de métricas (PSNR/SSIM) y reducción de ruido mediante DnCNN. Cuenta con ejecutable CLI en C++ y aplicación de escritorio en Qt.

## Tecnologías

- C++17 y CMake (>= 3.16)
- OpenCV e ITK (Insight Toolkit)
- Qt6 / Qt5 Widgets (`VisionCTApp`)
- Python: PyTorch, OpenCV, NumPy, scikit-image y Matplotlib

## Estructura

```text
proyecto_vision_parte_1/
├── CMakeLists.txt      # Configuración CMake para el binario CLI (VisionProyecto)
├── src/                # Módulos core (io, image, dnn, logic), procesamiento, servicios y main.cpp
├── VisionCTApp/        # Interfaz gráfica en Qt Widgets (mainwindow.*, CMakeLists.txt)
├── python/             # Modelo DnCNN (model.py) y script de denoising (denoise.py)
└── data/               # Cortes DICOM de prueba (raw/L310), PNGs (processed/qt_slices) e histogramas
```

## Cómo ejecutarlo

**Versión CLI (C++):**

```bash
mkdir -p build && cd build
cmake ..
make
./VisionProyecto
```

**Aplicación de escritorio (Qt):**

```bash
cd VisionCTApp && mkdir -p build && cd build
cmake ..
make
```

## Estado / notas

Proyecto académico, sin mantenimiento. `VisionCTApp/CMakeLists.txt`, `src/core/dnn/denoise_runner.hpp` y `python/denoise.py` contienen rutas absolutas locales (`/Users/andresmorocho/...`) que deben ajustarse al entorno; además, la ejecución de DnCNN requiere los pesos en `python/DnCNN-PyTorch` (excluidos en `.gitignore`).
