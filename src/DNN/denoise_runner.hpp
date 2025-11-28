#pragma once
#include <cstdlib>
#include <iostream>

inline void runDnCNN() {
    std::cout << "[INFO] Ejecutando modelo DnCNN (Python)..." << std::endl;
    int ret = system("python3 ../python/denoise.py");

    if (ret != 0) {
        std::cerr << "[ERROR] Fallo al ejecutar denoise.py" << std::endl;
    } else {
        std::cout << "[OK] Imagen denoised generada correctamente" << std::endl;
    }
}