#include <opencv2/opencv.hpp>
#include "services/processing_service.hpp"
#include "utils/visualization.hpp"

#include <filesystem>
#include <vector>
#include <random>
#include <iostream>

std::string pickRandomIMA(const std::string& folder) {
    std::vector<std::string> files;

    for (auto& e : std::filesystem::directory_iterator(folder))
        files.push_back(e.path().string());

    std::random_device rd;
    std::mt19937 gen(rd());
    return files[ std::uniform_int_distribution<size_t>(0, files.size()-1)(gen) ];
}

std::vector<std::pair<int,int>> cannyParams = [](){
    std::vector<std::pair<int,int>> v;
    for (int low = 30; low <= 40; low++) {
        for (int high = 80; high <= 100; high += 5) {
            v.emplace_back(low, high);
        }
    }
    return v;
}();

void testCannySweep(const cv::Mat& input) {
    for (size_t i = 0; i < cannyParams.size(); i++) {
        int low  = cannyParams[i].first;
        int high = cannyParams[i].second;

        cv::Mat edges;
        cv::Canny(input, edges, low, high);

        std::string title =
            "Canny Low=" + std::to_string(low) +
            " High=" + std::to_string(high);

        showImage(edges, title);
    }
}


int main() {
    ProcessingService service;

    std::string folder = "../data/raw/L310/FullDose/";
    std::string path = pickRandomIMA(folder);

    std::cout << "Archivo aleatorio: " << path << std::endl;

    // 1. Cargar DICOM
    showImage(service.loadDicom(path), "01 - Normalizada");


    // DnCNN (paralelo)
    //showImage(service.applyRunDnCNN(), "Denoised (DnCNN)");
    
    // 2. Contrast Stretching
    //showImage(service.applyContrastStretch(), "02 - Contrast Stretch");
    
    // 3. CLAHE
    showImage(service.applyCLAHE(0.8, 4), "03 - CLAHE");
    

    // 4. Suavizado
    // Bordes (Gaussian)
    // Median (Máscaras de tejidos)
    showImage(service.applyGaussian(5,1.0), "04 - Gaussian Blur");
    //showImage(service.applyMedian(), "05 - Median Blur");

    // Detección de bordes
    // showImage(service.applyLoG(),   "Laplacian of Gaussian");   // Técnica Investigada

    // 5. Deteccion de bordes
    //showImage(service.applySobel(), "06 - Sobel"); 
    // --- AQUI: Ejecutamos barrido de Canny ---
    //std::cout << "Probando sweep de Canny...\n";
    //testCannySweep(service.getCurrent());      // <= ESTA LÍNEA ES LA CLAVE

    //cv::Mat img_smooth = preCanny(normalizada);
    //showImage(service.applyCanny(), "07 - Canny");
    

    // 6. Thresholding 
    //showImage(service.applyThreshold(), "08 - Threshold-140");


    // 7. Morfología y máscaras
    showImage(service.applyMaskFat(),        "09 - Mask Fat");
    showImage(service.applyMaskMuscle(), "10 - Mask Muscle");
    showImage(service.applyMaskBone(),       "11 - Mask Bone");

    

    // 8. Operaciones lógicas
    showImage(service.applyAND(), "12 - AND");
    showImage(service.applyXOR(), "14 - XOR");
    showImage(service.applyNOT(), "15 - NOT");
    showImage(service.applyOR(),  "13 - OR");

    // 9. Overlay final
    showImage(service.applyOverlay(), "16 - OVERLAY FINAL");

    cv::waitKey(0);
    return 0;
}
