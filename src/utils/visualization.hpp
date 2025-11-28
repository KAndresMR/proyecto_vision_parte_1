#pragma once
#include <opencv2/opencv.hpp>
#include <string>
#include <iostream>
#include <filesystem>

// --- Convertir nombre de ventana a nombre seguro de archivo ---
inline std::string sanitizeFileName(const std::string& name) {
    std::string safe = name;
    for (auto& c : safe) {
        if (c == ' ' || c == '/' || c == '\\' || c == ':' || c == '*'
            || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') {
            c = '_';
        }
    }
    return safe;
}

// --- Guardar imagen ---
inline void saveImage(const cv::Mat& img, const std::string& fullPath) {
    if (img.empty()) {
        std::cerr << "Error: No se pudo guardar, imagen vacía." << std::endl;
        return;
    }
    std::filesystem::create_directories("../outputs/step_by_step/");
    cv::imwrite(fullPath, img);
}

// --- Mostrar + Guardar (usa el nombre de la ventana como archivo) ---
inline void showImage(const cv::Mat& img, const std::string& windowName) {
    if (img.empty()) {
        std::cerr << "Error: Imagen vacía - " << windowName << std::endl;
        return;
    }

    std::string safeName = sanitizeFileName(windowName);
    std::string fullPath = "../outputs/step_by_step/" + safeName + ".png";

    saveImage(img, fullPath);
    cv::imshow(windowName, img);
    cv::waitKey(1);
}
