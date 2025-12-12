#include "../core/image/normalization.hpp"
#include "../core/image/filters.hpp"
#include "../core/image/edges.hpp"
#include "../core/image/segmentation.hpp"
#include "../core/dnn/denoise_runner.hpp"
#include "../core/io/dicom_loader.hpp"
#include "../core/logic/logic.hpp"
#include "../processing/log.hpp"
#include "processing_service.hpp"
#include "../utils/statistics.hpp"

void ProcessingService::setImage(const cv::Mat &img) {
    original = img.clone();
    current = img.clone();
}

namespace fs = std::filesystem;

// === CARGAR DICOM ===
cv::Mat ProcessingService::loadDicom(const std::string &path) {
    dicomPath = path;
    current = loadDICOM(path);
    original = current.clone();
    return current;
}

// ================== PREPROCESAMIENTO ==================
// ====== ECUALIZACION ======
// GLOBAL
cv::Mat ProcessingService::applyEqualize() {
    if (current.empty()) return current;
    current = equalizeImageCV(current);
    return current;
}
// AVANZADA
cv::Mat ProcessingService::applyCLAHE(double clip, int grid) {
    if (current.empty()) return current;
    current = claheCV(current, clip, grid);
    return current;
}
// NORMALIZACION
// Estira el rango dinámico de los píxeles (normalización).
cv::Mat ProcessingService::applyContrastStretch() {
    if (current.empty()) return current;
    current = contrastStretch(current);
    return current;
}

// ====== SUAVIZADO ======
cv::Mat ProcessingService::applyGaussian(int k, double sigma) {
    if (current.empty()) return current;
    current = gaussianBlurCV(current, k, sigma);
    return current;
}

cv::Mat ProcessingService::applyMedian() {
    if (current.empty()) return current;
    current = medianBlurCV(current);
    return current;
}

// === Metodo Nuevo investigado ===
cv::Mat ProcessingService::applyLoG() {
    if (current.empty()) return current;
    current = laplacianOfGaussianCV(current);
    return current;
}

// === DNN ===
cv::Mat ProcessingService::applyRunDnCNN() 
{
    // 1. Guardar imagen temporal
    std::string tempPath =
    "/Users/andresmorocho/Downloads/Vision_por_Computador/PROYECTO/outputs/dnn_input.png";
    cv::imwrite(tempPath, original);

    // 2. Ejecutar Python y CAPTURAR SALIDA
    std::string output = runDnCNN(tempPath);

    // 3. Parsear PSNR y SSIM desde stdout
    lastPSNR = 0;
    lastSSIM = 0;

    size_t pPos = output.find("PSNR:");
    size_t sPos = output.find("SSIM:");

    if (pPos != std::string::npos) {
        lastPSNR = std::stod(output.substr(pPos + 5));
    }
    if (sPos != std::string::npos) {
        lastSSIM = std::stod(output.substr(sPos + 5));
    }

    // 4. Leer imagen resultante
    current = cv::imread(
        "/Users/andresmorocho/Downloads/Vision_por_Computador/PROYECTO/outputs/final/denoised.png",
        0
    );

    return current;
}

// === DETECCION DE BORDES ===
cv::Mat ProcessingService::applySobel(int ksize, double scale) {
    if (current.empty()) return current;
    current = sobelCV(current, ksize, scale);
    return current;
}

cv::Mat ProcessingService::applyCanny(double low, double high,
                                      int gaussKsize, double gaussSigma,
                                      int bilateralDiameter,
                                      double bilateralSigmaColor,
                                      double bilateralSigmaSpace)
{
    if (current.empty()) return current;
    current = cannyCV(current, low, high,
                      gaussKsize, gaussSigma,
                      bilateralDiameter,
                      bilateralSigmaColor,
                      bilateralSigmaSpace);
    return current;
}

// === THRESHOLDING ===
// Convierte píxeles en blanco o negro según un umbral (binarización).
cv::Mat ProcessingService::applyThreshold(int thrValue) {
    if (current.empty()) return current;
    current = thresholdEdges(current, thrValue);
    return current;
}

// === OPERACIONES MORFOLOGICAS ===
cv::Mat ProcessingService::applyErode() {
    if (current.empty()) return current;
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3,3));
    cv::erode(current, current, kernel);
    return current;
}

cv::Mat ProcessingService::applyDilate() {
    if (current.empty()) return current;
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3,3));
    cv::dilate(current, current, kernel);
    return current;
}

cv::Mat ProcessingService::applyOpen() {
    if (current.empty()) return current;
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3,3));
    cv::morphologyEx(current, current, cv::MORPH_OPEN, kernel);
    return current;
}

cv::Mat ProcessingService::applyClose() {
    if (current.empty()) return current;
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3,3));
    cv::morphologyEx(current, current, cv::MORPH_CLOSE, kernel);
    return current;
}

// === MORFOLOGIA Y MASCARAS ===
cv::Mat ProcessingService::applyMaskFat() {
    if (original.empty()) return original;
    maskFatImg = maskFat(original);
    return maskFatImg;
}

cv::Mat ProcessingService::applyMaskMuscle() {
    if (original.empty()) return original;
    maskMuscleImg = maskMuscle(original);
    return maskMuscleImg;
}

cv::Mat ProcessingService::applyMaskBone() {
    if (original.empty()) return original;
    maskBoneImg = maskBone(original);
    return maskBoneImg;
}

// === OPERACIONES LOGICAS ===
cv::Mat ProcessingService::applyAND() {
    if (maskFatImg.empty() || maskMuscleImg.empty()) {
        return cv::Mat();
    }
    return maskAND(maskFatImg, maskMuscleImg);
}

cv::Mat ProcessingService::applyOR() {
    if (maskFatImg.empty() || maskBoneImg.empty()) return cv::Mat();
    return maskOR(maskFatImg, maskBoneImg);
}

cv::Mat ProcessingService::applyXOR() {
    if (maskMuscleImg.empty() || maskBoneImg.empty()) return cv::Mat();
    return maskXOR(maskMuscleImg, maskBoneImg);
}

cv::Mat ProcessingService::applyNOT() {
    if (maskBoneImg.empty()) return cv::Mat();
    return maskNOT(maskBoneImg);
}

// === OVERLEAY FINAL ===
cv::Mat ProcessingService::applyOverlay() {
    if (original.empty()) return original;
    cv::Mat overlay = generateOverlay(original);  
    return overlay;
}


ROIStats ProcessingService::computeStatsFat() {
    return computeROIStats(original, maskFatImg);
}

ROIStats ProcessingService::computeStatsMuscle() {
    return computeROIStats(original, maskMuscleImg);
}

ROIStats ProcessingService::computeStatsBone() {
    return computeROIStats(original, maskBoneImg);
}


bool ProcessingService::saveIntensities(const std::vector<uchar>& values,
                                        const std::string& path)
{
    std::ofstream file(path);

    if (!file.is_open()) {
        return false;
    }

    for (uchar v : values) {
        file << (int)v << "\n";
    }

    file.close();
    return true;
}
