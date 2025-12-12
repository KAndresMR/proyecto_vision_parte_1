#pragma once

#include <opencv2/opencv.hpp>
#include "../utils/statistics.hpp"


class ProcessingService {
public:
    ProcessingService() = default;
    ROIStats computeStatsFat();
    ROIStats computeStatsMuscle();
    ROIStats computeStatsBone();

    bool hasOriginal() const { return !original.empty(); }
    bool hasMaskFat() const { return !maskFatImg.empty(); }
    bool hasMaskMuscle() const { return !maskMuscleImg.empty(); }
    bool hasMaskBone() const { return !maskBoneImg.empty(); }

    bool saveIntensities(const std::vector<uchar>& values, const std::string& path);
    const cv::Mat& getCurrent() const { return current; }
    const cv::Mat& getOriginal() const { return original; }
    double getLastPSNR() const { return lastPSNR; }
    double getLastSSIM() const { return lastSSIM; }
    void setImage(const cv::Mat &img);

    // Cargar DICOM
    cv::Mat loadDicom(const std::string &path);

    // Normalizacion
    // Global
    cv::Mat applyEqualize();
    // Avanzada
    cv::Mat applyCLAHE(double clip, int grid);
    // NORMALIZACION (Opcional)
    cv::Mat applyContrastStretch();
    
    // Suavizado
    cv::Mat applyGaussian(int k, double sigma);
    cv::Mat applyMedian();
    cv::Mat applyLoG();

    // DnCNN
    cv::Mat applyRunDnCNN();

    // Deteccion de bordes
    cv::Mat applySobel(int ksize, double scale);
    cv::Mat applyCanny(double low, double high,
                                      int gaussKsize, double gaussSigma,
                                      int bilateralDiameter,
                                      double bilateralSigmaColor,
                                      double bilateralSigmaSpace);

    // Thresholding
    cv::Mat applyThreshold(int thrValue);

    // Operaciones Morfologicas
    cv::Mat applyErode();
    cv::Mat applyDilate();
    cv::Mat applyOpen();
    cv::Mat applyClose();

    // Máscaras
    cv::Mat applyMaskFat();
    cv::Mat applyMaskMuscle();
    cv::Mat applyMaskBone();

    // Operaciones lógicas
    cv::Mat applyAND();
    cv::Mat applyOR();
    cv::Mat applyXOR();
    cv::Mat applyNOT();

    // Overleay final
    cv::Mat applyOverlay();




private:
    cv::Mat current;
    cv::Mat original;
    cv::Mat maskFatImg;
    cv::Mat maskMuscleImg;
    cv::Mat maskBoneImg;

    std::string dicomPath;
    
    double lastPSNR = 0.0;
    double lastSSIM = 0.0;

};