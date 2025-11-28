#pragma once
#include <opencv2/opencv.hpp>
/*
    Transformar el rango de valores:
    •	Normalización
    •	Escalado a 8 bits
    •	Conversión de ventanas (window / level – muy médico)
*/

// --- Ecualización de histograma ---
inline cv::Mat equalizeImageCV(const cv::Mat& input) {
    cv::Mat out;
    cv::equalizeHist(input, out);
    return out;
}

inline cv::Mat claheCV(const cv::Mat& input) {
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.0, cv::Size(8,8));
    cv::Mat out;
    clahe->apply(input, out);
    return out;
}