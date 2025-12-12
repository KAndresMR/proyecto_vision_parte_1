#pragma once
#include <opencv2/opencv.hpp>
/*
    Transformar el rango de valores:
    •	Normalización
    •	Escalado a 8 bits
    •	Conversión de ventanas (window / level – muy médico)
*/

//cv::Mat normalize(...);
//cv::Mat windowLevel(...);

// --- Ecualización de histograma ---
inline cv::Mat equalizeImageCV(const cv::Mat& input) {
    cv::Mat out;
    cv::equalizeHist(input, out);
    return out;
}

// --- CORRECCION DE CONTRASTE ---
inline cv::Mat claheCV(const cv::Mat& input, double clip, int grid) {
    CV_Assert(input.type() == CV_8UC1);

    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE();
    clahe->setClipLimit(clip);
    clahe->setTilesGridSize(cv::Size(grid, grid));

    cv::Mat out;
    clahe->apply(input, out);

    return out;
}

// --- CONTRAST STRETCHING (Normalización por estiramiento) ---
inline cv::Mat contrastStretch(const cv::Mat& img) {
    CV_Assert(img.type() == CV_8UC1);

    double minVal, maxVal;
    cv::minMaxLoc(img, &minVal, &maxVal);

    // Seguridad: evitar división por cero
    if (std::abs(maxVal - minVal) < 1e-6) {
        return img.clone();  // imagen plana → no estiramos
    }

    const int margin = 2;   // prueba 0, 5, 10…
    minVal = std::max(0.0, minVal + margin);
    maxVal = std::min(255.0, maxVal - margin);

    double alpha = 255.0 / (maxVal - minVal);  // ganancia
    double beta  = -minVal * alpha;            // desplazamiento

    cv::Mat out;
    img.convertTo(out, CV_8UC1, alpha, beta);

    return out;
}