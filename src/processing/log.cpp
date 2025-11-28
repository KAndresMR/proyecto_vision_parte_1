#include "log.hpp"

cv::Mat laplacianOfGaussianCV(const cv::Mat &img) {
    cv::Mat blurred, logResult;

    // 1. Suavizado Gaussiano
    cv::GaussianBlur(img, blurred, cv::Size(3,3), 0.2);// De 3,3 a 9,9

    // 2. Laplaciano
    cv::Laplacian(blurred, logResult, CV_16S, 3);// Probar de 1 a 7

    cv::normalize(logResult, logResult, 0, 255, cv::NORM_MINMAX);
    logResult = logResult * 2;

    // 3. Convertimos a 8 bits
    cv::convertScaleAbs(logResult, logResult);

    return logResult;
}