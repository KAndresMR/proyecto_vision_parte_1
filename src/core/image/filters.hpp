#pragma once
#include <opencv2/opencv.hpp>
#include <cmath>

/*
    Reducción de ruido y suavizado.
    •	Filtro Gaussiano
    •	Filtro media
    •	Filtro mediana
*/
inline cv::Mat gaussianBlurCV(const cv::Mat& input, int k, double sigma) {
    CV_Assert(input.type() == CV_8UC1);

    // OpenCV exige kernel impar
    if (k % 2 == 0) k++;

    cv::Mat output;
    cv::GaussianBlur(input, output, cv::Size(k, k), sigma);

    return output;
}

inline cv::Mat medianBlurCV(const cv::Mat& input) {
    CV_Assert(input.type() == CV_8UC1);

    // --- Evaluar nivel de ruido por textura ---
    cv::Scalar mean, stddev;
    cv::meanStdDev(input, mean, stddev);
    double noise = stddev[0];

    int ksize;

    if (noise < 18) {
        // Imagen “limpia” → mediana suave
        ksize = 3;
    }
    else {
        // Imagen con intestino o grasa granulada → más fuerte
        ksize = 5;
    }

    // Mediana requiere kernel impar, pero ya está garantizado
    cv::Mat output;
    cv::medianBlur(input, output, ksize);
    return output;
}

inline cv::Mat meanBlurCV(const cv::Mat& input, int k = 5) {
    cv::Mat out;
    cv::blur(input, out, cv::Size(k, k));
    return out;
}