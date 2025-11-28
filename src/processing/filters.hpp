#pragma once
#include <opencv2/opencv.hpp>
#include <cmath>

/*
    Reducción de ruido y suavizado.
    •	Filtro Gaussiano
    •	Filtro media
    •	Filtro mediana
*/
inline cv::Mat gaussianBlurCV(const cv::Mat& input, int ksize = 7, double sigma = 1) {
    cv::Mat output;
    cv::GaussianBlur(input, output, cv::Size(ksize, ksize), sigma);
    return output;
}

inline cv::Mat medianBlurCV(const cv::Mat& input, int ksize = 5) {
    cv::Mat output;
    cv::medianBlur(input, output, ksize);
    return output;
}

inline cv::Mat meanBlurCV(const cv::Mat& input, int k = 5) {
    cv::Mat out;
    cv::blur(input, out, cv::Size(k, k));
    return out;
}