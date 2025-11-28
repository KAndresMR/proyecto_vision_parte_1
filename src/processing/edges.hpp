#pragma once
#include <opencv2/opencv.hpp>
#include <cmath>
#include <queue>

/*
    Detección de bordes.
    •	Sobel
	•	No-Max Suppression
	•	Double Threshold
	•	Hysteresis
*/
inline cv::Mat sobelCV(const cv::Mat& input) {
    cv::Mat gradX, gradY, absX, absY, sobel;

    cv::Sobel(input, gradX, CV_16S, 1, 0, 5);
    cv::Sobel(input, gradY, CV_16S, 0, 1, 5);

    cv::convertScaleAbs(gradX, absX, 0.4);
    cv::convertScaleAbs(gradY, absY, 0.4);

    cv::addWeighted(absX, 0.5, absY, 0.5, 0, sobel);
    return sobel;
}

inline cv::Mat cannyCV(const cv::Mat& input, double low = 20, double high = 90) {
    cv::Mat edges;
    cv::Canny(input, edges, low, high);
    return edges;
}