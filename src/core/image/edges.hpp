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

inline cv::Mat sobelCV(const cv::Mat& input, int ksize, double scale) {
    cv::Mat gx, gy, absX, absY, out;

    // Sobel necesita ksize impar → tú ya lo validarás en el front
    cv::Sobel(input, gx, CV_16S, 1, 0, ksize);
    cv::Sobel(input, gy, CV_16S, 0, 1, ksize);

    cv::convertScaleAbs(gx, absX, scale);
    cv::convertScaleAbs(gy, absY, scale);

    cv::addWeighted(absX, 0.5, absY, 0.5, 0, out);
    return out;
}

cv::Mat cannyCV(const cv::Mat& input,
                double low, double high,
                int gaussKsize, double gaussSigma,
                int bilateralDiameter,
                double bilateralSigmaColor,
                double bilateralSigmaSpace)
{
    CV_Assert(input.type() == CV_8UC1);

    cv::Mat pre;
    GaussianBlur(input, pre, cv::Size(gaussKsize,gaussKsize), gaussSigma);

    cv::Mat smooth;
    cv::bilateralFilter(pre, smooth,
                        bilateralDiameter,
                        bilateralSigmaColor,
                        bilateralSigmaSpace);

    cv::Mat edges;
    cv::Canny(smooth, edges, low, high);

    return edges;
}

