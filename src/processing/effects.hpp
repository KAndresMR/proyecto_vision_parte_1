#pragma once
#include <opencv2/opencv.hpp>

// Invertir intensidades
inline cv::Mat invertImage(const cv::Mat& img) {
    cv::Mat out = img.clone();
    for (int y = 0; y < out.rows; ++y) {
        uchar* row = out.ptr<uchar>(y);
        for (int x = 0; x < out.cols; ++x) {
            row[x] = 255 - row[x];
        }
    }
    return out;
}

// Aumentar brillo manual
inline cv::Mat adjustBrightness(const cv::Mat& img, int value) {
    cv::Mat out = img.clone();
    for (int y = 0; y < out.rows; ++y) {
        uchar* row = out.ptr<uchar>(y);
        for (int x = 0; x < out.cols; ++x) {
            int v = row[x] + value;
            row[x] = std::min(255, std::max(0, v));
        }
    }
    return out;
}