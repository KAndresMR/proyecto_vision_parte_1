#ifndef STATISTICS_HPP
#define STATISTICS_HPP

#include <opencv2/opencv.hpp>
#include <cmath>
#include <vector>

struct ROIStats {
    int pixelCount;
    double mean;
    double stddev;
    double areaPercent;
    std::vector<uchar> intensities;
};

inline ROIStats computeROIStats(const cv::Mat &grayImg, const cv::Mat &mask) {
    ROIStats stats{};
    stats.pixelCount = 0;

    std::vector<uchar> values;
    values.reserve(20000);

    int totalPixels = grayImg.rows * grayImg.cols;

    for (int y = 0; y < grayImg.rows; y++) {
        const uchar* gRow = grayImg.ptr<uchar>(y);
        const uchar* mRow = mask.ptr<uchar>(y);

        for (int x = 0; x < grayImg.cols; x++) {
            if (mRow[x] > 0) {   // píxel pertenece a la ROI
                values.push_back(gRow[x]);
            }
        }
    }

    stats.pixelCount = (int)values.size();
    if (stats.pixelCount == 0) {
        stats.mean = 0;
        stats.stddev = 0;
        stats.areaPercent = 0;
        return stats;
    }

    // Calcular media
    double sum = 0.0;
    for (uchar v : values) sum += v;
    stats.mean = sum / stats.pixelCount;

    // Calcular desviación estándar
    double variance = 0.0;
    for (uchar v : values) variance += std::pow(v - stats.mean, 2);
    stats.stddev = std::sqrt(variance / stats.pixelCount);

    // Porcentaje de área
    stats.areaPercent = (double)stats.pixelCount * 100.0 / totalPixels;

    stats.intensities = values;

    return stats;
}

#endif // STATISTICS_HPP