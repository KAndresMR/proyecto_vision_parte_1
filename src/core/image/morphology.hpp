#pragma once
#include <opencv2/opencv.hpp>
#include <string>

/*
    Operaciones con estructura.
    •	Erosión
    •	Dilatación
    •	Opening
    •	Closing
*/

inline cv::Mat applyMorphology(const cv::Mat& input, const std::string& op, int kernelSize = 3 ) {
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, {kernelSize, kernelSize});
    cv::Mat result;

    if (op == "erode") cv::erode(input, result, kernel);
    else if (op == "dilate") cv::dilate(input, result, kernel);
    else if (op == "open") cv::morphologyEx(input, result, cv::MORPH_OPEN, kernel);
    else if (op == "close") cv::morphologyEx(input, result, cv::MORPH_CLOSE, kernel);
    else result = input.clone();

    return result;
}