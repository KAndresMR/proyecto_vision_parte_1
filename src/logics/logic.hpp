#pragma once
#include <opencv2/opencv.hpp>

/*
    Operadores lógicos entre máscaras binarias
    AND / OR / XOR / NOT
*/

// AND → Solo quedan los píxeles que son blancos en ambas máscaras
inline cv::Mat maskAND(const cv::Mat& a, const cv::Mat& b) {
    cv::Mat out;
    cv::bitwise_and(a, b, out);
    return out;
}

// OR → Unión de regiones
inline cv::Mat maskOR(const cv::Mat& a, const cv::Mat& b) {
    cv::Mat out;
    cv::bitwise_or(a, b, out);
    return out;
}

// XOR → Diferencias entre máscaras
inline cv::Mat maskXOR(const cv::Mat& a, const cv::Mat& b) {
    cv::Mat out;
    cv::bitwise_xor(a, b, out);
    return out;
}

// NOT → Inversión
inline cv::Mat maskNOT(const cv::Mat& a) {
    cv::Mat out;
    cv::bitwise_not(a, out);
    return out;
}