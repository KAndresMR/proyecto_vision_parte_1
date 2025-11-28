#pragma once
#include <opencv2/opencv.hpp>

/*
    Separar tejido por zonas (ROI).
	•	createMaskByThreshold()
	•	Segmentación pulmones / tejido / hueso
	•	Generación de overlays de color
*/

// --- Crear máscaras por rangos ---
inline cv::Mat maskAir(const cv::Mat& img) {
    cv::Mat mask;
    cv::inRange(img, 0,  30, mask);  // Pulmones / aire
    return mask;
}

inline cv::Mat maskSoftTissue(const cv::Mat& img) {
    cv::Mat mask;
    cv::inRange(img, 40, 90, mask); // Tejido blando
    return mask;
}

inline cv::Mat maskBone(const cv::Mat& img) {
    cv::Mat mask, cleaned, edges;

    cv::inRange(img, 155, 255, mask);

    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, {3,3});
    cv::morphologyEx(mask, cleaned, cv::MORPH_OPEN, kernel);

    cv::Canny(img, edges, 30, 120);
    cv::bitwise_and(cleaned, edges, cleaned);

    return cleaned;
}

inline cv::Mat createMaskCV(const cv::Mat& img, int low, int high) {
    cv::Mat mask;
    cv::inRange(img, cv::Scalar(low), cv::Scalar(high), mask);
    return mask;
}

// --- Generar imagen con overlay ---
inline cv::Mat generateOverlay(const cv::Mat& gray) {
    cv::Mat color, overlay;
    cv::cvtColor(gray, color, cv::COLOR_GRAY2BGR);

    auto air  = maskAir(gray);
    auto soft = maskSoftTissue(gray);
    auto bone = maskBone(gray);

    // Imagen base
    overlay = color.clone();

    // Pintamos máscaras
    overlay.setTo(cv::Scalar(255, 0, 0), air);
    overlay.setTo(cv::Scalar(0, 255, 0), soft);
    overlay.setTo(cv::Scalar(0, 0, 255), bone);

    // Mezcla con transparencia (MUY IMPORTANTE)
    cv::addWeighted(color, 0.85, overlay, 0.15, 0, overlay);

    return overlay;
}

inline cv::Mat logicalAND(const cv::Mat& a, const cv::Mat& b) {
    cv::Mat out;
    cv::bitwise_and(a, b, out);
    return out;
}

inline cv::Mat logicalOR(const cv::Mat& a, const cv::Mat& b) {
    cv::Mat out;
    cv::bitwise_or(a, b, out);
    return out;
}

inline cv::Mat logicalXOR(const cv::Mat& a, const cv::Mat& b) {
    cv::Mat out;
    cv::bitwise_xor(a, b, out);
    return out;
}

inline cv::Mat logicalNOT(const cv::Mat& a) {
    cv::Mat out;
    cv::bitwise_not(a, out);
    return out;
}