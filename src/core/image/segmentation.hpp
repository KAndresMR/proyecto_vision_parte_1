#pragma once
#include <opencv2/opencv.hpp>
#include "../../services/processing_service.hpp"

// ========================
//   MASK FAT
// ========================
inline cv::Mat maskFat(const cv::Mat& img) {
    CV_Assert(img.type() == CV_8UC1);

    cv::Mat mask, cleaned;

    cv::inRange(img, 110, 160, mask);

    cv::Mat k = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5,5));
    cv::morphologyEx(mask, cleaned, cv::MORPH_CLOSE, k);

    return cleaned;
}

// ========================
//   MASK MUSCLE
// ========================
inline cv::Mat maskMuscle(const cv::Mat& img) {
    CV_Assert(img.type() == CV_8UC1);

    cv::Mat mask, cleaned;

    cv::inRange(img, 75, 115, mask);

    cv::Mat k = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(4,4));
    cv::morphologyEx(mask, cleaned, cv::MORPH_OPEN, k);

    return cleaned;
}


// ========================
//   MASK BONE
// ========================
inline cv::Mat maskBone(const cv::Mat& img) {
    CV_Assert(img.type() == CV_8UC1);

    cv::Mat mask, cleaned;

    cv::inRange(img, 160, 255, mask);

    cv::Mat k = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(4,4));
    cv::morphologyEx(mask, cleaned, cv::MORPH_OPEN, k);

    return cleaned;
}


// ========================
//   CREATE MASK GENERIC
// ========================
inline cv::Mat createMaskCV(const cv::Mat& img, int low, int high) {
    CV_Assert(img.type() == CV_8UC1);

    cv::Mat mask;
    cv::inRange(img, cv::Scalar(low), cv::Scalar(high), mask);
    return mask;
}

// ========================
// CLEAN EDGES - THRESHOLD
// ========================
// Binarización estricta: Convierte cualquier píxel con mínima intensidad (>1) en blanco puro (255).
inline cv::Mat thresholdEdges(const cv::Mat& input, int thrValue) {
    CV_Assert(input.type() == CV_8UC1);

    cv::Mat clean;
    cv::threshold(input, clean, thrValue, 255, cv::THRESH_BINARY);
    return clean;
}

// ========================
// OVERLAY FINAL
// ========================
inline cv::Mat generateOverlay(const cv::Mat& gray) {

    cv::Mat color;
    cv::cvtColor(gray, color, cv::COLOR_GRAY2BGR);

    cv::Mat fat    = maskFat(gray);
    cv::Mat muscle = maskMuscle(gray);
    cv::Mat bone   = maskBone(gray);

    cv::Mat overlay = color.clone();

    // ================================
    //   Corrección bitwise_not
    // ================================
    cv::Mat bone_not, mob_not;

    cv::bitwise_not(bone, bone_not);

    cv::Mat muscle_only;
    cv::bitwise_and(muscle, bone_not, muscle_only);

    cv::Mat muscle_or_bone;
    cv::bitwise_or(muscle, bone, muscle_or_bone);

    cv::bitwise_not(muscle_or_bone, mob_not);

    cv::Mat fat_only;
    cv::bitwise_and(fat, mob_not, fat_only);

    // ================================
    // Colores
    // ================================
    overlay.setTo(cv::Scalar(255,200,50), fat_only);
    overlay.setTo(cv::Scalar(50,255,50),   muscle_only);
    overlay.setTo(cv::Scalar(0,0,255),     bone);

    cv::Mat blended;
    cv::addWeighted(color, 0.75, overlay, 0.25, 0, blended);

    return blended;
}