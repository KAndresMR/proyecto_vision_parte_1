// Cargar imágenes médicas con ITK y convertirlas a OpenCV.
#pragma once
#include <string>
#include <opencv2/opencv.hpp>
#include <itkImage.h>
#include <itkImageFileReader.h>
#include <itkImageRegionConstIterator.h>
#include <limits>
#include <algorithm>

inline cv::Mat loadDICOM(const std::string& path) {
    using PixelType = short;
    constexpr unsigned int Dimension = 2;
    using ImageType = itk::Image<PixelType, Dimension>;

    // --- Lectura del archivo con ITK ---
    auto reader = itk::ImageFileReader<ImageType>::New();
    reader->SetFileName(path);
    reader->Update();

    ImageType::Pointer image = reader->GetOutput();
    ImageType::RegionType region = image->GetLargestPossibleRegion();
    ImageType::SizeType size = region.GetSize();

    int width = size[0];
    int height = size[1];
    cv::Mat cvImage(height, width, CV_16SC1);

    // --- Iteración de píxeles ---
    itk::ImageRegionConstIterator<ImageType> it(image, region);
    for (int y = 0; y < height; ++y) {
        short* rowPtr = cvImage.ptr<short>(y);
        for (int x = 0; x < width; ++x, ++it)
            rowPtr[x] = it.Get();
    }

    // --- Calculamos el valor mínimo y máximo (rango de intensidades) ---
    double minVal = std::numeric_limits<short>::max();
    double maxVal = std::numeric_limits<short>::min();

    for (int y = 0; y < height; ++y) {
        const short* rowPtr = cvImage.ptr<short>(y);
        for (int x = 0; x < width; ++x) {
            minVal = std::min(minVal, static_cast<double>(rowPtr[x]));
            maxVal = std::max(maxVal, static_cast<double>(rowPtr[x]));
        }
    }

    // --- Creamos una nueva imagen 8-bit (escala de 0–255) ---
    cv::Mat normalized(height, width, CV_8UC1);
    for (int y = 0; y < height; ++y) {
        const short* inRow = cvImage.ptr<short>(y);
        uchar* outRow = normalized.ptr<uchar>(y);
        for (int x = 0; x < width; ++x) {
            double normValue = (inRow[x] - minVal) / (maxVal - minVal);
            normValue = std::clamp(normValue, 0.0, 1.0);
            outRow[x] = static_cast<uchar>(normValue * 255.0);
        }
    }
    return normalized;
}