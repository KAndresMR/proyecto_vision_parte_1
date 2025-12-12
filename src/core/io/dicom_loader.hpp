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
    using PixelType  = short;
    constexpr unsigned int Dimension = 2;
    using ImageType  = itk::Image<PixelType, Dimension>;

    // 1. Leer la imagen con ITK
    auto reader = itk::ImageFileReader<ImageType>::New();
    reader->SetFileName(path);
    reader->Update();

    ImageType::Pointer image = reader->GetOutput();
    const auto region = image->GetLargestPossibleRegion();
    const auto size   = region.GetSize();

    const int width  = static_cast<int>(size[0]);
    const int height = static_cast<int>(size[1]);

    // 2. Pasar de ITK -> OpenCV (16 bits con signo)
    cv::Mat cvImage(height, width, CV_16SC1);

    itk::ImageRegionConstIterator<ImageType> it(image, region);
    for (int y = 0; y < height; ++y) {
        short* rowPtr = cvImage.ptr<short>(y);
        for (int x = 0; x < width; ++x, ++it) {
            rowPtr[x] = static_cast<short>(it.Get());
        }
    }

    // 3. Normalización a 8 bits [0, 255]
    double minVal = 0.0;
    double maxVal = 0.0;
    cv::minMaxLoc(cvImage, &minVal, &maxVal);

    // Evitar división por cero si la imagen es (casi) constante
    if (std::abs(maxVal - minVal) < 1e-6) {
        // En este caso devolvemos una imagen negra para no explotar
        return cv::Mat(height, width, CV_8UC1, cv::Scalar(0));
    }

    const double alpha = 255.0 / (maxVal - minVal); // ganancia
    const double beta  = -minVal * alpha;           // desplazamiento

    cv::Mat normalized;
    cv::convertScaleAbs(cvImage, normalized, alpha, beta);

    return normalized;
}