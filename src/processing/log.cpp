#include "log.hpp"

cv::Mat laplacianOfGaussianCV(const cv::Mat &img) {
    cv::Mat blurred, logResult;

    // 1. Suavizado Gaussiano
    //Prepara la imagen para que el Laplaciano no detecte ruido falso.
    cv::GaussianBlur(img, blurred, cv::Size(7,7), 1.4);

    // 2. Laplaciano
    // Detecta cambios de 2ª derivada, o sea curvaturas
    // Es muy sensible a ruido si NO lo suavizas antes
    cv::Laplacian(blurred, logResult, CV_16S, 3);// Probar de 1 a 7
    
    // 3. Normalizar y amplificar
    // Esto hace que los borde marcados se vean más fuertes
    cv::normalize(logResult, logResult, 0, 255, cv::NORM_MINMAX);
    //logResult = logResult * 2;

    // 4. Convertimos a 8 bits
    // Toma el valor absoluto → borde positivo o negativo da lo mismo
    cv::convertScaleAbs(logResult, logResult);

    // El resultado final es una imagen de bordes muy marcados
    return logResult;
}