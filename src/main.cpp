#include <opencv2/opencv.hpp>

#include "loaders/dicom_loader.hpp"

#include "processing/normalization.hpp"
#include "processing/filters.hpp"
#include "processing/edges.hpp"
#include "processing/morphology.hpp"
#include "processing/segmentation.hpp"
#include "processing/effects.hpp"
#include "processing/log.hpp"

#include "DNN/denoise_runner.hpp"

#include "logics/logic.hpp"

#include "utils/visualization.hpp"

int main() {
    std::string path = "../data/raw/L310/FullDose/L310_FD_3_1.CT.0002.0170.2015.12.22.18.06.56.417912.358122150.IMA";

    auto img = loadDICOM(path);
    showImage(img, "Normalizada");

    auto eq = claheCV(img);
    showImage(eq, "CLAHE_1");

    auto blur = gaussianBlurCV(eq);
    showImage(blur, "GaussianBlur_2");

    // Tecnica Adicional Investigada

    auto logImg = laplacianOfGaussianCV(blur);
    showImage(logImg, "LoG_Extra_Technique");

    auto sobel = sobelCV(blur);
    showImage(sobel, "Sobel_3");

    auto edges = cannyCV(blur, 60,120);
    showImage(edges, "Canny_4");

    auto meanImg = meanBlurCV(edges);
    showImage(edges, "meanBlur_5");

    auto medianImg = medianBlurCV(eq);
    showImage(medianImg, "Median_Filter_6");

    // Máscaras
    auto airMask  = maskAir(eq);
    auto softMask  = maskSoftTissue(eq);
    auto boneMask = maskBone(eq);
    
    showImage(airMask,  "Mask_Air");
    showImage(softMask, "Mask_Soft");
    showImage(boneMask, "Mask_Bone");

    // Operadores lógicos
    auto andMask = maskAND(airMask, softMask);
    showImage(andMask, "AND_Mask");
    auto orMask = maskOR(airMask, boneMask);
    showImage(orMask, "OR_Mask");
    auto xorMask = maskXOR(softMask, boneMask);
    showImage(xorMask, "XOR_Mask");
    auto notMask = maskNOT(airMask);
    showImage(notMask, "NOT_Mask");

    // Manipulacion de pixeles
    auto inverted = invertImage(eq);
    showImage(inverted, "Inverted_9");
    auto bright = adjustBrightness(eq, 40);
    showImage(bright, "Brightened_10");

    // Resultado final
    auto overlay = generateOverlay(eq);
    showImage(overlay, "Overlay_11");

    // RED NEURONAL
    runDnCNN();
    cv::Mat den = cv::imread("../outputs/final/denoised.png", 0);
    cv::imshow("DnCNN Result", den);

    cv::waitKey(0);
    cv::destroyAllWindows();
    return 0;
}
