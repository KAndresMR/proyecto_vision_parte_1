#include "mainwindow.h"

#include <QFileDialog>
#include <QMessageBox>
#include <QTimer>
#include <QStatusBar>
#include <QGraphicsOpacityEffect>
#include <QPropertyAnimation>
#include <QDir>
#include <QDebug>
#include <QApplication>

#include <opencv2/opencv.hpp>

// =======================================
//              CONSTRUCTOR
// =======================================

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent),
    smoothingMethod(SmoothingMethod::Gaussian)
{
    setWindowTitle("VisionCT - Procesamiento de CT Scan");
    setMinimumSize(1300, 800);

    // 1) CREAR WIDGETS
    createHeader();
    createButtons();
    createLogPanel();
    createPipelinePanel();

    // 2) CREAR LAYOUTS
    leftLayout   = new QVBoxLayout();
    rightLayout  = new QVBoxLayout();
    middleLayout = new QHBoxLayout();
    mainLayout   = new QVBoxLayout();

    // 3) ARMAR PANELES
    assembleLeftPanel();
    assembleRightPanel();
    assembleMainLayout();

    // 4) ESTILOS
    applyButtonStyles();
    applyGlobalStyles();

    // 5) CONEXIONES
    connectButtons();
    connectSmoothingOptions();

    QWidget *central = new QWidget();
    central->setLayout(mainLayout);
    setCentralWidget(central);
}

MainWindow::~MainWindow() {}

// =======================================
//            CREACIÓN DE WIDGETS
// =======================================

void MainWindow::createHeader()
{
    title = new QLabel("VisionCT — Sistema de Procesamiento de Cortes CT");
    title->setAlignment(Qt::AlignCenter);
    title->setStyleSheet(
        "font-size: 22px; font-weight: 650;"
        "padding: 12px; color: white;"
        "background-color: #2c3e50;"
        );
}

void MainWindow::createButtons()
{
    btnLoad    = new QPushButton("Cargar IMA");
    btnProcess = new QPushButton("Ejecutar");
    btnStats   = new QPushButton("Calcular Estadísticas");
    chkContrastStretch = new QCheckBox("Contrast Stretch");
    chkCLAHE = new QCheckBox("CLAHE");

    chkDncnn = new QCheckBox("Usar DnCNN (Denoising)");

    allButtons = { btnLoad, btnProcess, btnStats };

    // ====== Grupo de morfología ======
    morphGroup = new QGroupBox("Morfología");

    chkOpen   = new QCheckBox("Apertura");
    chkClose  = new QCheckBox("Cierre");
    chkErode  = new QCheckBox("Erosión");
    chkDilate = new QCheckBox("Dilatación");

    QVBoxLayout *morphLayout = new QVBoxLayout();
    morphLayout->addWidget(chkErode);
    morphLayout->addWidget(chkDilate);
    morphLayout->addWidget(chkOpen);
    morphLayout->addWidget(chkClose);
    morphGroup->setLayout(morphLayout);

    morphGroup->setLayout(morphLayout);
    morphGroup->setStyleSheet(
        "QGroupBox { color:#e5e7eb; font-weight:600; }"
        "QCheckBox { color:#e5e7eb; }"
        );

    // ====== Grupo de suavizado ======
    smoothingGroup = new QGroupBox("Método de Suavizado");
    rbLoG      = new QRadioButton("LoG (Método investigado)");

    QVBoxLayout *smoothLayout = new QVBoxLayout();
    smoothLayout->addWidget(rbLoG);

    smoothingGroup->setLayout(smoothLayout);
    smoothingGroup->setStyleSheet(
        "QGroupBox { color:#e5e7eb; font-weight:600; }"
        "QRadioButton { color:#e5e7eb; }"
        );

    // ====== Parámetros para Gaussian ======
    gaussianParams = new QGroupBox("Parámetros Gaussian");
    spinGaussKernel = new QSpinBox();
    spinGaussKernel->setRange(1, 99);
    spinGaussKernel->setSingleStep(2);
    spinGaussKernel->setValue(5);

    spinGaussSigma = new QDoubleSpinBox();
    spinGaussSigma->setRange(0.1, 50.0);
    spinGaussSigma->setSingleStep(0.1);
    spinGaussSigma->setValue(1.0);

    QFormLayout *gaussLayout = new QFormLayout();
    gaussLayout->addRow("Kernel:", spinGaussKernel);
    gaussLayout->addRow("Sigma:", spinGaussSigma);
    gaussianParams->setLayout(gaussLayout);

    // ====== Parámetros de CLAHE ======
    claheParams = new QGroupBox("Parámetros CLAHE");
    spinCLAHEClip = new QDoubleSpinBox();
    spinCLAHEClip->setRange(0.1, 10.0);
    spinCLAHEClip->setValue(2.0);

    spinCLAHEGrid = new QSpinBox();
    spinCLAHEGrid->setRange(2, 32);
    spinCLAHEGrid->setValue(8);

    QFormLayout *claheLayout = new QFormLayout();
    claheLayout->addRow("Clip Limit:", spinCLAHEClip);
    claheLayout->addRow("Grid Size:", spinCLAHEGrid);
    claheParams->setLayout(claheLayout);
    claheParams->setStyleSheet("QGroupBox { color:#e5e7eb; font-weight:600; }");

    // ====== Parámetros de Threshold ======
    thresholdParams = new QGroupBox("Parámetros Threshold");

    spinThresholdValue = new QSpinBox();
    spinThresholdValue->setRange(0, 255);
    spinThresholdValue->setValue(1);
    spinThresholdValue->setSingleStep(1);

    QFormLayout *thrLayout = new QFormLayout();
    thrLayout->addRow("Valor umbral:", spinThresholdValue);
    thresholdParams->setLayout(thrLayout);
    thresholdParams->setStyleSheet("QGroupBox { color:#e5e7eb; font-weight:600; }");


    // ====== Parámetros SOBEL ======
    sobelParams = new QGroupBox("Parámetros Sobel");

    spinSobelKernel = new QSpinBox();
    spinSobelKernel->setRange(1, 31);
    spinSobelKernel->setSingleStep(2);
    spinSobelKernel->setValue(3);  // valor por defecto clásico

    spinSobelScale = new QDoubleSpinBox();
    spinSobelScale->setRange(0.1, 10.0);
    spinSobelScale->setSingleStep(0.1);
    spinSobelScale->setValue(1.0); // equivalente a lo que usabas

    QFormLayout *sobelLayout = new QFormLayout();
    sobelLayout->addRow("Kernel:", spinSobelKernel);
    sobelLayout->addRow("Scale:",  spinSobelScale);
    sobelParams->setLayout(sobelLayout);
    sobelParams->setStyleSheet("QGroupBox { color:#e5e7eb; font-weight:600; }");

    // ====== Parámetros CANNY ======
    cannyParams = new QGroupBox("Parámetros Canny");

    spinCannyLow = new QDoubleSpinBox();
    spinCannyLow->setRange(0.0, 255.0);
    spinCannyLow->setSingleStep(1.0);
    spinCannyLow->setValue(20.0);   // tu valor por defecto

    spinCannyHigh = new QDoubleSpinBox();
    spinCannyHigh->setRange(0.0, 255.0);
    spinCannyHigh->setSingleStep(1.0);
    spinCannyHigh->setValue(45.0);  // tu valor por defecto

    spinCannyGaussK = new QSpinBox();
    spinCannyGaussK->setRange(1, 31);
    spinCannyGaussK->setSingleStep(2);
    spinCannyGaussK->setValue(3);   // antes 3x3

    spinCannyGaussSigma = new QDoubleSpinBox();
    spinCannyGaussSigma->setRange(0.1, 10.0);
    spinCannyGaussSigma->setSingleStep(0.1);
    spinCannyGaussSigma->setValue(0.8);  // tu valor por defecto

    spinCannyBilDiameter = new QSpinBox();
    spinCannyBilDiameter->setRange(1, 25);
    spinCannyBilDiameter->setSingleStep(1);
    spinCannyBilDiameter->setValue(5);   // antes 5

    spinCannyBilSigmaColor = new QDoubleSpinBox();
    spinCannyBilSigmaColor->setRange(1.0, 100.0);
    spinCannyBilSigmaColor->setSingleStep(1.0);
    spinCannyBilSigmaColor->setValue(18.0); // antes 18

    spinCannyBilSigmaSpace = new QDoubleSpinBox();
    spinCannyBilSigmaSpace->setRange(1.0, 100.0);
    spinCannyBilSigmaSpace->setSingleStep(1.0);
    spinCannyBilSigmaSpace->setValue(7.0);  // antes 7

    QFormLayout *cannyLayout = new QFormLayout();
    cannyLayout->addRow("Low thr.:",     spinCannyLow);
    cannyLayout->addRow("High thr.:",    spinCannyHigh);
    cannyLayout->addRow("Gauss k:",      spinCannyGaussK);
    cannyLayout->addRow("Gauss σ:",      spinCannyGaussSigma);
    cannyLayout->addRow("Bil. diam.:",   spinCannyBilDiameter);
    cannyLayout->addRow("Bil. σColor:",  spinCannyBilSigmaColor);
    cannyLayout->addRow("Bil. σSpace:",  spinCannyBilSigmaSpace);
    cannyParams->setLayout(cannyLayout);
    cannyParams->setStyleSheet("QGroupBox { color:#e5e7eb; font-weight:600; }");
}

void MainWindow::createLogPanel()
{
    logBox = new QTextEdit();
    logBox->setReadOnly(true);
    logBox->setFixedHeight(140);

    logBox->setStyleSheet(
        "background-color: #0e141a;"
        "color: #9da5b4;"
        "font-size: 13px;"
        "border: 1px solid #222;"
        );
}

void MainWindow::createPipelinePanel()
{
    pipelinePanel = new QWidget();
    pipelineGrid  = new QGridLayout(pipelinePanel);
    pipelineGrid->setSpacing(18);
    pipelineGrid->setContentsMargins(15, 15, 15, 15);
}

// =======================================
//            ARMADO DE LAYOUTS
// =======================================

void MainWindow::assembleLeftPanel()
{
    auto sectionTitle = [&](const QString &t) {
        QLabel *l = new QLabel(t);
        l->setStyleSheet("color:#aab7c4; font-size:15px; font-weight:600; padding:4px;");
        return l;
    };

    QVBoxLayout *L = leftLayout;

    // ====== FLUJO PRINCIPAL ======
    L->addWidget(sectionTitle("Flujo de trabajo"));
    L->addWidget(btnLoad);
    L->addWidget(btnProcess);

    L->addWidget(separator());

    // ====== NORMALIZACIÓN ======
    L->addWidget(sectionTitle("Normalización"));
    L->addWidget(chkContrastStretch);
    L->addWidget(chkCLAHE);
    L->addWidget(claheParams); // tu grupo de parámetros de CLAHE

    L->addWidget(separator());

    // ====== THRESHOLDING ======
    L->addWidget(sectionTitle("Thresholding"));
    L->addWidget(thresholdParams);
    L->addWidget(separator());

    L->addWidget(separator());

    // ====== DENOISING ======
    L->addWidget(sectionTitle("Denoising"));
    L->addWidget(chkDncnn);

    L->addWidget(separator());

    // ====== SUAVIZADO ======
    L->addWidget(sectionTitle("Suavizado"));
    L->addWidget(smoothingGroup);
    L->addWidget(gaussianParams); // parámetros Gaussian
    // si deseas parámetros LoG, aquí irían

    L->addWidget(separator());

    // ====== MORFOLOGÍA ======
    L->addWidget(sectionTitle("Morfología"));
    L->addWidget(morphGroup);
    // aquí irían parámetros de morfología si deseas

    L->addWidget(separator());

    // ====== DETECCIÓN DE BORDES ======
    L->addWidget(sectionTitle("Detección de bordes"));
    L->addWidget(sobelParams);
    L->addWidget(cannyParams);

    L->addWidget(separator());

    // ====== ESTADÍSTICAS ======
    L->addWidget(sectionTitle("Resultados"));
    L->addWidget(btnStats);

    L->addStretch();

    leftPanel = new QWidget();
    leftPanel->setLayout(leftLayout);
    leftPanel->setFixedWidth(200);
    leftPanel->setStyleSheet(
        "background: #1f2d3a;"
        "color: #e5e7eb;"
        "QGroupBox { margin-top:8px; }"
        );
}

void MainWindow::assembleRightPanel()
{
    // Mensaje informativo en el panel derecho
    infoLabel = new QLabel(
        "El pipeline se ejecuta con valores por defecto.\n"
        "Use el panel izquierdo para activar DnCNN o cambiar el método de suavizado "
        "y luego presione \"Ejecutar Pipeline\"."
        );
    infoLabel->setWordWrap(true);
    infoLabel->setStyleSheet(
        "color:#e5e7eb; font-size:14px; padding:8px;"
        "background:#111827; border-radius:6px;"
        );

    pipelineScroll = new QScrollArea();
    pipelineScroll->setWidgetResizable(true);
    pipelineScroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    pipelineScroll->setVerticalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    pipelineScroll->setStyleSheet("background:#111827; border:none;");

    pipelineScroll->setWidget(pipelinePanel);

    rightLayout->addWidget(infoLabel);
    rightLayout->addWidget(pipelineScroll, 1);

    rightPanel = new QWidget();
    rightPanel->setLayout(rightLayout);
}

void MainWindow::assembleMainLayout()
{
    QScrollArea *leftScroll = new QScrollArea();
    leftScroll->setWidgetResizable(true);
    leftScroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    leftScroll->setVerticalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    leftScroll->setStyleSheet("border:none; background:#1f2d3a;");

    leftScroll->setWidget(leftPanel);

    middleLayout->addWidget(leftScroll);
    middleLayout->addWidget(rightPanel, 1);

    mainLayout->addWidget(title);
    mainLayout->addLayout(middleLayout, 1);
    mainLayout->addWidget(logBox);
}

// =======================================
//              ESTILOS
// =======================================

void MainWindow::applyButtonStyles()
{
    for (auto &b : allButtons)
    {
        b->setFixedHeight(40);
        b->setStyleSheet(
            "QPushButton {"
            " background-color: #34495e;"
            " color: white;"
            " border: none;"
            " border-radius: 4px;"
            " font-size: 14px;"
            "}"
            "QPushButton:hover { background-color: #3d566e; }"
            "QPushButton:pressed { background-color: #22313f; }"
            );
    }
}

void MainWindow::applyGlobalStyles()
{
    if (statusBar()) {
        statusBar()->setStyleSheet(
            "background:#1a252f; color:white; font-size:13px;"
            );
    }
    qApp->setStyleSheet(
        "QCheckBox { color:#e5e7eb; spacing:6px; }"
        "QRadioButton { color:#e5e7eb; spacing:6px; }"
        "QGroupBox { "
        "border:1px solid #2c3e50;"
        "margin-top: 12px;"
        "padding-top: 6px;"
        "border-radius:5px;"
        "color:#dcdcdc;"
        "}"
        "QGroupBox::title {"
        "subcontrol-origin: margin;"
        "left: 6px;"
        "top: -4px;"
        "padding:0 3px;"
        "}"
        );
}

// =======================================
//            CONEXIONES
// =======================================

void MainWindow::connectButtons()
{
    connect(btnLoad,    &QPushButton::clicked, this, &MainWindow::onLoadClicked);
    connect(btnProcess, &QPushButton::clicked, this, &MainWindow::onProcessClicked);
    connect(btnStats,   &QPushButton::clicked, this, &MainWindow::onStatsClicked);
}

void MainWindow::connectSmoothingOptions()
{
    connect(rbLoG, &QRadioButton::toggled, this, [this](bool checked){
        if (checked) smoothingMethod = SmoothingMethod::LoG;
    });
}

// =======================================
//    HELPERS DE LOG Y UI
// =======================================

void MainWindow::logInfo(const QString &msg)
{
    if (logBox) {
        logBox->append("🟢 " + msg);
    }
    if (statusBar())
        statusBar()->showMessage(msg, 3000);
}

void MainWindow::logError(const QString &msg)
{
    if (logBox) {
        logBox->append("🔴 " + msg);
    }
    if (statusBar())
        statusBar()->showMessage(msg, 4000);
}

void MainWindow::flashButton(QPushButton *btn)
{
    QString original = btn->styleSheet();

    btn->setStyleSheet(original +
                       "QPushButton { "
                       "background-color: #2ecc71;"
                       "color: white;"
                       "border-radius: 6px;"
                       "}"
                       );

    QTimer::singleShot(150, this, [btn, original]() {
        btn->setStyleSheet(original);
    });
}

QFrame* MainWindow::separator()
{
    QFrame *line = new QFrame();
    line->setFrameShape(QFrame::HLine);
    line->setFrameShadow(QFrame::Sunken);
    line->setStyleSheet("color:#2c3e50;");
    return line;
}

// =======================================
//   DIALOGO DE IMAGEN GRANDE
// =======================================

void MainWindow::showLargeROI(const cv::Mat &img, const QString &title)
{
    if (img.empty()) return;

    cv::Mat rgb;
    if (img.channels() == 1)
        cv::cvtColor(img, rgb, cv::COLOR_GRAY2RGB);
    else
        cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);

    QImage qimg(rgb.data, rgb.cols, rgb.rows, rgb.step, QImage::Format_RGB888);
    QPixmap pix = QPixmap::fromImage(qimg)
                      .scaled(900, 900, Qt::KeepAspectRatio, Qt::SmoothTransformation);

    QDialog dialog(this);
    dialog.setWindowTitle(title);
    dialog.resize(920, 920);

    QLabel *lbl = new QLabel(&dialog);
    lbl->setPixmap(pix);
    lbl->setAlignment(Qt::AlignCenter);
    lbl->setStyleSheet("background:#000;");

    QVBoxLayout layout(&dialog);
    layout.addWidget(lbl);

    dialog.exec();
}

// =======================================
//   PIPELINE VISUAL (GRID 3x3)
// =======================================

void MainWindow::clearPipelineGrid()
{
    if (!pipelineGrid) return;

    QLayoutItem *item;
    while ((item = pipelineGrid->takeAt(0)) != nullptr) {
        if (item->widget())
            item->widget()->deleteLater();
        delete item;
    }
}

void MainWindow::addPipelineCell(const cv::Mat &img, const QString &title, int row, int col)
{
    if (img.empty()) return;

    cv::Mat rgb;
    if (img.channels() == 1)
        cv::cvtColor(img, rgb, cv::COLOR_GRAY2RGB);
    else
        cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);

    QImage qimg(rgb.data, rgb.cols, rgb.rows, rgb.step, QImage::Format_RGB888);
    QPixmap pix = QPixmap::fromImage(qimg)
                      .scaled(380, 380, Qt::KeepAspectRatio, Qt::SmoothTransformation);

    QLabel *lblTitle = new QLabel(title);
    lblTitle->setAlignment(Qt::AlignCenter);
    lblTitle->setStyleSheet(
        "color:#f0f0f0; font-size:17px; font-weight:600;"
        );

    ClickableLabel *lblImg = new ClickableLabel();
    lblImg->setPixmap(pix);
    lblImg->setAlignment(Qt::AlignCenter);
    lblImg->setStyleSheet(
        "background:#000;"
        "border:2px solid #777;"
        "border-radius:6px;"
        "padding:6px;"
        );

    cv::Mat fullRes = img.clone();
    connect(lblImg, &ClickableLabel::clicked, this, [this, fullRes, title]() {
        showLargeROI(fullRes, title);
    });

    QWidget *cell = new QWidget();
    QVBoxLayout *v = new QVBoxLayout(cell);
    v->addWidget(lblTitle);
    v->addWidget(lblImg);
    v->setSpacing(10);

    pipelineGrid->addWidget(cell, row, col);
}

// =======================================
//          PIPELINE COMPLETO
// =======================================

void MainWindow::runPipeline()
{
    if (!service.hasOriginal()) {
        logError("Primero cargue un corte DICOM (IMA).");
        return;
    }

    clearPipelineGrid();
    logInfo("Ejecutando pipeline completo...");

    // Siempre arrancamos desde la imagen original
    cv::Mat original = service.getOriginal();
    service.setImage(original);

    int row = 0;
    int col = 0;

    auto add = [&](const cv::Mat &m, const QString &t){
        addPipelineCell(m, t, row, col);
        col++;
        if (col == 3) { col = 0; row++; }
    };

    // 1) Original
    add(original, "Original");

    // 1.5) Normalización opcional: Contrast Stretch + CLAHE
    cv::Mat norm = original.clone();

    if (chkContrastStretch->isChecked()) {
        norm = service.applyContrastStretch();
        add(norm, "Contrast Stretch");
    }

    if (chkCLAHE->isChecked()) {
        service.setImage(norm);
        double clip = spinCLAHEClip->value();
        int grid = spinCLAHEGrid->value();
        norm = service.applyCLAHE(clip, grid);
        add(norm, "CLAHE");
    }

    // Asegurar que el pipeline siga desde la última imagen normalizada
    service.setImage(norm);

    // 2) Preprocesamiento:
    cv::Mat preproc;
    QString preprocTitle;

    if (chkDncnn->isChecked()) {
        preproc = service.applyRunDnCNN();
        preprocTitle = "Denoising DnCNN";

        // Mostrar métricas
        double psnr = service.getLastPSNR();
        double ssim = service.getLastSSIM();

        logInfo(QString("DnCNN → PSNR: %1   SSIM: %2")
                    .arg(psnr, 0, 'f', 2)
                    .arg(ssim, 0, 'f', 4));
    } else if (smoothingMethod == SmoothingMethod::LoG) {
        preproc = service.applyLoG();
        preprocTitle = "LoG (Investigado)";
    }else {
        int k = spinGaussKernel->value();
        if (k % 2 == 0) k++;

        double sigma = spinGaussSigma->value();
        preproc = service.applyGaussian(k, sigma);
        preprocTitle = QString("Gaussian (k=%1, σ=%2)").arg(k).arg(sigma);

    }
    add(preproc, preprocTitle);
    cv::Mat preprocForSeg = preproc.clone();//This

    // 3) Sobel (parametrizado desde UI)
    int sobelK = spinSobelKernel->value();
    if (sobelK % 2 == 0) {
        sobelK += 1;  // aseguramos impar para Sobel
    }
    double sobelScale = spinSobelScale->value();

    cv::Mat sob = service.applySobel(sobelK, sobelScale);
    add(sob, QString("Sobel (k=%1, scale=%2)").arg(sobelK).arg(sobelScale, 0, 'f', 2));

    // 4) Canny (parametrizado desde UI)
    double low  = spinCannyLow->value();
    double high = spinCannyHigh->value();
    if (high <= low) {
        high = low + 1.0;  // evitamos rango inválido
    }

    int gk = spinCannyGaussK->value();
    if (gk % 2 == 0) {
        gk += 1;  // Gauss kernel también debe ser impar
    }

    double gSigma        = spinCannyGaussSigma->value();
    int bilDiam          = spinCannyBilDiameter->value();
    double bilSigmaColor = spinCannyBilSigmaColor->value();
    double bilSigmaSpace = spinCannyBilSigmaSpace->value();

    cv::Mat can = service.applyCanny(
        low, high,
        gk, gSigma,
        bilDiam,
        bilSigmaColor,
        bilSigmaSpace
        );
    add(can, "Canny");

    // 5) Thresholding
    int thrVal = spinThresholdValue->value();

    service.setImage(preprocForSeg);
    cv::Mat thresh = service.applyThreshold(thrVal);

    add(thresh, QString("Threshold (T=%1)").arg(thrVal));

    // 6) Morfología

    // 6) Morfología (si fueron seleccionadas)
    if (chkOpen->isChecked()) {
        cv::Mat opened = service.applyOpen();
        add(opened, "Apertura");
    }

    // 5.5) Erosión y Dilatación opcionales
    if (chkErode->isChecked()) {
        cv::Mat eroded = service.applyErode();
        add(eroded, "Erosión");
    }

    if (chkDilate->isChecked()) {
        cv::Mat dilated = service.applyDilate();
        add(dilated, "Dilatación");
    }

    if (chkClose->isChecked()) {
        cv::Mat closed = service.applyClose();
        add(closed, "Cierre");
    }

    // 7) Máscaras (grasa, músculo, hueso)
    cv::Mat fat    = service.applyMaskFat();
    cv::Mat muscle = service.applyMaskMuscle();
    cv::Mat bone   = service.applyMaskBone();

    add(fat,    "Mask Fat");
    add(muscle, "Mask Muscle");
    add(bone,   "Mask Bone");

    // 8) OR
    cv::Mat mor = service.applyOR();
    add(mor, "Mask OR");

    // 9) Overlay final
    cv::Mat overlay = service.applyOverlay();
    add(overlay, "Overlay Final");

    logInfo("Pipeline completado correctamente.");
}

// =======================================
//              SLOTS
// =======================================

void MainWindow::onLoadClicked()
{
    flashButton(btnLoad);

    QString f = QFileDialog::getOpenFileName(
        this,
        "Seleccionar corte DICOM",
        "../data/raw",
        "DICOM (*.IMA *.ima *.dcm)"
        );

    if (f.isEmpty()) return;

    currentPath = f;

    cv::Mat img = service.loadDicom(f.toStdString());

    clearPipelineGrid();

    logInfo("Corte DICOM cargado y normalizado correctamente.");

    if (infoLabel) {
        infoLabel->setText(
            "Corte cargado correctamente.\n"
            "El pipeline se ejecuta con parámetros por defecto.\n"
            "Si desea cambiar DnCNN o el método de suavizado, use el panel izquierdo "
            "y luego presione \"Ejecutar Pipeline\"."
            );
    }
}

void MainWindow::onProcessClicked()
{
    flashButton(btnProcess);
    runPipeline();
}

void MainWindow::onStatsClicked()
{
    flashButton(btnStats);

    if (!service.hasOriginal()) {
        logError("No hay imagen cargada.");
        return;
    }

    if (!service.hasMaskFat() ||
        !service.hasMaskMuscle() ||
        !service.hasMaskBone()) {

        logError("Primero ejecute el pipeline para generar las máscaras.");
        return;
    }

    ROIStats fatStats    = service.computeStatsFat();
    ROIStats muscleStats = service.computeStatsMuscle();
    ROIStats boneStats   = service.computeStatsBone();

    logInfo("=== Estadísticas de Regiones ===");

    logInfo(QString::asprintf(
        "Grasa: N=%d, Media=%.2f, Std=%.2f, Área=%.2f%%",
        fatStats.pixelCount,
        fatStats.mean,
        fatStats.stddev,
        fatStats.areaPercent
        ));

    logInfo(QString::asprintf(
        "Músculo: N=%d, Media=%.2f, Std=%.2f, Área=%.2f%%",
        muscleStats.pixelCount,
        muscleStats.mean,
        muscleStats.stddev,
        muscleStats.areaPercent
        ));

    logInfo(QString::asprintf(
        "Hueso: N=%d, Media=%.2f, Std=%.2f, Área=%.2f%%",
        boneStats.pixelCount,
        boneStats.mean,
        boneStats.stddev,
        boneStats.areaPercent
        ));

    QDir dir("data/histogramas");
    if (!dir.exists()) {
        dir.mkpath(".");
        logInfo("Carpeta 'data/histogramas' creada.");
    }

    bool okMuscle = service.saveIntensities(muscleStats.intensities, "data/histogramas/muscle_hist.csv");
    bool okBone   = service.saveIntensities(boneStats.intensities,   "data/histogramas/bone_hist.csv");

    if (okMuscle && okBone) {
        logInfo("Histogramas guardados en: data/histogramas/");
    } else {
        logError("Error al guardar uno o más histogramas.");
    }

    logInfo("Cálculo de estadísticas completado.");
}
